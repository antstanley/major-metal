//! HTTP/3 server over QUIC/UDP (`quinn` + `h3` + `h3-quinn`) with SSE streaming.
use crate::{
    admission::Lease,
    http::{
        Connection, Failure, FramedRoute, HTTP_BODY_IDLE_TIMEOUT_MS, Http, Responder, Service,
        try_acquire_connection, validate_framed_request,
    },
};
use bytes::{Buf, Bytes};
use major_metal_core::limits::{
    HTTP_BODY_BYTES_MAX, HTTP_HEADER_BYTES_MAX, HTTP_OUTPUT_BYTES_MAX, HTTP_READ_TIMEOUT_MS,
    HTTP_WRITE_TIMEOUT_MS,
};
use serde_json::Value;
use std::{io::Write as _, sync::Arc, time::Duration};

const H3_MAX_STREAMS_PER_CONN: u64 = 10_000;
const H3_MAX_EMPTY_BODY_FRAMES: usize = 64;

type H3Stream = h3::server::RequestStream<h3_quinn::BidiStream<Bytes>, Bytes>;

/// Accept incoming QUIC connections on `endpoint` and serve HTTP/3 requests.
pub(crate) async fn serve_endpoint<S: Service>(endpoint: quinn::Endpoint, service: Arc<S>) {
    while let Some(incoming) = endpoint.accept().await {
        let Some(active) = try_acquire_connection(&service) else {
            incoming.refuse();
            continue;
        };
        tokio::spawn(handle_quic_connection(incoming, active));
    }
}

async fn handle_quic_connection<S: Service>(incoming: quinn::Incoming, active: Connection<S>) {
    let handshake =
        tokio::time::timeout(Duration::from_millis(HTTP_READ_TIMEOUT_MS), incoming).await;
    let Ok(Ok(conn)) = handshake else {
        return;
    };

    let build = tokio::time::timeout(
        Duration::from_millis(HTTP_READ_TIMEOUT_MS),
        h3::server::builder()
            .max_field_section_size(HTTP_HEADER_BYTES_MAX)
            .build::<_, Bytes>(h3_quinn::Connection::new(conn.clone())),
    )
    .await;
    let Ok(Ok(mut h3_conn)) = build else {
        return;
    };

    let mut tasks = tokio::task::JoinSet::new();
    for _ in 0..H3_MAX_STREAMS_PER_CONN {
        while tasks.try_join_next().is_some() {}
        match h3_conn.accept().await {
            Ok(Some(resolver)) => {
                let service = Arc::clone(&active.0);
                let peer_conn = conn.clone();
                tasks.spawn(handle_stream(resolver, peer_conn, service));
            }
            Ok(None) | Err(_) => break,
        }
    }

    // Send HTTP/3 GOAWAY and wait for active request streams before releasing `active`.
    let _ = tokio::time::timeout(
        Duration::from_millis(HTTP_WRITE_TIMEOUT_MS),
        h3_conn.shutdown(0),
    )
    .await;
    while tasks.join_next().await.is_some() {}
    drop(h3_conn);
}

async fn handle_stream<S: Service>(
    resolver: h3::server::RequestResolver<h3_quinn::Connection, Bytes>,
    conn: quinn::Connection,
    service: Arc<S>,
) {
    let resolved = tokio::time::timeout(
        Duration::from_millis(HTTP_READ_TIMEOUT_MS),
        resolver.resolve_request(),
    )
    .await;
    let Ok(Ok((req, mut stream))) = resolved else {
        return;
    };

    let path = req
        .uri()
        .path_and_query()
        .map_or("", |pq| pq.as_str())
        .to_string();
    let api = path.starts_with("/v1/");
    let handle = tokio::runtime::Handle::current();

    let route = match validate_framed_request(req.method(), &path, req.headers()) {
        Ok(route) => route,
        Err(e) => {
            stream.stop_sending(h3::error::Code::H3_NO_ERROR);
            send_error_async(&mut stream, e, api).await;
            return;
        }
    };

    match route {
        FramedRoute::Get { path } => match service.diagnostics(&path) {
            Ok(val) => {
                // Peer disconnect while writing diagnostics JSON is non-fatal.
                let _ = send_json_async(&mut stream, 200, &val).await;
            }
            Err(e) => send_error_async(&mut stream, e, api).await,
        },
        FramedRoute::Post { kind, declared_len } => {
            if let Err(e) = service.gate().check_ready() {
                stream.stop_sending(h3::error::Code::H3_NO_ERROR);
                send_error_async(&mut stream, e, api).await;
                return;
            }
            let mut lease = service.gate().lease();
            let bytes = match read_body(&mut stream, declared_len, &mut lease).await {
                Ok(bytes) => bytes,
                Err(e) => {
                    drop(lease);
                    stream.stop_sending(h3::error::Code::H3_NO_ERROR);
                    send_error_async(&mut stream, e, api).await;
                    return;
                }
            };
            let mut responder = H3Responder::new(stream, conn, handle, api);
            // Inference runs on a blocking worker thread; error responses flush asynchronously
            // after returning so slow-reading rejected clients never pin blocking threads.
            if let Ok((mut responder, Err(e))) = tokio::task::spawn_blocking(move || {
                let res = service.dispatch(kind, bytes, lease, &mut responder);
                (responder, res)
            })
            .await
            {
                responder.fail_async(e).await;
            }
        }
    }
}

async fn read_body(
    stream: &mut H3Stream,
    declared_len: Option<usize>,
    lease: &mut Lease,
) -> Http<Vec<u8>> {
    let deadline = tokio::time::Instant::now() + Duration::from_millis(HTTP_READ_TIMEOUT_MS);
    let idle = Duration::from_millis(HTTP_BODY_IDLE_TIMEOUT_MS);
    let max_chunks = usize::try_from(HTTP_BODY_BYTES_MAX).map_err(|_| Failure::Internal)?;
    let mut buf = Vec::with_capacity(declared_len.unwrap_or(0).min(8192));
    let mut eof = false;
    let mut empty_frames = 0usize;

    for _ in 0..max_chunks {
        let now = tokio::time::Instant::now();
        let Some(total_left) = deadline.checked_duration_since(now) else {
            return Err(Failure::Bad);
        };
        let wait = total_left.min(idle);
        let next = match tokio::time::timeout(wait, stream.recv_data()).await {
            Ok(Ok(item)) => item,
            Ok(Err(_)) => return Err(Failure::Disconnected),
            Err(_) => return Err(Failure::Bad),
        };
        let Some(mut data) = next else {
            eof = true;
            break;
        };
        if !data.has_remaining() {
            empty_frames += 1;
            if empty_frames > H3_MAX_EMPTY_BODY_FRAMES {
                return Err(Failure::Bad);
            }
            continue;
        }
        for _ in 0..max_chunks {
            if !data.has_remaining() {
                break;
            }
            let chunk = data.chunk();
            let n = chunk.len();
            if n == 0 {
                break;
            }
            let new_len = buf.len().checked_add(n).ok_or(Failure::Body)?;
            if new_len as u64 > HTTP_BODY_BYTES_MAX {
                return Err(Failure::Body);
            }
            if declared_len.is_some_and(|d| new_len > d) {
                return Err(Failure::Bad);
            }
            lease.charge(n as u64)?;
            buf.extend_from_slice(chunk);
            data.advance(n);
        }
        if data.has_remaining() {
            return Err(Failure::Body);
        }
    }

    if !eof {
        return Err(Failure::Body);
    }
    if buf.is_empty() {
        return Err(Failure::Bad);
    }
    if declared_len.is_some_and(|d| buf.len() != d) {
        return Err(Failure::Bad);
    }
    assert!(!buf.is_empty());
    assert!(buf.len() as u64 <= HTTP_BODY_BYTES_MAX);
    Ok(buf)
}

fn build_response(
    status_code: u16,
    content_type: &'static str,
    sse: bool,
) -> Http<http::Response<()>> {
    let mut builder = http::Response::builder()
        .status(status_code)
        .header(http::header::CONTENT_TYPE, content_type);
    if sse {
        builder = builder.header(http::header::CACHE_CONTROL, "no-cache");
    }
    builder.body(()).map_err(|_| Failure::Internal)
}

async fn send_json_async(stream: &mut H3Stream, status_code: u16, value: &Value) -> Http<()> {
    let body = value.to_string();
    if body.len() as u64 > HTTP_OUTPUT_BYTES_MAX {
        return Err(Failure::Internal);
    }
    assert!(!body.is_empty());
    assert!(body.len() as u64 <= HTTP_OUTPUT_BYTES_MAX);
    let resp = build_response(status_code, "application/json", false)?;
    let timeout = Duration::from_millis(HTTP_WRITE_TIMEOUT_MS);
    tokio::time::timeout(timeout, async {
        stream.send_response(resp).await?;
        stream.send_data(Bytes::from(body)).await?;
        stream.finish().await
    })
    .await
    .map_err(|_| Failure::Disconnected)?
    .map_err(|_| Failure::Disconnected)
}

async fn send_error_async(stream: &mut H3Stream, e: Failure, api: bool) {
    if e == Failure::Disconnected {
        return;
    }
    let body = e.body(api);
    if send_json_async(stream, e.status_code(), &body)
        .await
        .is_err()
    {
        // Peer disconnected while writing HTTP/3 error response.
        let _ = writeln!(
            std::io::stderr(),
            "client disconnected while writing HTTP/3 error response"
        );
    }
}

struct H3Responder {
    stream: Option<H3Stream>,
    conn: quinn::Connection,
    handle: tokio::runtime::Handle,
    api: bool,
    started: bool,
}

impl H3Responder {
    fn new(
        stream: H3Stream,
        conn: quinn::Connection,
        handle: tokio::runtime::Handle,
        api: bool,
    ) -> Self {
        Self {
            stream: Some(stream),
            conn,
            handle,
            api,
            started: false,
        }
    }

    async fn fail_async(&mut self, e: Failure) {
        if e == Failure::Disconnected {
            return;
        }
        let body = e.body(self.api);
        let Some(mut stream) = self.stream.take() else {
            return;
        };
        let result = if self.started {
            let event = format!("data: {body}\n\n");
            if event.len() as u64 > HTTP_OUTPUT_BYTES_MAX {
                stream.stop_stream(h3::error::Code::H3_INTERNAL_ERROR);
                Err(Failure::Internal)
            } else {
                let timeout = Duration::from_millis(HTTP_WRITE_TIMEOUT_MS);
                // Close the SSE stream without emitting [DONE] after reporting the error.
                let res = tokio::time::timeout(timeout, async {
                    stream.send_data(Bytes::from(event)).await?;
                    stream.finish().await
                })
                .await
                .map_err(|_| Failure::Disconnected)
                .and_then(|r| r.map_err(|_| Failure::Disconnected));
                if res.is_err() {
                    stream.stop_stream(h3::error::Code::H3_REQUEST_CANCELLED);
                }
                res
            }
        } else {
            let res = send_json_async(&mut stream, e.status_code(), &body).await;
            if res.is_err() {
                stream.stop_stream(h3::error::Code::H3_REQUEST_CANCELLED);
            }
            res
        };
        if result.is_err() {
            // Peer disconnected while writing error response.
            let _ = writeln!(
                std::io::stderr(),
                "client disconnected while writing HTTP/3 error response"
            );
        }
    }
}

impl Drop for H3Responder {
    fn drop(&mut self) {
        if let Some(mut stream) = self.stream.take() {
            // Reset unfinished streams so aborted or timed-out responses never appear as clean EOF.
            stream.stop_stream(h3::error::Code::H3_REQUEST_CANCELLED);
        }
    }
}

impl Responder for H3Responder {
    fn connected(&mut self) -> bool {
        self.stream.is_some() && self.conn.close_reason().is_none()
    }

    fn begin_sse(&mut self) -> Http<()> {
        let Some(ref mut stream) = self.stream else {
            return Err(Failure::Disconnected);
        };
        let resp = build_response(200, "text/event-stream; charset=utf-8", true)?;
        let timeout = Duration::from_millis(HTTP_WRITE_TIMEOUT_MS);
        self.handle
            .block_on(tokio::time::timeout(timeout, stream.send_response(resp)))
            .map_err(|_| Failure::Disconnected)?
            .map_err(|_| Failure::Disconnected)?;
        self.started = true;
        assert!(self.started);
        assert!(self.stream.is_some());
        Ok(())
    }

    fn send_event(&mut self, value: &Value) -> Http<()> {
        let data = format!("data: {value}\n\n");
        if data.len() as u64 > HTTP_OUTPUT_BYTES_MAX {
            return Err(Failure::Internal);
        }
        self.send_sse_raw(data.as_bytes())
    }

    fn send_sse_raw(&mut self, bytes: &[u8]) -> Http<()> {
        let Some(ref mut stream) = self.stream else {
            return Err(Failure::Disconnected);
        };
        let owned = Bytes::copy_from_slice(bytes);
        let timeout = Duration::from_millis(HTTP_WRITE_TIMEOUT_MS);
        self.handle
            .block_on(tokio::time::timeout(timeout, stream.send_data(owned)))
            .map_err(|_| Failure::Disconnected)?
            .map_err(|_| Failure::Disconnected)
    }

    fn send_json(&mut self, status_code: u16, _reason: &str, value: &Value) -> Http<()> {
        let Some(mut stream) = self.stream.take() else {
            return Err(Failure::Internal);
        };
        self.handle
            .block_on(send_json_async(&mut stream, status_code, value))
    }

    fn finish_sse(&mut self) -> Http<()> {
        let Some(mut stream) = self.stream.take() else {
            return Ok(());
        };
        let timeout = Duration::from_millis(HTTP_WRITE_TIMEOUT_MS);
        self.handle
            .block_on(tokio::time::timeout(timeout, stream.finish()))
            .map_err(|_| Failure::Disconnected)?
            .map_err(|_| Failure::Disconnected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{http::test_support::MockService, tls::TlsMaterial};
    use std::net::{SocketAddr, UdpSocket};

    async fn h3_request(
        send_req: &mut h3::client::SendRequest<h3_quinn::OpenStreams, Bytes>,
        method: &str,
        uri: &str,
        extra_header: Option<(&str, &str)>,
        body: Option<&'static [u8]>,
    ) -> (u16, http::HeaderMap, String) {
        let mut builder = http::Request::builder()
            .method(method)
            .uri(format!("https://localhost{uri}"));
        if let Some((k, v)) = extra_header {
            builder = builder.header(k, v);
        }
        let req = builder.body(()).unwrap();
        let mut stream = send_req.send_request(req).await.unwrap();
        if let Some(payload) = body {
            stream.send_data(Bytes::from_static(payload)).await.unwrap();
        }
        stream.finish().await.unwrap();

        let resp = stream.recv_response().await.unwrap();
        let status = resp.status().as_u16();
        let headers = resp.headers().clone();
        let mut out = Vec::new();
        while let Some(mut chunk) = stream.recv_data().await.unwrap() {
            while chunk.has_remaining() {
                let s = chunk.chunk();
                out.extend_from_slice(s);
                let n = s.len();
                chunk.advance(n);
            }
        }
        (status, headers, String::from_utf8(out).unwrap())
    }

    #[test]
    fn http3_end_to_end_diagnostics_json_sse_and_errors() {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let tls = TlsMaterial::generate_self_signed().unwrap();
                let quic_server_cfg = tls.quic_server_config().unwrap();
                let udp = UdpSocket::bind("127.0.0.1:0").unwrap();
                let addr = udp.local_addr().unwrap();
                udp.set_nonblocking(true).unwrap();
                let server_ep = quinn::Endpoint::new(
                    quinn::EndpointConfig::default(),
                    Some(quic_server_cfg),
                    udp,
                    Arc::new(quinn::TokioRuntime),
                )
                .unwrap();

                let service = MockService::new(Some(addr.port()));
                let svc = Arc::clone(&service);
                let ep_for_server = server_ep.clone();
                let server_task = tokio::spawn(async move {
                    serve_endpoint(ep_for_server, svc).await;
                });

                // Connect real QUIC + HTTP/3 client.
                let client_tls = tls.test_client_config(vec![b"h3".to_vec()]);
                let quic_client_crypto =
                    quinn::crypto::rustls::QuicClientConfig::try_from(client_tls).unwrap();
                let client_cfg = quinn::ClientConfig::new(Arc::new(quic_client_crypto));
                let mut client_ep =
                    quinn::Endpoint::client("127.0.0.1:0".parse::<SocketAddr>().unwrap()).unwrap();
                client_ep.set_default_client_config(client_cfg);
                let conn = client_ep.connect(addr, "localhost").unwrap().await.unwrap();
                let (mut driver, mut send_req) = h3::client::new(h3_quinn::Connection::new(conn))
                    .await
                    .unwrap();
                let driver_task = tokio::spawn(async move {
                    let _ = std::future::poll_fn(|cx| driver.poll_close(cx)).await;
                });

                // 1. GET /health.
                let (status, _, body) =
                    h3_request(&mut send_req, "GET", "/health", None, None).await;
                assert_eq!(status, 200);
                let v: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(v["status"], "ready");

                // 2. POST /generate SSE streaming.
                let (status, headers, sse_body) = h3_request(
                    &mut send_req,
                    "POST",
                    "/generate",
                    None,
                    Some(br#"{"prompt":"hi","max_tokens":4,"temperature":0,"stream":true}"#),
                )
                .await;
                assert_eq!(status, 200);
                assert_eq!(
                    headers.get("content-type").unwrap(),
                    "text/event-stream; charset=utf-8"
                );
                assert!(sse_body.contains("\"thinking\":\"plan\""), "{sse_body}");
                assert!(sse_body.contains("\"text\":\"answer\""), "{sse_body}");
                assert!(
                    sse_body.contains("\"finish_reason\":\"stop\""),
                    "{sse_body}"
                );
                assert!(sse_body.ends_with("data: [DONE]\n\n"), "{sse_body}");

                // 3. POST /v1/chat/completions SSE streaming + keep-alive.
                let (status, _, chat_sse) = h3_request(
                    &mut send_req,
                    "POST",
                    "/v1/chat/completions",
                    None,
                    Some(br#"{"stream":true}"#),
                )
                .await;
                assert_eq!(status, 200);
                assert!(chat_sse.contains(": keep-alive\n\n"), "{chat_sse}");
                assert!(chat_sse.contains("\"content\":\"hello\""), "{chat_sse}");
                assert!(chat_sse.ends_with("data: [DONE]\n\n"), "{chat_sse}");

                // 4. POST /generate mid-stream error stays unwrapped and omits [DONE].
                let (status, _, err_sse) = h3_request(
                    &mut send_req,
                    "POST",
                    "/generate",
                    None,
                    Some(br#"{"stream":true,"fail_mid_sse":true}"#),
                )
                .await;
                assert_eq!(status, 200);
                assert!(err_sse.contains("\"code\":\"internal\""), "{err_sse}");
                assert!(!err_sse.contains("[DONE]"), "{err_sse}");

                // 5. Reject content-encoding with 400.
                let (status, _, err_body) = h3_request(
                    &mut send_req,
                    "POST",
                    "/generate",
                    Some(("content-encoding", "gzip")),
                    Some(b"{}"),
                )
                .await;
                assert_eq!(status, 400);
                let err_json: Value = serde_json::from_str(&err_body).unwrap();
                assert_eq!(err_json["code"], "invalid_request");

                // 6. Reject oversized Content-Length with 413.
                let over = (HTTP_BODY_BYTES_MAX + 1).to_string();
                let (status, _, err_body) = h3_request(
                    &mut send_req,
                    "POST",
                    "/v1/completions",
                    Some(("content-length", over.as_str())),
                    None,
                )
                .await;
                assert_eq!(status, 413);
                let err_json: Value = serde_json::from_str(&err_body).unwrap();
                assert_eq!(err_json["error"]["code"], "body_too_large");

                // 7. Reject unexpected query string (matches HTTP/1.1 route strictness).
                let (status, _, err_body) =
                    h3_request(&mut send_req, "GET", "/health?unexpected=1", None, None).await;
                assert_eq!(status, 400);
                let err_json: Value = serde_json::from_str(&err_body).unwrap();
                assert_eq!(err_json["code"], "invalid_request");

                drop(send_req);
                client_ep.close(0u32.into(), b"done");
                server_ep.close(0u32.into(), b"shutdown");
                let _ = tokio::time::timeout(Duration::from_secs(2), driver_task).await;
                let _ = tokio::time::timeout(Duration::from_secs(2), server_task).await;
                for _ in 0..50 {
                    if service
                        .connections
                        .load(std::sync::atomic::Ordering::Acquire)
                        == 0
                    {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                assert_eq!(
                    service
                        .connections
                        .load(std::sync::atomic::Ordering::Acquire),
                    0
                );
            });
    }
}
