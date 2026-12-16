//! HTTP/2 server (`h2` over cleartext `h2c` and TLS ALPN `h2`) with SSE streaming.
use crate::{
    admission::Lease,
    http::{
        Connection, Failure, FramedRoute, HTTP_BODY_IDLE_TIMEOUT_MS, Http, Responder, Service,
        json_body, validate_framed_request,
    },
};
use bytes::Bytes;
use major_metal_core::limits::{
    HTTP_BODY_BYTES_MAX, HTTP_HEADER_BYTES_MAX, HTTP_OUTPUT_BYTES_MAX, HTTP_READ_TIMEOUT_MS,
    HTTP_WRITE_TIMEOUT_MS, HTTP2_MAX_CONCURRENT_STREAMS,
};
use serde_json::Value;
use std::{
    io::Write as _,
    sync::Arc,
    task::{Context, Poll, Waker},
    time::Duration,
};
use tokio::io::{AsyncRead, AsyncWrite};

const H2_MAX_STREAMS_PER_CONN: u64 = 10_000;
const H2_MAX_CONCURRENT_RESET_STREAMS: usize = 16;
const H2_MAX_SEND_BUFFER_BYTES: usize = 64 * 1024;
const H2_MAX_WRITE_CHUNKS: usize = 65_536;
const H2_MAX_EMPTY_BODY_FRAMES: usize = 64;
const H2_MAX_DRAIN_POLLS: usize = 128;

/// Drive one accepted HTTP/2 connection (`h2c` or TLS ALPN `h2`) until closed or idle.
pub(crate) async fn serve_connection<IO, S>(io: IO, active: Connection<S>)
where
    IO: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    S: Service,
{
    let header_limit = u32::try_from(HTTP_HEADER_BYTES_MAX).unwrap_or(u32::MAX);
    let mut builder = h2::server::Builder::new();
    builder
        .max_concurrent_streams(HTTP2_MAX_CONCURRENT_STREAMS)
        .max_header_list_size(header_limit)
        .max_concurrent_reset_streams(H2_MAX_CONCURRENT_RESET_STREAMS)
        .max_send_buffer_size(H2_MAX_SEND_BUFFER_BYTES);

    let handshake = tokio::time::timeout(
        Duration::from_millis(HTTP_READ_TIMEOUT_MS),
        builder.handshake::<_, Bytes>(io),
    )
    .await;
    let Ok(Ok(mut conn)) = handshake else {
        return;
    };

    let idle_timeout = Duration::from_millis(HTTP_READ_TIMEOUT_MS);
    let mut tasks = tokio::task::JoinSet::new();
    for _ in 0..H2_MAX_STREAMS_PER_CONN {
        while tasks.try_join_next().is_some() {}
        match tokio::time::timeout(idle_timeout, conn.accept()).await {
            Ok(Some(Ok((req, respond)))) => {
                let service = Arc::clone(&active.0);
                tasks.spawn(handle_stream(req, respond, service));
            }
            Ok(Some(Err(_))) | Ok(None) => break,
            Err(_) => {
                if !conn.has_streams() && tasks.is_empty() {
                    conn.graceful_shutdown();
                    break;
                }
            }
        }
    }

    conn.graceful_shutdown();
    let drain_step = Duration::from_millis(HTTP_WRITE_TIMEOUT_MS);
    for _ in 0..H2_MAX_DRAIN_POLLS {
        while tasks.try_join_next().is_some() {}
        match tokio::time::timeout(drain_step, std::future::poll_fn(|cx| conn.poll_closed(cx)))
            .await
        {
            Ok(_) => break,
            Err(_) => {
                while tasks.try_join_next().is_some() {}
                if tasks.is_empty() && !conn.has_streams() {
                    break;
                }
            }
        }
    }
    drop(conn);
    // Wait for stream tasks to exit before releasing the connection slot on drop of `active`.
    let _ = tokio::time::timeout(drain_step, async {
        while tasks.join_next().await.is_some() {}
    })
    .await;
}

async fn handle_stream<S: Service>(
    req: http::Request<h2::RecvStream>,
    respond: h2::server::SendResponse<Bytes>,
    service: Arc<S>,
) {
    let path = req
        .uri()
        .path_and_query()
        .map_or("", |pq| pq.as_str())
        .to_string();
    let api = path.starts_with("/v1/");
    let alt_svc_port = service.alt_svc_port();
    let handle = tokio::runtime::Handle::current();

    let route = match validate_framed_request(req.method(), &path, req.headers()) {
        Ok(route) => route,
        Err(e) => {
            send_error_async(respond, e, api, alt_svc_port).await;
            return;
        }
    };

    match route {
        FramedRoute::Get { path } => match service.diagnostics(&path).and_then(|v| json_body(&v)) {
            Ok(body) => {
                // Peer disconnect while writing diagnostics JSON is non-fatal.
                let _ = send_json_async(respond, 200, body, alt_svc_port).await;
            }
            Err(e) => send_error_async(respond, e, api, alt_svc_port).await,
        },
        FramedRoute::Post { kind, declared_len } => {
            if let Err(e) = service.gate().check_ready() {
                send_error_async(respond, e, api, alt_svc_port).await;
                return;
            }
            let mut lease = service.gate().lease();
            let bytes = match read_body(req.into_body(), declared_len, &mut lease).await {
                Ok(bytes) => bytes,
                Err(e) => {
                    drop(lease);
                    send_error_async(respond, e, api, alt_svc_port).await;
                    return;
                }
            };
            let mut responder = H2Responder::new(respond, handle, api, alt_svc_port);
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
    mut body: h2::RecvStream,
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
        let next = match tokio::time::timeout(wait, body.data()).await {
            Ok(item) => item,
            Err(_) => return Err(Failure::Bad),
        };
        let Some(chunk_res) = next else {
            eof = true;
            break;
        };
        let chunk = chunk_res.map_err(|_| Failure::Disconnected)?;
        if chunk.is_empty() {
            empty_frames += 1;
            if empty_frames > H2_MAX_EMPTY_BODY_FRAMES {
                return Err(Failure::Bad);
            }
            continue;
        }
        let new_len = buf.len().checked_add(chunk.len()).ok_or(Failure::Body)?;
        if new_len as u64 > HTTP_BODY_BYTES_MAX {
            return Err(Failure::Body);
        }
        if declared_len.is_some_and(|d| new_len > d) {
            return Err(Failure::Bad);
        }
        lease.charge(chunk.len() as u64)?;
        buf.extend_from_slice(&chunk);
        // Release HTTP/2 receive flow-control window so large bodies up to 16 MiB can complete.
        let _ = body.flow_control().release_capacity(chunk.len());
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
    alt_svc_port: Option<u16>,
) -> Http<http::Response<()>> {
    let mut builder = http::Response::builder()
        .status(status_code)
        .header(http::header::CONTENT_TYPE, content_type);
    if sse {
        builder = builder.header(http::header::CACHE_CONTROL, "no-cache");
    }
    if let Some(port) = alt_svc_port {
        builder = builder.header("alt-svc", format!("h3=\":{port}\"; ma=86400"));
    }
    builder.body(()).map_err(|_| Failure::Internal)
}

async fn write_h2_bytes(
    stream: &mut h2::SendStream<Bytes>,
    mut data: Bytes,
    end_of_stream: bool,
) -> Http<()> {
    if data.is_empty() {
        if end_of_stream {
            stream
                .send_data(Bytes::new(), true)
                .map_err(|_| Failure::Disconnected)?;
        }
        return Ok(());
    }
    let deadline = tokio::time::Instant::now() + Duration::from_millis(HTTP_WRITE_TIMEOUT_MS);
    for _ in 0..H2_MAX_WRITE_CHUNKS {
        if data.is_empty() {
            break;
        }
        stream.reserve_capacity(data.len());
        let now = tokio::time::Instant::now();
        let Some(left) = deadline.checked_duration_since(now) else {
            return Err(Failure::Disconnected);
        };
        let cap =
            match tokio::time::timeout(left, std::future::poll_fn(|cx| stream.poll_capacity(cx)))
                .await
            {
                Ok(Some(Ok(n))) if n > 0 => n,
                _ => return Err(Failure::Disconnected),
            };
        let take = cap.min(data.len());
        assert!(take > 0);
        assert!(take <= data.len());
        let piece = data.split_to(take);
        let is_last = end_of_stream && data.is_empty();
        stream
            .send_data(piece, is_last)
            .map_err(|_| Failure::Disconnected)?;
    }
    if !data.is_empty() {
        return Err(Failure::Disconnected);
    }
    assert!(data.is_empty());
    Ok(())
}

async fn send_json_async(
    mut respond: h2::server::SendResponse<Bytes>,
    status_code: u16,
    body: String,
    alt_svc_port: Option<u16>,
) -> Http<()> {
    assert!(!body.is_empty());
    assert!(body.len() as u64 <= HTTP_OUTPUT_BYTES_MAX);
    let resp = build_response(status_code, "application/json", false, alt_svc_port)?;
    let mut stream = respond
        .send_response(resp, false)
        .map_err(|_| Failure::Disconnected)?;
    write_h2_bytes(&mut stream, Bytes::from(body), true).await
}

async fn send_error_async(
    respond: h2::server::SendResponse<Bytes>,
    e: Failure,
    api: bool,
    alt_svc_port: Option<u16>,
) {
    if e == Failure::Disconnected {
        return;
    }
    let sent = match json_body(&e.body(api)) {
        Ok(body) => send_json_async(respond, e.status_code(), body, alt_svc_port).await,
        Err(e) => Err(e),
    };
    if sent.is_err() {
        // Peer disconnected while writing HTTP/2 error response.
        let _ = writeln!(
            std::io::stderr(),
            "client disconnected while writing HTTP/2 error response"
        );
    }
}

enum H2State {
    Pending(h2::server::SendResponse<Bytes>),
    Streaming(h2::SendStream<Bytes>),
    Closed,
}

struct H2Responder {
    state: H2State,
    handle: tokio::runtime::Handle,
    api: bool,
    started: bool,
    alt_svc_port: Option<u16>,
}

impl H2Responder {
    fn new(
        respond: h2::server::SendResponse<Bytes>,
        handle: tokio::runtime::Handle,
        api: bool,
        alt_svc_port: Option<u16>,
    ) -> Self {
        Self {
            state: H2State::Pending(respond),
            handle,
            api,
            started: false,
            alt_svc_port,
        }
    }

    async fn fail_async(&mut self, e: Failure) {
        if e == Failure::Disconnected {
            return;
        }
        let body = e.body(self.api);
        let state = std::mem::replace(&mut self.state, H2State::Closed);
        let result = if self.started {
            match state {
                H2State::Streaming(mut stream) => {
                    let event = format!("data: {body}\n\n");
                    if event.len() as u64 > HTTP_OUTPUT_BYTES_MAX {
                        Err(Failure::Internal)
                    } else {
                        // Close the SSE stream without emitting [DONE] after reporting the error.
                        write_h2_bytes(&mut stream, Bytes::from(event), true).await
                    }
                }
                _ => Err(Failure::Disconnected),
            }
        } else {
            match state {
                H2State::Pending(respond) => match json_body(&body) {
                    Ok(body) => {
                        send_json_async(respond, e.status_code(), body, self.alt_svc_port).await
                    }
                    Err(e) => Err(e),
                },
                _ => Err(Failure::Internal),
            }
        };
        if result.is_err() {
            // Peer disconnected while writing error response.
            let _ = writeln!(
                std::io::stderr(),
                "client disconnected while writing HTTP/2 error response"
            );
        }
    }
}

impl Responder for H2Responder {
    fn connected(&mut self) -> bool {
        let mut cx = Context::from_waker(Waker::noop());
        match &mut self.state {
            H2State::Pending(respond) => matches!(respond.poll_reset(&mut cx), Poll::Pending),
            H2State::Streaming(stream) => matches!(stream.poll_reset(&mut cx), Poll::Pending),
            H2State::Closed => false,
        }
    }

    fn begin_sse(&mut self) -> Http<()> {
        let state = std::mem::replace(&mut self.state, H2State::Closed);
        let H2State::Pending(mut respond) = state else {
            return Err(Failure::Internal);
        };
        let resp = build_response(
            200,
            "text/event-stream; charset=utf-8",
            true,
            self.alt_svc_port,
        )?;
        let stream = respond
            .send_response(resp, false)
            .map_err(|_| Failure::Disconnected)?;
        self.state = H2State::Streaming(stream);
        self.started = true;
        assert!(self.started);
        assert!(matches!(self.state, H2State::Streaming(_)));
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
        let H2State::Streaming(ref mut stream) = self.state else {
            return Err(Failure::Disconnected);
        };
        let owned = Bytes::copy_from_slice(bytes);
        self.handle.block_on(write_h2_bytes(stream, owned, false))
    }

    fn send_json(&mut self, status_code: u16, _reason: &str, value: &Value) -> Http<()> {
        // Serialize before taking the stream so an oversized body still gets a `500`.
        let body = json_body(value)?;
        let state = std::mem::replace(&mut self.state, H2State::Closed);
        let H2State::Pending(respond) = state else {
            return Err(Failure::Internal);
        };
        self.handle.block_on(send_json_async(
            respond,
            status_code,
            body,
            self.alt_svc_port,
        ))
    }

    fn finish_sse(&mut self) -> Http<()> {
        let state = std::mem::replace(&mut self.state, H2State::Closed);
        let H2State::Streaming(mut stream) = state else {
            return Ok(());
        };
        self.handle
            .block_on(write_h2_bytes(&mut stream, Bytes::new(), true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        http::{
            TcpDispatchOptions, serve_tcp_connection, test_support::MockService,
            try_acquire_connection,
        },
        tls::TlsMaterial,
    };
    use tokio::net::{TcpListener, TcpStream};

    async fn read_h2_response(
        mut resp: http::Response<h2::RecvStream>,
    ) -> (u16, http::HeaderMap, String) {
        let status = resp.status().as_u16();
        let headers = resp.headers().clone();
        let body = resp.body_mut();
        let mut out = Vec::new();
        while let Some(chunk) = body.data().await {
            let chunk = chunk.unwrap();
            let _ = body.flow_control().release_capacity(chunk.len());
            out.extend_from_slice(&chunk);
        }
        (status, headers, String::from_utf8(out).unwrap())
    }

    fn run_async(fut: impl std::future::Future<Output = ()>) {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap()
            .block_on(fut);
    }

    #[test]
    fn h2c_end_to_end_diagnostics_json_sse_and_errors() {
        run_async(async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let service = MockService::new(Some(addr.port()));
            let svc = Arc::clone(&service);
            let server_task = tokio::spawn(async move {
                let (tcp, _) = listener.accept().await.unwrap();
                let active = try_acquire_connection(&svc).unwrap();
                let opts = TcpDispatchOptions {
                    enable_http2: true,
                    allow_cleartext: true,
                    tls_acceptor: None,
                };
                serve_tcp_connection(tcp, active, opts).await;
            });

            let stream = TcpStream::connect(addr).await.unwrap();
            let (mut client, conn) = h2::client::handshake(stream).await.unwrap();
            let conn_task = tokio::spawn(async move {
                let _ = conn.await;
            });

            // 1. GET /health with Alt-Svc advertisement.
            let req = http::Request::builder()
                .method("GET")
                .uri("/health")
                .body(())
                .unwrap();
            let (resp_fut, _) = client.send_request(req, true).unwrap();
            let (status, headers, body) = read_h2_response(resp_fut.await.unwrap()).await;
            assert_eq!(status, 200);
            assert_eq!(
                headers.get("alt-svc").unwrap().to_str().unwrap(),
                format!("h3=\":{}\"; ma=86400", addr.port())
            );
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["status"], "ready");

            // 2. POST /generate SSE streaming.
            let req = http::Request::builder()
                .method("POST")
                .uri("/generate")
                .body(())
                .unwrap();
            let (resp_fut, mut send) = client.send_request(req, false).unwrap();
            send.send_data(
                Bytes::from_static(
                    br#"{"prompt":"hi","max_tokens":4,"temperature":0,"stream":true}"#,
                ),
                true,
            )
            .unwrap();
            let (status, headers, sse_body) = read_h2_response(resp_fut.await.unwrap()).await;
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
            let req = http::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .body(())
                .unwrap();
            let (resp_fut, mut send) = client.send_request(req, false).unwrap();
            send.send_data(Bytes::from_static(br#"{"stream":true}"#), true)
                .unwrap();
            let (status, _, chat_sse) = read_h2_response(resp_fut.await.unwrap()).await;
            assert_eq!(status, 200);
            assert!(chat_sse.contains(": keep-alive\n\n"), "{chat_sse}");
            assert!(chat_sse.contains("\"content\":\"hello\""), "{chat_sse}");
            assert!(chat_sse.ends_with("data: [DONE]\n\n"), "{chat_sse}");

            // 4. Reject content-encoding with 400.
            let req = http::Request::builder()
                .method("POST")
                .uri("/generate")
                .header("content-encoding", "gzip")
                .body(())
                .unwrap();
            let (resp_fut, mut send) = client.send_request(req, false).unwrap();
            send.send_data(Bytes::from_static(b"{}"), true).unwrap();
            let (status, _, err_body) = read_h2_response(resp_fut.await.unwrap()).await;
            assert_eq!(status, 400);
            let err_json: Value = serde_json::from_str(&err_body).unwrap();
            assert_eq!(err_json["code"], "invalid_request");

            // 5. Reject oversized Content-Length with 413.
            let req = http::Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-length", (HTTP_BODY_BYTES_MAX + 1).to_string())
                .body(())
                .unwrap();
            let (resp_fut, send) = client.send_request(req, false).unwrap();
            let (status, _, err_body) = read_h2_response(resp_fut.await.unwrap()).await;
            drop(send);
            assert_eq!(status, 413);
            let err_json: Value = serde_json::from_str(&err_body).unwrap();
            assert_eq!(err_json["error"]["code"], "body_too_large");

            // 6. Reject unexpected query string (matches HTTP/1.1 route strictness).
            let req = http::Request::builder()
                .method("GET")
                .uri("/health?unexpected=1")
                .body(())
                .unwrap();
            let (resp_fut, _) = client.send_request(req, true).unwrap();
            let (status, _, err_body) = read_h2_response(resp_fut.await.unwrap()).await;
            assert_eq!(status, 400);
            let err_json: Value = serde_json::from_str(&err_body).unwrap();
            assert_eq!(err_json["code"], "invalid_request");

            // 7. POST /generate mid-stream error stays unwrapped and omits [DONE].
            let req = http::Request::builder()
                .method("POST")
                .uri("/generate")
                .body(())
                .unwrap();
            let (resp_fut, mut send) = client.send_request(req, false).unwrap();
            send.send_data(
                Bytes::from_static(br#"{"stream":true,"fail_mid_sse":true}"#),
                true,
            )
            .unwrap();
            let (status, _, err_sse) = read_h2_response(resp_fut.await.unwrap()).await;
            assert_eq!(status, 200);
            assert!(err_sse.contains("\"code\":\"internal\""), "{err_sse}");
            assert!(!err_sse.contains("[DONE]"), "{err_sse}");

            drop(client);
            conn_task.abort();
            let _ = conn_task.await;
            server_task.await.unwrap();
            assert_eq!(
                service
                    .connections
                    .load(std::sync::atomic::Ordering::Acquire),
                0
            );
        });
    }

    #[test]
    fn h2c_delivers_responses_larger_than_flow_control_windows() {
        run_async(async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let service = MockService::new(None);
            let svc = Arc::clone(&service);
            let server_task = tokio::spawn(async move {
                let (tcp, _) = listener.accept().await.unwrap();
                let active = try_acquire_connection(&svc).unwrap();
                let opts = TcpDispatchOptions {
                    enable_http2: true,
                    allow_cleartext: true,
                    tls_acceptor: None,
                };
                serve_tcp_connection(tcp, active, opts).await;
            });
            let stream = TcpStream::connect(addr).await.unwrap();
            let (mut client, conn) = h2::client::handshake(stream).await.unwrap();
            let conn_task = tokio::spawn(async move {
                let _ = conn.await;
            });
            const PAD: usize = 1_000_000;
            for body in [
                format!(r#"{{"pad":{PAD}}}"#),
                format!(r#"{{"pad":{PAD},"stream":true}}"#),
            ] {
                let req = http::Request::builder()
                    .method("POST")
                    .uri("/generate")
                    .body(())
                    .unwrap();
                let (resp_fut, mut send) = client.send_request(req, false).unwrap();
                let streaming = body.contains("stream");
                send.send_data(Bytes::from(body), true).unwrap();
                let (status, _, text) = tokio::time::timeout(Duration::from_secs(10), async {
                    read_h2_response(resp_fut.await.unwrap()).await
                })
                .await
                .expect("large HTTP/2 response must not stall");
                assert_eq!(status, 200);
                assert!(text.len() > PAD, "{}", text.len());
                assert!(text.contains(&"x".repeat(PAD)));
                assert_eq!(text.ends_with("data: [DONE]\n\n"), streaming);
            }
            drop(client);
            conn_task.abort();
            let _ = conn_task.await;
            server_task.await.unwrap();
        });
    }

    #[test]
    fn h2c_stream_reset_cancels_silent_generation() {
        run_async(async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let service = MockService::new(None);
            let svc = Arc::clone(&service);
            let server_task = tokio::spawn(async move {
                let (tcp, _) = listener.accept().await.unwrap();
                let active = try_acquire_connection(&svc).unwrap();
                let opts = TcpDispatchOptions {
                    enable_http2: true,
                    allow_cleartext: true,
                    tls_acceptor: None,
                };
                serve_tcp_connection(tcp, active, opts).await;
            });
            let stream = TcpStream::connect(addr).await.unwrap();
            let (mut client, conn) = h2::client::handshake(stream).await.unwrap();
            let conn_task = tokio::spawn(async move {
                let _ = conn.await;
            });
            let req = http::Request::builder()
                .method("POST")
                .uri("/generate")
                .body(())
                .unwrap();
            let (resp_fut, mut send) = client.send_request(req, false).unwrap();
            send.send_data(Bytes::from_static(br#"{"delay_ms":60000}"#), true)
                .unwrap();
            // Let the request reach the mock before cancelling only this stream.
            tokio::time::sleep(Duration::from_millis(100)).await;
            send.send_reset(h2::Reason::CANCEL);
            drop(resp_fut);
            let cancelled = &service.cancelled;
            for _ in 0..300 {
                if cancelled.load(std::sync::atomic::Ordering::Acquire) == 1 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(cancelled.load(std::sync::atomic::Ordering::Acquire), 1);
            drop(client);
            conn_task.abort();
            let _ = conn_task.await;
            server_task.await.unwrap();
        });
    }

    #[test]
    fn tls_alpn_h2_and_tls_http1_multiplex_on_same_listener() {
        run_async(async {
            let tls = TlsMaterial::generate_self_signed().unwrap();
            let server_cfg = tls.tcp_server_config(true).unwrap();
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let service = MockService::new(Some(addr.port()));

            let svc = Arc::clone(&service);
            let acceptor = tokio_rustls::TlsAcceptor::from(server_cfg);
            let server_task = tokio::spawn(async move {
                for _ in 0..2 {
                    let (tcp, _) = listener.accept().await.unwrap();
                    let active = try_acquire_connection(&svc).unwrap();
                    let opts = TcpDispatchOptions {
                        enable_http2: true,
                        allow_cleartext: false,
                        tls_acceptor: Some(acceptor.clone()),
                    };
                    tokio::spawn(serve_tcp_connection(tcp, active, opts));
                }
            });

            // Client 1: TLS with ALPN h2.
            let h2_client_cfg = tls.test_client_config(vec![b"h2".to_vec()]);
            let connector = tokio_rustls::TlsConnector::from(h2_client_cfg);
            let tcp = TcpStream::connect(addr).await.unwrap();
            let server_name = rustls::pki_types::ServerName::try_from("localhost").unwrap();
            let tls_stream = connector.connect(server_name.clone(), tcp).await.unwrap();
            assert_eq!(
                tls_stream.get_ref().1.alpn_protocol(),
                Some(b"h2".as_slice())
            );
            let (mut h2_client, h2_conn) = h2::client::handshake(tls_stream).await.unwrap();
            tokio::spawn(async move {
                let _ = h2_conn.await;
            });
            let req = http::Request::builder()
                .method("GET")
                .uri("/v1/models")
                .body(())
                .unwrap();
            let (resp_fut, _) = h2_client.send_request(req, true).unwrap();
            let (status, _, body) = read_h2_response(resp_fut.await.unwrap()).await;
            assert_eq!(status, 200);
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["data"][0]["id"], "mdl_test");
            drop(h2_client);

            // Client 2: TLS with ALPN http/1.1 on the exact same listener.
            let h1_client_cfg = tls.test_client_config(vec![b"http/1.1".to_vec()]);
            let connector = tokio_rustls::TlsConnector::from(h1_client_cfg);
            let tcp = TcpStream::connect(addr).await.unwrap();
            let mut tls_stream = connector.connect(server_name, tcp).await.unwrap();
            assert_eq!(
                tls_stream.get_ref().1.alpn_protocol(),
                Some(b"http/1.1".as_slice())
            );
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            tls_stream
                .write_all(b"GET /info HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .await
                .unwrap();
            let mut resp = String::new();
            tls_stream.read_to_string(&mut resp).await.unwrap();
            assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "{resp}");
            assert!(resp.contains("Alt-Svc: h3="), "{resp}");
            assert!(resp.contains("\"model_id\":\"mdl_test\""), "{resp}");

            server_task.await.unwrap();
        });
    }
}
