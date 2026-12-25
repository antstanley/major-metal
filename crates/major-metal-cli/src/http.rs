use crate::{
    App, Result,
    admission::{Gate, Lease},
    cli::{Model, Network, Pool},
    handlers::{self, Kind},
    pool::Setup,
    sse,
    tls::TlsMaterial,
};
use major_metal_core::{
    limits::*,
    ports::{MemoryPressureState as Pressure, *},
    *,
};
use major_metal_metal::Pressure as Observer;
use major_metal_runtime::{CartridgePool, Error};
use serde_json::{Value, json};
use std::{
    fmt::Write as _,
    io::{ErrorKind, Read, Write},
    net::{TcpListener, TcpStream, UdpSocket},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU32, Ordering},
    },
    time::{Duration, Instant},
};

pub type Http<T> = std::result::Result<T, Failure>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Failure {
    Bad,
    Model,
    Body,
    Header,
    Pressure,
    Capacity,
    Queue,
    Internal,
    Disconnected,
}

impl Failure {
    pub fn runtime(e: Error) -> Self {
        match e {
            Error::Context | Error::Limit | Error::InvalidConfig => Self::Bad,
            Error::Backend(BackendError::Allocation | BackendError::Busy)
            | Error::Busy
            | Error::Budget(_) => Self::Capacity,
            _ => Self::Internal,
        }
    }
    pub(crate) fn status_code(self) -> u16 {
        match self {
            Self::Bad | Self::Model => 400,
            Self::Body => 413,
            Self::Header => 431,
            Self::Queue => 429,
            Self::Pressure | Self::Capacity => 503,
            Self::Internal | Self::Disconnected => 500,
        }
    }
    fn status(self) -> (&'static str, ErrorEnvelope) {
        let (status, code, message) = match self {
            Self::Bad => ("400 Bad Request", "invalid_request", "Invalid request"),
            Self::Model => ("400 Bad Request", "unknown_model", "Unknown model"),
            Self::Body => (
                "413 Payload Too Large",
                "body_too_large",
                "Request body too large",
            ),
            Self::Header => (
                "431 Request Header Fields Too Large",
                "header_too_large",
                "Header too large",
            ),
            Self::Pressure => (
                "503 Service Unavailable",
                "memory_pressure_critical",
                "Inference paused under memory pressure",
            ),
            Self::Capacity => (
                "503 Service Unavailable",
                "capacity",
                "Capacity unavailable",
            ),
            Self::Queue => (
                "429 Too Many Requests",
                "queue_full",
                "Inference queue unavailable",
            ),
            Self::Internal | Self::Disconnected => {
                ("500 Internal Server Error", "internal", "Generation failed")
            }
        };
        (status, ErrorEnvelope { code, message })
    }
    pub(crate) fn body(self, api: bool) -> Value {
        let (_, e) = self.status();
        let value = json!({"code":e.code,"message":e.message});
        if api { json!({"error":value}) } else { value }
    }
}

/// Serialize a JSON response body once, bounded by `HTTP_OUTPUT_BYTES_MAX`.
pub(crate) fn json_body(value: &Value) -> Http<String> {
    let body = value.to_string();
    if body.len() as u64 > HTTP_OUTPUT_BYTES_MAX {
        return Err(Failure::Internal);
    }
    assert!(!body.is_empty());
    assert!(body.len() as u64 <= HTTP_OUTPUT_BYTES_MAX);
    Ok(body)
}

/// Protocol-agnostic response writer shared by HTTP/1.1, HTTP/2, and HTTP/3.
pub(crate) trait Responder {
    fn connected(&mut self) -> bool;
    fn begin_sse(&mut self) -> Http<()>;
    fn send_event(&mut self, value: &Value) -> Http<()>;
    fn send_sse_raw(&mut self, bytes: &[u8]) -> Http<()>;
    fn send_json(&mut self, status_code: u16, reason: &str, value: &Value) -> Http<()>;
    fn finish_sse(&mut self) -> Http<()>;
}

/// Server abstraction shared by HTTP/1.1, HTTP/2, HTTP/3, and loopback protocol tests.
pub(crate) trait Service: Send + Sync + 'static {
    fn gate(&self) -> &Arc<Gate>;
    fn connections(&self) -> &AtomicU32;
    fn alt_svc_port(&self) -> Option<u16>;
    fn diagnostics(&self, path: &str) -> Http<Value>;
    fn dispatch(
        &self,
        kind: Kind,
        bytes: Vec<u8>,
        lease: Lease,
        responder: &mut impl Responder,
    ) -> Http<()>;
}

#[derive(Default)]
struct ShedState {
    pending: Option<Pressure>,
    shutdown: bool,
}
impl ShedState {
    fn enqueue(&mut self, pressure: Pressure) {
        // Preserve Critical if already queued so a subsequent Warning cannot mask it before shed runs.
        if self.pending != Some(Pressure::Critical) {
            self.pending = Some(pressure);
        }
    }
}
struct ShedWorker {
    state: Arc<(Mutex<ShedState>, Condvar)>,
    handle: Option<std::thread::JoinHandle<()>>,
}
impl ShedWorker {
    fn spawn(pool: Option<Arc<CartridgePool>>) -> Result<Self> {
        let state = Arc::new((Mutex::new(ShedState::default()), Condvar::new()));
        let worker_state = state.clone();
        let handle = std::thread::Builder::new()
            .name("shed".into())
            .spawn(move || {
                let (lock, cvar) = &*worker_state;
                loop {
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while guard.pending.is_none() && !guard.shutdown {
                        guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                    let pressure = guard.pending.take();
                    let shutdown = guard.shutdown;
                    drop(guard);
                    if let Some(p) = pressure {
                        let bytes = pool.as_ref().map(|pool| pool.shed()).transpose();
                        // Best-effort stderr diagnostic; memory shedding already completed.
                        let _ = writeln!(
                            std::io::stderr(),
                            "{}",
                            json!({"event":"memory_pressure","level":format!("{p:?}"),
                             "shed_bytes":bytes.as_ref().ok().and_then(|v| v.map(|b| b.0)),
                             "eviction_failed":bytes.is_err()})
                        );
                    }
                    if shutdown {
                        break;
                    }
                }
            })?;
        Ok(Self {
            state,
            handle: Some(handle),
        })
    }
    fn notify(&self, pressure: Pressure) {
        let (lock, cvar) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.enqueue(pressure);
        cvar.notify_one();
    }
}
impl Drop for ShedWorker {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.shutdown = true;
        cvar.notify_one();
        drop(guard);
        if let Some(handle) = self.handle.take() {
            // Shutdown drop path cannot propagate join errors.
            let _ = handle.join();
        }
    }
}

pub struct Server {
    pub app: App,
    pub pool: Option<Arc<CartridgePool>>,
    pub model: String,
    pub created: u64,
    pub(crate) gate: Arc<Gate>,
    connections: AtomicU32,
    alt_svc_port: Option<u16>,
    shed: ShedWorker,
}

fn family(app: &App) -> &'static str {
    match app.weights.manifest.weight_family {
        WeightFamily::Trellis => "trellis",
        WeightFamily::BlockQuant => "block_quant",
        WeightFamily::Fv51 => "fv51",
    }
}

impl Server {
    fn pressure(&self, p: Pressure) {
        self.gate
            .update(p, p != Pressure::Critical && self.app.recheck());
        if p != Pressure::Normal {
            // Signal the dedicated shed worker so the serial GCD queue never blocks on pool.shed().
            self.shed.notify(p);
        }
    }
}

impl Service for Server {
    fn gate(&self) -> &Arc<Gate> {
        &self.gate
    }
    fn connections(&self) -> &AtomicU32 {
        &self.connections
    }
    fn alt_svc_port(&self) -> Option<u16> {
        self.alt_svc_port
    }
    fn diagnostics(&self, path: &str) -> Http<Value> {
        let app = &self.app;
        let tier = match app.gpu.capability_tier() {
            MetalCapabilityTier::Metal4TensorOps => "metal4_tensor_ops",
            MetalCapabilityTier::Metal3Simdgroup => "metal3_simdgroup",
        };
        match path {
            "/v1/models" => Ok(
                json!({"object":"list","data":[{"object":"model","id":self.model,
      "created":self.created,"owned_by":"local","weight_family":family(app)}]}),
            ),
            "/info" => Ok(
                json!({"device_name":app.device.name,"tier":tier,"model_id":self.model,
      "weight_family":family(app),
        "effective_wired_cap_bytes":app.budget.effective_wired_cap_bytes.0,
      "headroom_bytes":app.budget.headroom_bytes.0}),
            ),
            "/health" => {
                let (active, queued, pressure, closed) = self.gate.snapshot();
                let level = match pressure {
                    Pressure::Normal => "normal",
                    Pressure::Warning => "warning",
                    Pressure::Critical => "critical",
                };
                let status = if closed {
                    "overloaded"
                } else if pressure == Pressure::Warning {
                    "degraded"
                } else {
                    "ready"
                };
                Ok(
                    json!({"status":status,"active_lanes":active,"max_lanes":self.gate.limit,
       "queued_requests":queued,"memory_pressure":level,
       "wired_memory_bytes":app.gpu.allocation_bytes().0}),
                )
            }
            _ => Err(Failure::Bad),
        }
    }
    fn dispatch(
        &self,
        kind: Kind,
        bytes: Vec<u8>,
        mut lease: Lease,
        responder: &mut impl Responder,
    ) -> Http<()> {
        let body_bytes = bytes.len() as u64;
        assert!(body_bytes > 0);
        assert!(body_bytes <= HTTP_BODY_BYTES_MAX);
        let prepared = handlers::prepare(self, kind, &bytes, &mut lease)?;
        drop(bytes);
        lease.release(body_bytes);
        lease.admit(|| responder.connected())?;
        let job = handlers::finalize(self, prepared, &mut lease)?;
        sse::respond(responder, self, job, &mut lease)
    }
}

pub(crate) struct Connection<S: Service>(pub(crate) Arc<S>);

pub(crate) fn try_acquire_connection<S: Service>(service: &Arc<S>) -> Option<Connection<S>> {
    service
        .connections()
        .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
            (n < HTTP_CONNS_MAX).then_some(n + 1)
        })
        .ok()
        .map(|_| Connection(Arc::clone(service)))
}

impl<S: Service> Drop for Connection<S> {
    fn drop(&mut self) {
        let old = self.0.connections().fetch_sub(1, Ordering::AcqRel);
        assert!(old > 0);
        assert!(old <= HTTP_CONNS_MAX);
    }
}

pub fn serve(mut model: Model, net: Network, pool: Option<Pool>) -> Result<()> {
    let loopback = net.bind.ip().is_loopback();
    if !loopback {
        if !net.allow_remote {
            return Err("non-loopback bind requires --allow-remote".into());
        }
        eprintln!("Security warning. This unauthenticated HTTP listener is reachable remotely.");
    }
    let tls = TlsMaterial::from_network(&net)?;
    if pool.is_some() {
        model.sparse.sparse = true
    }
    let mut setup = pool.map(|p| Setup::new(p, &model)).transpose()?;
    let app = App::open(&model, net.lanes, setup.as_mut(), true)?;
    let pool = setup.map(|p| p.open(&app)).transpose()?;
    let shed = ShedWorker::spawn(pool.clone())?;
    let listener = TcpListener::bind(net.bind)?;
    let local_addr = listener.local_addr()?;

    let quic_setup = if net.http3 {
        let mat = tls.as_ref().ok_or("--http3 requires TLS configuration")?;
        let quic_cfg = mat.quic_server_config()?;
        let udp = UdpSocket::bind(local_addr)?;
        udp.set_nonblocking(true)?;
        Some((quic_cfg, udp))
    } else {
        None
    };

    let s = Arc::new(Server {
        model: app.weights.manifest.id.to_string(),
        app,
        pool,
        created: SystemIds.unix_ms() / 1000,
        gate: Arc::new(Gate::new(net.lanes)),
        connections: AtomicU32::new(0),
        alt_svc_port: net.http3.then_some(local_addr.port()),
        shed,
    });
    let observer = Observer::default();
    let weak = Arc::downgrade(&s);
    observer.subscribe(Box::new(move |p| {
        if let Some(s) = weak.upgrade() {
            s.pressure(p)
        }
    }))?;

    let needs_async = net.http2 || net.http3 || tls.is_some();
    let runtime = if needs_async {
        Some(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(4)
                .max_blocking_threads(128)
                .thread_name("http-async")
                .enable_all()
                .build()?,
        )
    } else {
        None
    };
    let tls_acceptor = tls
        .as_ref()
        .map(|m| {
            m.tcp_server_config(net.http2)
                .map(tokio_rustls::TlsAcceptor::from)
        })
        .transpose()?;

    if let (Some(rt), Some((quic_cfg, udp))) = (&runtime, quic_setup) {
        let _guard = rt.enter();
        let endpoint = quinn::Endpoint::new(
            quinn::EndpointConfig::default(),
            Some(quic_cfg),
            udp,
            Arc::new(quinn::TokioRuntime),
        )?;
        let h3_server = Arc::clone(&s);
        rt.spawn(crate::http3::serve_endpoint(endpoint, h3_server));
    }

    eprintln!("Listening on {local_addr} for {}", s.model);
    if net.http2 {
        eprintln!("HTTP/2 enabled on {local_addr}");
    }
    if net.http3 {
        eprintln!("HTTP/3 (QUIC/UDP) listening on {local_addr}");
    }
    if let Some(ref mat) = tls {
        if mat.self_signed {
            eprintln!(
                "TLS self-signed certificate SHA-256: {}",
                mat.fingerprint_sha256
            );
        } else {
            eprintln!(
                "TLS enabled (certificate SHA-256: {})",
                mat.fingerprint_sha256
            );
        }
    }

    let tcp_opts = TcpDispatchOptions {
        enable_http2: net.http2,
        allow_cleartext: tls_acceptor.is_none() || loopback,
        tls_acceptor,
    };

    for result in listener.incoming() {
        let socket = match result {
            Ok(socket) => socket,
            Err(e) => {
                // Transient accept error; log and back off briefly before retrying.
                let _ = writeln!(std::io::stderr(), "accept failed: {e}");
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
        };
        // Disable Nagle's algorithm to avoid Delayed-ACK stalls on small SSE frames.
        let _ = socket.set_nodelay(true);
        let Some(active) = try_acquire_connection(&s) else {
            if tcp_opts.tls_acceptor.is_none() {
                Client::with_alt_svc(socket, s.alt_svc_port).fail_fast(Failure::Capacity);
            }
            continue;
        };
        if let Some(ref rt) = runtime {
            if tcp_opts.tls_acceptor.is_none() && !tcp_opts.enable_http2 {
                spawn_http1_thread(socket, active);
            } else {
                let opts = tcp_opts.clone();
                if let Err(e) = socket.set_nonblocking(true) {
                    // Best-effort stderr diagnostic; drop accepted socket.
                    let _ = writeln!(std::io::stderr(), "set_nonblocking failed: {e}");
                    continue;
                }
                rt.spawn(async move {
                    match tokio::net::TcpStream::from_std(socket) {
                        Ok(tcp) => serve_tcp_connection(tcp, active, opts).await,
                        Err(e) => {
                            // Failed to register accepted socket with Tokio reactor; drop connection.
                            let _ = writeln!(std::io::stderr(), "tokio tcp adopt failed: {e}");
                        }
                    }
                });
            }
        } else {
            spawn_http1_thread(socket, active);
        }
    }
    Ok(())
}

fn spawn_http1_thread<S: Service>(socket: TcpStream, active: Connection<S>) {
    if let Err(e) = std::thread::Builder::new()
        .name("http".into())
        .spawn(move || serve_http1(Transport::Plain(socket), &active))
    {
        // Thread spawn failure drops `active`, releasing the connection slot immediately.
        let _ = writeln!(std::io::stderr(), "http worker spawn failed: {e}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[derive(Clone)]
pub(crate) struct TcpDispatchOptions {
    pub(crate) enable_http2: bool,
    pub(crate) allow_cleartext: bool,
    pub(crate) tls_acceptor: Option<tokio_rustls::TlsAcceptor>,
}

const H2_PREFACE: &[u8; 24] = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";
const TLS_HANDSHAKE_BYTE: u8 = 0x16;
const MAX_PREFACE_PEEKS: usize = 1_500;
const PREFACE_BACKOFF_MAX_MS: u64 = 25;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TcpProtocol {
    Http1,
    H2c,
    Tls,
}

pub(crate) async fn classify_tcp_async(
    tcp: &tokio::net::TcpStream,
    allow_tls: bool,
    allow_h2c: bool,
) -> Http<TcpProtocol> {
    if !allow_tls && !allow_h2c {
        return Ok(TcpProtocol::Http1);
    }
    assert!(allow_tls || allow_h2c);
    let deadline = tokio::time::Instant::now() + Duration::from_millis(HTTP_READ_TIMEOUT_MS);
    let mut buf = [0u8; 24];
    let mut prev_len = 0usize;
    let mut backoff_ms = 1u64;
    for _ in 0..MAX_PREFACE_PEEKS {
        let now = tokio::time::Instant::now();
        let Some(remaining) = deadline.checked_duration_since(now) else {
            return Err(Failure::Bad);
        };
        let n = match tokio::time::timeout(remaining, tcp.peek(&mut buf)).await {
            Ok(Ok(0)) => return Err(Failure::Disconnected),
            Ok(Ok(n)) => n,
            Ok(Err(_)) | Err(_) => return Err(Failure::Disconnected),
        };
        assert!(n <= buf.len());
        if allow_tls && buf[0] == TLS_HANDSHAKE_BYTE {
            return Ok(TcpProtocol::Tls);
        }
        if !allow_h2c {
            return Ok(TcpProtocol::Http1);
        }
        if !H2_PREFACE.starts_with(&buf[..n]) {
            return Ok(TcpProtocol::Http1);
        }
        if n >= H2_PREFACE.len() {
            return Ok(TcpProtocol::H2c);
        }
        if n == prev_len {
            let sleep_for = Duration::from_millis(backoff_ms).min(remaining);
            tokio::time::sleep(sleep_for).await;
            backoff_ms = (backoff_ms * 2).min(PREFACE_BACKOFF_MAX_MS);
        } else {
            prev_len = n;
            backoff_ms = 1;
        }
    }
    Err(Failure::Bad)
}

pub(crate) async fn serve_tcp_connection<S: Service>(
    tcp: tokio::net::TcpStream,
    active: Connection<S>,
    opts: TcpDispatchOptions,
) {
    let allow_tls = opts.tls_acceptor.is_some();
    let allow_h2c = opts.enable_http2 && opts.allow_cleartext;
    let Ok(proto) = classify_tcp_async(&tcp, allow_tls, allow_h2c).await else {
        return;
    };
    match proto {
        TcpProtocol::Tls => {
            let Some(acceptor) = opts.tls_acceptor else {
                return;
            };
            let handshake = tokio::time::timeout(
                Duration::from_millis(HTTP_READ_TIMEOUT_MS),
                acceptor.accept(tcp),
            )
            .await;
            let Ok(Ok(tls_stream)) = handshake else {
                return;
            };
            let alpn = tls_stream.get_ref().1.alpn_protocol();
            if opts.enable_http2 && alpn == Some(b"h2") {
                crate::http2::serve_connection(tls_stream, active).await;
                return;
            }
            let (tcp_inner, conn) = tls_stream.into_inner();
            let Ok(std_tcp) = tcp_inner.into_std() else {
                return;
            };
            if std_tcp.set_nonblocking(false).is_err() {
                return;
            }
            let tls_transport = Transport::Tls(Box::new(rustls::StreamOwned::new(conn, std_tcp)));
            // Blocking HTTP/1.1 handler owns `active` until completion.
            let _ = tokio::task::spawn_blocking(move || serve_http1(tls_transport, &active)).await;
        }
        TcpProtocol::H2c => {
            crate::http2::serve_connection(tcp, active).await;
        }
        TcpProtocol::Http1 => {
            if !opts.allow_cleartext {
                return;
            }
            let Ok(std_tcp) = tcp.into_std() else {
                return;
            };
            if std_tcp.set_nonblocking(false).is_err() {
                return;
            }
            // Blocking HTTP/1.1 handler owns `active` until completion.
            let _ = tokio::task::spawn_blocking(move || {
                serve_http1(Transport::Plain(std_tcp), &active)
            })
            .await;
        }
    }
}

fn serve_http1<S: Service>(transport: Transport, active: &Connection<S>) {
    let mut client = Client::from_transport(transport, active.0.alt_svc_port());
    if let Err(e) = client.route(&*active.0) {
        client.fail(e);
    }
}

pub(crate) const HEADER_COUNT: usize = 128;
const HEAD_INITIAL_CAP: usize = 4096;
const IO_BYTES: usize = 8192;
pub(crate) const HTTP_BODY_IDLE_TIMEOUT_MS: u64 = 5_000;
const FAST_REJECT_TIMEOUT_MS: u64 = 50;
const MAX_EINTR_RETRIES: usize = 64;
const TLS_PROBE_READS_MAX: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FramedRoute {
    Get {
        path: String,
    },
    Post {
        kind: Kind,
        declared_len: Option<usize>,
    },
}

/// Shared header and route validation for HTTP/2 and HTTP/3 framed requests.
pub(crate) fn validate_framed_request(
    method: &http::Method,
    path: &str,
    headers: &http::HeaderMap,
) -> Http<FramedRoute> {
    if headers.len() > HEADER_COUNT {
        return Err(Failure::Header);
    }
    let mut total_header_bytes = path.len() as u64;
    if total_header_bytes > HTTP_HEADER_BYTES_MAX {
        return Err(Failure::Header);
    }
    let mut declared_len: Option<usize> = None;
    for (name, value) in headers {
        let entry_bytes = (name.as_str().len() as u64)
            .checked_add(value.len() as u64)
            .and_then(|n| n.checked_add(4))
            .ok_or(Failure::Header)?;
        total_header_bytes = total_header_bytes
            .checked_add(entry_bytes)
            .ok_or(Failure::Header)?;
        if total_header_bytes > HTTP_HEADER_BYTES_MAX {
            return Err(Failure::Header);
        }
        match name.as_str() {
            "content-length" => {
                if declared_len.is_some()
                    || value.is_empty()
                    || !value.as_bytes().iter().all(u8::is_ascii_digit)
                {
                    return Err(Failure::Bad);
                }
                let n = value
                    .to_str()
                    .map_err(|_| Failure::Bad)?
                    .parse::<u64>()
                    .map_err(|_| Failure::Body)?;
                if n > HTTP_BODY_BYTES_MAX {
                    return Err(Failure::Body);
                }
                declared_len = Some(usize::try_from(n).map_err(|_| Failure::Body)?);
            }
            "transfer-encoding" | "content-encoding" => return Err(Failure::Bad),
            _ => {}
        }
    }
    assert!(headers.len() <= HEADER_COUNT);
    assert!(total_header_bytes <= HTTP_HEADER_BYTES_MAX);

    if method == http::Method::GET {
        if declared_len.unwrap_or(0) != 0 {
            return Err(Failure::Bad);
        }
        return Ok(FramedRoute::Get {
            path: path.to_string(),
        });
    }
    if method != http::Method::POST {
        return Err(Failure::Bad);
    }
    if declared_len == Some(0) {
        return Err(Failure::Bad);
    }
    let kind = match path {
        "/v1/chat/completions" => Kind::Chat,
        "/v1/completions" => Kind::Completion,
        "/generate" => Kind::Native,
        _ => return Err(Failure::Bad),
    };
    Ok(FramedRoute::Post { kind, declared_len })
}

enum Transport {
    Plain(TcpStream),
    Tls(Box<rustls::StreamOwned<rustls::ServerConnection, TcpStream>>),
}

impl Transport {
    fn socket(&self) -> &TcpStream {
        match self {
            Self::Plain(s) => s,
            Self::Tls(t) => &t.sock,
        }
    }
    fn is_tls(&self) -> bool {
        matches!(self, Self::Tls(_))
    }
    /// Probe peer liveness without blocking and without consuming request bytes.
    fn peer_open(&mut self) -> bool {
        if self.socket().set_nonblocking(true).is_err() {
            return false;
        }
        let live = match self {
            Self::Plain(s) => match s.peek(&mut [0]) {
                Ok(n) => n > 0,
                Err(e) => would_block(&e),
            },
            Self::Tls(t) => tls_peer_open(t),
        };
        if self.socket().set_nonblocking(false).is_err() {
            return false;
        }
        live
    }
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(t) => t.read(buf),
        }
    }
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(s) => s.write(buf),
            Self::Tls(t) => t.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Plain(s) => s.flush(),
            Self::Tls(t) => t.flush(),
        }
    }
}

fn would_block(e: &std::io::Error) -> bool {
    matches!(
        e.kind(),
        ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
    )
}

/// Decrypt pending TLS records on a nonblocking socket to find a `close_notify` alert or EOF.
///
/// A raw `peek` cannot tell an alert from request bytes, so a peer that closes TLS gracefully
/// would look alive. Decrypted plaintext stays buffered in `conn` for later reads.
fn tls_peer_open(t: &mut rustls::StreamOwned<rustls::ServerConnection, TcpStream>) -> bool {
    for _ in 0..TLS_PROBE_READS_MAX {
        match t.conn.read_tls(&mut t.sock) {
            Ok(0) => return false,
            Ok(_) => match t.conn.process_new_packets() {
                Ok(state) if state.peer_has_closed() => return false,
                Ok(_) => {}
                Err(_) => return false,
            },
            Err(e) if would_block(&e) => return true,
            // rustls reports a full plaintext buffer as `Other`: the peer is alive and pipelining.
            Err(e) => return e.kind() == ErrorKind::Other,
        }
    }
    true
}

impl Drop for Transport {
    fn drop(&mut self) {
        if let Self::Tls(t) = self {
            // Best-effort TLS close_notify with a short timeout so strict TLS 1.3 peers see clean EOF.
            let _ = t
                .sock
                .set_write_timeout(Some(Duration::from_millis(FAST_REJECT_TIMEOUT_MS)));
            t.conn.send_close_notify();
            let _ = t.flush();
        }
    }
}

pub struct Client {
    transport: Transport,
    api: bool,
    started: bool,
    alt_svc_port: Option<u16>,
    write_timeout: Option<Duration>,
}

struct Head {
    method: String,
    path: String,
    size: usize,
    expect: bool,
}

fn parse_header(bytes: &[u8]) -> Http<Head> {
    let mut headers = [httparse::EMPTY_HEADER; HEADER_COUNT];
    let mut r = httparse::Request::new(&mut headers);
    let status = r.parse(bytes).map_err(|e| match e {
        httparse::Error::TooManyHeaders => Failure::Header,
        _ => Failure::Bad,
    })?;
    if status.is_partial() || r.version != Some(1) {
        return Err(Failure::Bad);
    }
    let mut length = None;
    let mut expect = false;
    for h in r.headers {
        match h.name.to_ascii_lowercase().as_str() {
            "content-length" => {
                if length.is_some() || h.value.is_empty() || !h.value.iter().all(u8::is_ascii_digit)
                {
                    return Err(Failure::Bad);
                }
                let n = str::from_utf8(h.value)
                    .map_err(|_| Failure::Bad)?
                    .parse::<u64>()
                    .map_err(|_| Failure::Body)?;
                if n > HTTP_BODY_BYTES_MAX {
                    return Err(Failure::Body);
                }
                length = Some(usize::try_from(n).map_err(|_| Failure::Body)?);
            }
            "transfer-encoding" | "content-encoding" => return Err(Failure::Bad),
            "expect" if h.value.eq_ignore_ascii_case(b"100-continue") => expect = true,
            "expect" => return Err(Failure::Bad),
            _ => {}
        }
    }
    Ok(Head {
        method: r.method.ok_or(Failure::Bad)?.into(),
        path: r.path.ok_or(Failure::Bad)?.into(),
        size: length.unwrap_or(0),
        expect,
    })
}

fn io<T>(r: std::io::Result<T>) -> Http<T> {
    r.map_err(|_| Failure::Disconnected)
}

impl Client {
    #[cfg(test)]
    pub(crate) fn new(socket: TcpStream) -> Self {
        Self::with_alt_svc(socket, None)
    }
    pub(crate) fn with_alt_svc(socket: TcpStream, alt_svc_port: Option<u16>) -> Self {
        Self::from_transport(Transport::Plain(socket), alt_svc_port)
    }
    fn from_transport(transport: Transport, alt_svc_port: Option<u16>) -> Self {
        Self {
            transport,
            api: false,
            started: false,
            alt_svc_port,
            write_timeout: None,
        }
    }
    pub fn connected(&mut self) -> bool {
        self.transport.peer_open()
    }
    pub fn write(&mut self, bytes: &[u8]) -> Http<()> {
        self.write_with_timeout(bytes, Duration::from_millis(HTTP_WRITE_TIMEOUT_MS))
    }
    fn write_with_timeout(&mut self, mut bytes: &[u8], timeout: Duration) -> Http<()> {
        let now = Instant::now();
        let mut first = true;
        for _ in 0..bytes.len() {
            if bytes.is_empty() {
                break;
            }
            let mut written = None;
            for _ in 0..MAX_EINTR_RETRIES {
                let left = if first {
                    timeout
                } else {
                    timeout
                        .checked_sub(now.elapsed())
                        .ok_or(Failure::Disconnected)?
                };
                if left.is_zero() {
                    return Err(Failure::Disconnected);
                }
                if self.write_timeout != Some(left) {
                    io(self.transport.socket().set_write_timeout(Some(left)))?;
                    self.write_timeout = Some(left);
                }
                first = false;
                match self.transport.write(bytes) {
                    Ok(n) => {
                        written = Some(n);
                        break;
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => return Err(Failure::Disconnected),
                }
            }
            let n = written.ok_or(Failure::Disconnected)?;
            if n == 0 {
                return Err(Failure::Disconnected);
            }
            bytes = &bytes[n..];
        }
        assert!(bytes.is_empty());
        if self.transport.is_tls() {
            for _ in 0..MAX_EINTR_RETRIES {
                let left = timeout
                    .checked_sub(now.elapsed())
                    .ok_or(Failure::Disconnected)?;
                if left.is_zero() {
                    return Err(Failure::Disconnected);
                }
                if self.write_timeout != Some(left) {
                    io(self.transport.socket().set_write_timeout(Some(left)))?;
                    self.write_timeout = Some(left);
                }
                match self.transport.flush() {
                    Ok(()) => return Ok(()),
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => return Err(Failure::Disconnected),
                }
            }
            return Err(Failure::Disconnected);
        }
        Ok(())
    }
    fn write_alt_svc_header(&self, wire: &mut String) {
        if let Some(port) = self.alt_svc_port {
            // Writing into an in-memory String is infallible.
            let _ = write!(wire, "Alt-Svc: h3=\":{port}\"; ma=86400\r\n");
        }
    }
    pub fn json(&mut self, status: &str, v: &Value) -> Http<()> {
        self.json_with_timeout(status, v, Duration::from_millis(HTTP_WRITE_TIMEOUT_MS))
    }
    fn json_with_timeout(&mut self, status: &str, v: &Value, timeout: Duration) -> Http<()> {
        let body = v.to_string();
        if body.len() as u64 > HTTP_OUTPUT_BYTES_MAX {
            return Err(Failure::Internal);
        }
        let mut wire = String::with_capacity(192 + body.len());
        let _ = write!(
            wire,
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        self.write_alt_svc_header(&mut wire);
        wire.push_str("\r\n");
        wire.push_str(&body);
        self.write_with_timeout(wire.as_bytes(), timeout)
    }
    fn fail(&mut self, e: Failure) {
        if e == Failure::Disconnected {
            return;
        }
        let v = e.body(self.api);
        let result = if self.started {
            self.event(&v)
        } else {
            self.json(e.status().0, &v)
        };
        if result.is_err() {
            // Peer already closed; diagnostic log only.
            let _ = writeln!(
                std::io::stderr(),
                "client disconnected while writing error response"
            );
        }
    }
    fn fail_fast(&mut self, e: Failure) {
        if e == Failure::Disconnected {
            return;
        }
        let v = e.body(self.api);
        // Best-effort fast rejection when at HTTP_CONNS_MAX.
        let _ = self.json_with_timeout(
            e.status().0,
            &v,
            Duration::from_millis(FAST_REJECT_TIMEOUT_MS),
        );
    }
    pub fn begin(&mut self) -> Http<()> {
        let mut head = String::with_capacity(192);
        head.push_str(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n",
        );
        self.write_alt_svc_header(&mut head);
        head.push_str("\r\n");
        self.write(head.as_bytes())?;
        self.started = true;
        Ok(())
    }
    pub fn event(&mut self, value: &Value) -> Http<()> {
        let data = format!("data: {value}\n\n");
        if data.len() as u64 > HTTP_OUTPUT_BYTES_MAX {
            return Err(Failure::Internal);
        }
        self.write(data.as_bytes())
    }
    fn read_bounded(&mut self, buf: &mut [u8], start: Instant, idle: Duration) -> Http<usize> {
        let total = Duration::from_millis(HTTP_READ_TIMEOUT_MS);
        let idle_start = Instant::now();
        for _ in 0..MAX_EINTR_RETRIES {
            let left = total.checked_sub(start.elapsed()).ok_or(Failure::Bad)?;
            let idle_left = idle.checked_sub(idle_start.elapsed()).ok_or(Failure::Bad)?;
            let timeout = left.min(idle_left);
            if timeout.is_zero() {
                return Err(Failure::Bad);
            }
            io(self.transport.socket().set_read_timeout(Some(timeout)))?;
            match self.transport.read(buf) {
                Ok(0) => return Err(Failure::Disconnected),
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => return Err(Failure::Bad),
            }
        }
        Err(Failure::Bad)
    }
    fn head(&mut self, start: Instant) -> Http<(Head, Vec<u8>)> {
        let cap = usize::try_from(HTTP_HEADER_BYTES_MAX).map_err(|_| Failure::Internal)?;
        let mut bytes = Vec::with_capacity(HEAD_INITIAL_CAP);
        let mut buf = [0; IO_BYTES];
        let total = Duration::from_millis(HTTP_READ_TIMEOUT_MS);
        for _ in 0..cap {
            let offset = bytes.len().saturating_sub(3);
            let n = self.read_bounded(&mut buf[..IO_BYTES.min(cap - bytes.len())], start, total)?;
            bytes.extend_from_slice(&buf[..n]);
            self.api = bytes.starts_with(b"POST /v1/") || bytes.starts_with(b"GET /v1/");
            if let Some(at) = bytes[offset..].windows(4).position(|s| s == b"\r\n\r\n") {
                let end = offset + at + 4;
                let head = parse_header(&bytes[..end])?;
                return Ok((head, bytes.split_off(end)));
            }
            if bytes.len() >= cap {
                break;
            }
        }
        Err(Failure::Header)
    }
    fn body(
        &mut self,
        mut buf: Vec<u8>,
        h: &Head,
        start: Instant,
        lease: &mut Lease,
    ) -> Http<Vec<u8>> {
        if h.size == 0 || buf.len() > h.size {
            return Err(Failure::Bad);
        }
        if !buf.is_empty() {
            lease.charge(buf.len() as u64)?;
        }
        if h.expect && buf.len() < h.size {
            self.write(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        }
        let mut chunk = [0u8; IO_BYTES];
        let idle = Duration::from_millis(HTTP_BODY_IDLE_TIMEOUT_MS);
        let max_reads = h.size.saturating_sub(buf.len());
        for _ in 0..max_reads {
            let remaining = h.size - buf.len();
            if remaining == 0 {
                break;
            }
            let want = IO_BYTES.min(remaining);
            let n = self.read_bounded(&mut chunk[..want], start, idle)?;
            lease.charge(n as u64)?;
            buf.extend_from_slice(&chunk[..n]);
        }
        assert_eq!(buf.len(), h.size);
        assert!(h.size as u64 <= HTTP_BODY_BYTES_MAX);
        Ok(buf)
    }
    fn route<S: Service>(&mut self, s: &S) -> Http<()> {
        let start = Instant::now();
        let (head, rest) = self.head(start)?;
        if head.method == "GET" && head.size == 0 {
            return self.json("200 OK", &s.diagnostics(&head.path)?);
        }
        if head.method != "POST" {
            return Err(Failure::Bad);
        }
        let kind = match head.path.as_str() {
            "/v1/chat/completions" => Kind::Chat,
            "/v1/completions" => Kind::Completion,
            "/generate" => Kind::Native,
            _ => return Err(Failure::Bad),
        };
        s.gate().check_ready()?;
        let mut lease = s.gate().lease();
        let bytes = self.body(rest, &head, start, &mut lease)?;
        s.dispatch(kind, bytes, lease, self)
    }
}

impl Responder for Client {
    fn connected(&mut self) -> bool {
        Client::connected(self)
    }
    fn begin_sse(&mut self) -> Http<()> {
        self.begin()
    }
    fn send_event(&mut self, value: &Value) -> Http<()> {
        self.event(value)
    }
    fn send_sse_raw(&mut self, bytes: &[u8]) -> Http<()> {
        self.write(bytes)
    }
    fn send_json(&mut self, status_code: u16, reason: &str, value: &Value) -> Http<()> {
        let status = format!("{status_code} {reason}");
        self.json(&status, value)
    }
    fn finish_sse(&mut self) -> Http<()> {
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use major_metal_core::ports::MemoryPressureState as Pressure;

    pub(crate) struct MockService {
        pub(crate) gate: Arc<Gate>,
        pub(crate) connections: AtomicU32,
        pub(crate) alt_svc_port: Option<u16>,
        /// Requests abandoned because the responder reported a peer disconnect.
        pub(crate) cancelled: AtomicU32,
    }

    const MOCK_DELAY_POLL_MS: u64 = 20;
    const MOCK_DELAY_MAX_MS: u64 = 120_000;
    const MOCK_PAD_BYTES_MAX: u64 = 4 * 1024 * 1024;

    impl MockService {
        pub(crate) fn new(alt_svc_port: Option<u16>) -> Arc<Self> {
            let gate = Arc::new(Gate::new(2));
            gate.update(Pressure::Normal, true);
            Arc::new(Self {
                gate,
                connections: AtomicU32::new(0),
                alt_svc_port,
                cancelled: AtomicU32::new(0),
            })
        }
    }

    impl Service for MockService {
        fn gate(&self) -> &Arc<Gate> {
            &self.gate
        }
        fn connections(&self) -> &AtomicU32 {
            &self.connections
        }
        fn alt_svc_port(&self) -> Option<u16> {
            self.alt_svc_port
        }
        fn diagnostics(&self, path: &str) -> Http<Value> {
            match path {
                "/health" => Ok(json!({"status":"ready","active_lanes":0,"max_lanes":2})),
                "/info" => Ok(json!({"model_id":"mdl_test","tier":"metal3_simdgroup"})),
                "/v1/models" => Ok(json!({"object":"list","data":[{"id":"mdl_test"}]})),
                _ => Err(Failure::Bad),
            }
        }
        fn dispatch(
            &self,
            kind: Kind,
            bytes: Vec<u8>,
            mut lease: Lease,
            responder: &mut impl Responder,
        ) -> Http<()> {
            let body_bytes = bytes.len() as u64;
            let v: Value = serde_json::from_slice(&bytes).map_err(|_| Failure::Bad)?;
            drop(bytes);
            lease.release(body_bytes);
            if v.get("fail_before_sse").and_then(Value::as_bool) == Some(true) {
                return Err(Failure::Bad);
            }
            lease.admit(|| responder.connected())?;
            // `delay_ms` models a long silent generation that polls peer liveness.
            let delay_ms = v.get("delay_ms").and_then(Value::as_u64).unwrap_or(0);
            assert!(delay_ms <= MOCK_DELAY_MAX_MS);
            let deadline = Instant::now() + Duration::from_millis(delay_ms);
            for _ in 0..=(delay_ms / MOCK_DELAY_POLL_MS) {
                if Instant::now() >= deadline {
                    break;
                }
                if !responder.connected() {
                    self.cancelled.fetch_add(1, Ordering::AcqRel);
                    return Err(Failure::Disconnected);
                }
                std::thread::sleep(Duration::from_millis(MOCK_DELAY_POLL_MS));
            }
            // `pad` models a response larger than transport flow-control windows.
            let pad_bytes = v.get("pad").and_then(Value::as_u64).unwrap_or(0);
            assert!(pad_bytes <= MOCK_PAD_BYTES_MAX);
            let pad = "x".repeat(usize::try_from(pad_bytes).map_err(|_| Failure::Bad)?);
            let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
            if !stream && pad_bytes > 0 {
                return responder.send_json(200, "OK", &json!({"id":"gen_mock","pad":pad}));
            }
            if !stream {
                let payload = match kind {
                    Kind::Chat => {
                        json!({"id":"chk_mock","choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}]})
                    }
                    Kind::Completion => {
                        json!({"id":"gen_mock","choices":[{"index":0,"text":"ok"}]})
                    }
                    Kind::Native => {
                        json!({"id":"gen_mock","text":"ok","thinking":"","prompt_tokens":1,"completion_tokens":1,"prefill_ms":1.0,"decode_tok_s":100.0})
                    }
                };
                return responder.send_json(200, "OK", &payload);
            }
            responder.begin_sse()?;
            if pad_bytes > 0 {
                responder.send_event(&json!({"id":"gen_mock","pad":pad}))?;
            }
            if v.get("fail_mid_sse").and_then(Value::as_bool) == Some(true) {
                return Err(Failure::Internal);
            }
            match kind {
                Kind::Chat => {
                    responder.send_event(&json!({"id":"chk_mock","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}))?;
                    responder.send_event(&json!({"id":"chk_mock","choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}]}))?;
                    responder.send_sse_raw(b": keep-alive\n\n")?;
                    responder.send_event(&json!({"id":"chk_mock","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}))?;
                }
                Kind::Completion => {
                    responder.send_event(&json!({"id":"gen_mock","choices":[{"index":0,"text":"world","finish_reason":null}]}))?;
                    responder.send_event(&json!({"id":"gen_mock","choices":[{"index":0,"text":"","finish_reason":"stop"}]}))?;
                }
                Kind::Native => {
                    responder.send_event(&json!({"id":"gen_mock","thinking":"plan"}))?;
                    responder.send_event(&json!({"id":"gen_mock","text":"answer"}))?;
                    responder.send_event(&json!({"id":"gen_mock","finish_reason":"stop","prompt_tokens":2,"completion_tokens":3,"prefill_ms":1.5,"decode_tok_s":250.0}))?;
                }
            }
            responder.send_sse_raw(b"data: [DONE]\n\n")?;
            responder.finish_sse()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn limits_and_framing() {
        for n in [
            HTTP_BODY_BYTES_MAX - 1,
            HTTP_BODY_BYTES_MAX,
            HTTP_BODY_BYTES_MAX + 1,
        ] {
            let h = format!("POST /generate HTTP/1.1\r\nContent-Length: {n}\r\n\r\n");
            assert_eq!(parse_header(h.as_bytes()).is_ok(), n <= HTTP_BODY_BYTES_MAX);
        }
        for header in [
            "Content-Length: 1\r\nContent-Length: 1",
            "Transfer-Encoding: chunked",
            "Content-Length: -1",
            "Content-Length: +1",
        ] {
            let h = format!("POST /generate HTTP/1.1\r\n{header}\r\n\r\n");
            assert!(parse_header(h.as_bytes()).is_err());
        }
        assert!(Failure::Capacity.body(true)["error"]["code"].is_string());
        assert!(Failure::Pressure.body(false)["code"].is_string());
    }
    #[test]
    fn rejects_more_than_128_headers() {
        let mut ok_req = String::from("GET /health HTTP/1.1\r\n");
        for i in 0..HEADER_COUNT {
            let _ = write!(ok_req, "X-H-{i}: v\r\n");
        }
        ok_req.push_str("\r\n");
        assert!(parse_header(ok_req.as_bytes()).is_ok());

        let mut too_many = String::from("GET /health HTTP/1.1\r\n");
        for i in 0..=HEADER_COUNT {
            let _ = write!(too_many, "X-H-{i}: v\r\n");
        }
        too_many.push_str("\r\n");
        assert_eq!(
            parse_header(too_many.as_bytes()).err(),
            Some(Failure::Header)
        );
    }
    #[test]
    fn framed_request_validation_enforces_headers_and_body_bounds() {
        let mut headers = http::HeaderMap::new();
        assert_eq!(
            validate_framed_request(&http::Method::GET, "/health", &headers),
            Ok(FramedRoute::Get {
                path: "/health".into()
            })
        );
        assert_eq!(
            validate_framed_request(&http::Method::POST, "/generate", &headers),
            Ok(FramedRoute::Post {
                kind: Kind::Native,
                declared_len: None
            })
        );
        headers.insert(
            http::header::CONTENT_ENCODING,
            http::HeaderValue::from_static("gzip"),
        );
        assert_eq!(
            validate_framed_request(&http::Method::POST, "/generate", &headers),
            Err(Failure::Bad)
        );
        headers.clear();
        let over = (HTTP_BODY_BYTES_MAX + 1).to_string();
        headers.insert(
            http::header::CONTENT_LENGTH,
            http::HeaderValue::from_str(&over).unwrap(),
        );
        assert_eq!(
            validate_framed_request(&http::Method::POST, "/generate", &headers),
            Err(Failure::Body)
        );
        headers.clear();
        for i in 0..=HEADER_COUNT {
            let name = http::header::HeaderName::from_bytes(format!("x-h-{i}").as_bytes()).unwrap();
            headers.insert(name, http::HeaderValue::from_static("v"));
        }
        assert_eq!(
            validate_framed_request(&http::Method::GET, "/health", &headers),
            Err(Failure::Header)
        );
        // Oversized path with zero headers must return 431 without panicking.
        headers.clear();
        let huge_path = format!(
            "/{}",
            "a".repeat(usize::try_from(HTTP_HEADER_BYTES_MAX).unwrap())
        );
        assert_eq!(
            validate_framed_request(&http::Method::GET, &huge_path, &headers),
            Err(Failure::Header)
        );
    }
    fn socket_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        (server, client)
    }
    #[test]
    fn incremental_body_reads_chunks_and_rejects_premature_eof_without_upfront_charge() {
        let gate = Arc::new(Gate::new(1));
        gate.update(Pressure::Normal, true);

        // Premature EOF on a large declared Content-Length fails without reserving 16 MiB.
        let (server, writer) = socket_pair();
        drop(writer);
        let mut client = Client::new(server);
        let mut lease = gate.lease();
        let huge = Head {
            method: "POST".into(),
            path: "/generate".into(),
            size: usize::try_from(HTTP_BODY_BYTES_MAX).unwrap(),
            expect: false,
        };
        assert_eq!(
            client.body(Vec::new(), &huge, Instant::now(), &mut lease),
            Err(Failure::Disconnected)
        );
        // Budget remains completely untouched when zero bytes were received.
        drop(lease);

        // Multi-chunk body with leftover initial bytes reads completely and rejects oversized rest.
        let (server, mut writer) = socket_pair();
        let payload: Vec<u8> = (0..(IO_BYTES * 2 + 123))
            .map(|i| u8::try_from(i % 251).unwrap())
            .collect();
        let initial = payload[..37].to_vec();
        let rest = payload[37..].to_vec();
        let sender = std::thread::spawn(move || {
            writer.write_all(&rest).unwrap();
        });
        let mut client = Client::new(server);
        let mut lease = gate.lease();
        let head = Head {
            method: "POST".into(),
            path: "/generate".into(),
            size: payload.len(),
            expect: false,
        };
        let received = client
            .body(initial, &head, Instant::now(), &mut lease)
            .unwrap();
        sender.join().unwrap();
        assert_eq!(received, payload);
        lease.release(received.len() as u64);

        // Oversized initial buffer (> Content-Length) is rejected cleanly.
        let (server, _writer) = socket_pair();
        let mut client = Client::new(server);
        let small = Head {
            method: "POST".into(),
            path: "/generate".into(),
            size: 4,
            expect: false,
        };
        assert_eq!(
            client.body(vec![1, 2, 3, 4, 5], &small, Instant::now(), &mut lease),
            Err(Failure::Bad)
        );
    }
    #[test]
    fn expect_continue_only_sent_when_body_incomplete() {
        let gate = Arc::new(Gate::new(1));
        gate.update(Pressure::Normal, true);

        // When body is already completely buffered, 100 Continue is omitted.
        let (server, mut peer) = socket_pair();
        peer.set_read_timeout(Some(Duration::from_millis(50)))
            .unwrap();
        let mut client = Client::new(server);
        let mut lease = gate.lease();
        let head = Head {
            method: "POST".into(),
            path: "/generate".into(),
            size: 2,
            expect: true,
        };
        let body = client
            .body(b"{}".to_vec(), &head, Instant::now(), &mut lease)
            .unwrap();
        assert_eq!(body, b"{}");
        drop(client);
        let mut wire = Vec::new();
        peer.read_to_end(&mut wire).unwrap();
        assert!(wire.is_empty(), "unexpected bytes: {wire:?}");
        lease.release(body.len() as u64);

        // When body is incomplete, 100 Continue is sent before reading remaining bytes.
        let (server, mut peer) = socket_pair();
        let sender = std::thread::spawn(move || {
            let mut reply = [0u8; 25];
            peer.read_exact(&mut reply).unwrap();
            assert_eq!(&reply, b"HTTP/1.1 100 Continue\r\n\r\n");
            peer.write_all(b"{}").unwrap();
        });
        let mut client = Client::new(server);
        let body = client
            .body(Vec::new(), &head, Instant::now(), &mut lease)
            .unwrap();
        sender.join().unwrap();
        assert_eq!(body, b"{}");
        lease.release(body.len() as u64);
    }
    #[test]
    fn connected_detects_eof_and_restores_blocking_mode() {
        let (server, mut peer) = socket_pair();
        let mut client = Client::new(server);
        assert!(client.connected());
        // After connected(), socket must remain blocking so read_bounded waits for bytes.
        let sender = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            peer.write_all(b"ok").unwrap();
            peer
        });
        let mut buf = [0u8; 2];
        let n = client
            .read_bounded(&mut buf, Instant::now(), Duration::from_secs(1))
            .unwrap();
        assert_eq!(&buf[..n], b"ok");
        let peer = sender.join().unwrap();
        drop(peer);
        // Peer closed: connected() must detect EOF.
        let mut live = true;
        for _ in 0..50 {
            live = client.connected();
            if !live {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!live);
    }
    #[test]
    fn tls_connected_detects_close_notify_and_keeps_pipelined_bytes_readable() {
        let tls = TlsMaterial::generate_self_signed().unwrap();
        let server_cfg = tls.tcp_server_config(false).unwrap();
        let client_cfg = tls.test_client_config(vec![b"http/1.1".to_vec()]);
        let (server_sock, client_sock) = socket_pair();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let peer = std::thread::spawn(move || {
            let name = rustls::pki_types::ServerName::try_from("localhost").unwrap();
            let conn = rustls::ClientConnection::new(client_cfg, name).unwrap();
            let mut stream = rustls::StreamOwned::new(conn, client_sock);
            stream.write_all(b"ping").unwrap();
            stream.flush().unwrap();
            go_rx.recv().unwrap();
            // Graceful TLS shutdown: close_notify alert followed by TCP FIN.
            stream.conn.send_close_notify();
            stream.flush().unwrap();
        });
        let conn = rustls::ServerConnection::new(server_cfg).unwrap();
        let transport = Transport::Tls(Box::new(rustls::StreamOwned::new(conn, server_sock)));
        let mut client = Client::from_transport(transport, None);
        // Reading drives the handshake; the peer stays open afterwards.
        let mut buf = [0u8; 2];
        let n = client
            .read_bounded(&mut buf, Instant::now(), Duration::from_secs(5))
            .unwrap();
        assert_eq!(&buf[..n], b"pi");
        assert!(client.connected());
        // Liveness probing must not discard plaintext that is still buffered.
        let n = client
            .read_bounded(&mut buf, Instant::now(), Duration::from_secs(5))
            .unwrap();
        assert_eq!(&buf[..n], b"ng");
        go_tx.send(()).unwrap();
        peer.join().unwrap();
        let mut live = true;
        for _ in 0..50 {
            live = client.connected();
            if !live {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!live, "close_notify must count as a peer disconnect");
    }
    #[test]
    fn alt_svc_header_and_native_sse_error_envelope() {
        let (server, mut peer) = socket_pair();
        let mut client = Client::with_alt_svc(server, Some(8443));
        client.json("200 OK", &json!({"ok": true})).unwrap();
        drop(client);
        let mut raw = String::new();
        peer.read_to_string(&mut raw).unwrap();
        assert!(raw.contains("Alt-Svc: h3=\":8443\"; ma=86400\r\n"), "{raw}");

        // Native /generate SSE mid-stream errors remain unwrapped ErrorEnvelope.
        let (server, mut peer) = socket_pair();
        let mut client = Client::with_alt_svc(server, Some(8443));
        client.api = false;
        client.begin().unwrap();
        client.fail(Failure::Internal);
        drop(client);
        let mut raw = String::new();
        peer.read_to_string(&mut raw).unwrap();
        assert!(raw.contains("Alt-Svc: h3=\":8443\"; ma=86400\r\n"), "{raw}");
        let body = raw.split_once("\r\n\r\n").unwrap().1;
        let payload = body.strip_prefix("data: ").unwrap().trim();
        let v: Value = serde_json::from_str(payload).unwrap();
        assert_eq!(v["code"], "internal");
        assert!(v.get("error").is_none());
    }
    #[test]
    fn shed_worker_coalesces_without_downgrading_critical_and_drops_cleanly() {
        let mut state = ShedState::default();
        state.enqueue(Pressure::Warning);
        assert_eq!(state.pending, Some(Pressure::Warning));
        state.enqueue(Pressure::Critical);
        assert_eq!(state.pending, Some(Pressure::Critical));
        state.enqueue(Pressure::Warning);
        assert_eq!(state.pending, Some(Pressure::Critical));

        let worker = ShedWorker::spawn(None).unwrap();
        worker.notify(Pressure::Warning);
        drop(worker);
    }
    #[test]
    fn remote_tls_listener_rejects_cleartext_http1_and_h2c() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let tls = TlsMaterial::generate_self_signed().unwrap();
            let acceptor = tokio_rustls::TlsAcceptor::from(tls.tcp_server_config(true).unwrap());
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let service = test_support::MockService::new(Some(addr.port()));

            let svc = Arc::clone(&service);
            let server_task = tokio::spawn(async move {
                for _ in 0..2 {
                    let (tcp, _) = listener.accept().await.unwrap();
                    let active = try_acquire_connection(&svc).unwrap();
                    let opts = TcpDispatchOptions {
                        enable_http2: true,
                        allow_cleartext: false,
                        tls_acceptor: Some(acceptor.clone()),
                    };
                    serve_tcp_connection(tcp, active, opts).await;
                }
            });

            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            for payload in [
                &b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"[..],
                &H2_PREFACE[..],
            ] {
                let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
                client.write_all(payload).await.unwrap();
                let mut reply = Vec::new();
                let res = client.read_to_end(&mut reply).await;
                assert!(
                    matches!(res, Ok(0) | Err(_)) && reply.is_empty(),
                    "cleartext payload must be dropped when allow_cleartext is false: {res:?} {reply:?}"
                );
            }
            server_task.await.unwrap();
            assert_eq!(service.connections.load(Ordering::Acquire), 0);
        });
    }
    #[test]
    fn classify_tcp_handles_fragmented_h2c_and_post_prefixes() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            use tokio::io::AsyncWriteExt;
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();

            // 1. Fragmented h2c preface split across two writes.
            let sender = tokio::spawn(async move {
                let mut c = tokio::net::TcpStream::connect(addr).await.unwrap();
                c.write_all(&H2_PREFACE[..4]).await.unwrap();
                tokio::time::sleep(Duration::from_millis(15)).await;
                c.write_all(&H2_PREFACE[4..]).await.unwrap();
                c
            });
            let (server, _) = listener.accept().await.unwrap();
            assert_eq!(
                classify_tcp_async(&server, false, true).await,
                Ok(TcpProtocol::H2c)
            );
            let _keep = sender.await.unwrap();

            // 2. Fragmented HTTP/1.1 POST starting with "P" (shared prefix with "PRI").
            let sender = tokio::spawn(async move {
                let mut c = tokio::net::TcpStream::connect(addr).await.unwrap();
                c.write_all(b"P").await.unwrap();
                tokio::time::sleep(Duration::from_millis(15)).await;
                c.write_all(b"OST /generate HTTP/1.1\r\n\r\n")
                    .await
                    .unwrap();
                c
            });
            let (server, _) = listener.accept().await.unwrap();
            assert_eq!(
                classify_tcp_async(&server, false, true).await,
                Ok(TcpProtocol::Http1)
            );
            let _keep = sender.await.unwrap();
        });
    }
}
