use crate::{
    App, Result,
    admission::{Gate, Lease},
    cli::{Model, Network, Pool},
    handlers::{self, Kind},
    pool::Setup,
    sse,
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
    net::{TcpListener, TcpStream},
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
    fn body(self, api: bool) -> Value {
        let (_, e) = self.status();
        let value = json!({"code":e.code,"message":e.message});
        if api { json!({"error":value}) } else { value }
    }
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
            let _ = handle.join();
        }
    }
}

pub struct Server {
    pub app: App,
    pub pool: Option<Arc<CartridgePool>>,
    pub model: String,
    pub created: u64,
    pub(crate) gate: Gate,
    connections: AtomicU32,
    shed: ShedWorker,
}
fn family(app: &App) -> &'static str {
    match app.weights.manifest.weight_family {
        WeightFamily::Trellis => "trellis",
        WeightFamily::BlockQuant => "block_quant",
    }
}
impl Server {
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
    fn pressure(&self, p: Pressure) {
        self.gate
            .update(p, p != Pressure::Critical && self.app.recheck());
        if p != Pressure::Normal {
            // Signal the dedicated shed worker so the serial GCD queue never blocks on pool.shed().
            self.shed.notify(p);
        }
    }
    fn connection(&self, socket: TcpStream) {
        let mut client = Client::new(socket);
        if let Err(e) = client.route(self) {
            client.fail(e)
        }
    }
}
pub fn serve(mut model: Model, net: Network, pool: Option<Pool>) -> Result<()> {
    if !net.bind.ip().is_loopback() {
        if !net.allow_remote {
            return Err("non-loopback bind requires --allow-remote".into());
        }
        eprintln!("Security warning. This unauthenticated HTTP listener is reachable remotely.");
    }
    if pool.is_some() {
        model.sparse.sparse = true
    }
    let mut setup = pool.map(|p| Setup::new(p, &model)).transpose()?;
    let app = App::open(&model, net.lanes, setup.as_mut(), true)?;
    let pool = setup.map(|p| p.open(&app)).transpose()?;
    let shed = ShedWorker::spawn(pool.clone())?;
    let s = Arc::new(Server {
        model: app.weights.manifest.id.to_string(),
        app,
        pool,
        created: SystemIds.unix_ms() / 1000,
        gate: Gate::new(net.lanes),
        connections: AtomicU32::new(0),
        shed,
    });
    let observer = Observer::default();
    let weak = Arc::downgrade(&s);
    observer.subscribe(Box::new(move |p| {
        if let Some(s) = weak.upgrade() {
            s.pressure(p)
        }
    }))?;
    let listener = TcpListener::bind(net.bind)?;
    eprintln!("Listening on {} for {}", listener.local_addr()?, s.model);
    for result in listener.incoming() {
        let socket = match result {
            Ok(socket) => socket,
            Err(e) => {
                let _ = writeln!(std::io::stderr(), "accept failed: {e}");
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
        };
        // Disable Nagle's algorithm to avoid Delayed-ACK stalls on small SSE frames.
        let _ = socket.set_nodelay(true);
        if s.connections
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < HTTP_CONNS_MAX).then_some(n + 1)
            })
            .is_err()
        {
            Client::new(socket).fail_fast(Failure::Capacity);
            continue;
        }
        let active = Connection(s.clone());
        if let Err(e) = std::thread::Builder::new()
            .name("http".into())
            .spawn(move || active.serve(socket))
        {
            let _ = writeln!(std::io::stderr(), "http worker spawn failed: {e}");
            std::thread::sleep(Duration::from_millis(50));
            continue;
        }
    }
    Ok(())
}
struct Connection(Arc<Server>);
impl Connection {
    fn serve(self, socket: TcpStream) {
        self.0.connection(socket)
    }
}
impl Drop for Connection {
    fn drop(&mut self) {
        let old = self.0.connections.fetch_sub(1, Ordering::AcqRel);
        assert!(old > 0);
        assert!(old <= HTTP_CONNS_MAX);
    }
}
const HEADER_COUNT: usize = 128;
const HEAD_INITIAL_CAP: usize = 4096;
const IO_BYTES: usize = 8192;
const HTTP_BODY_IDLE_TIMEOUT_MS: u64 = 5_000;
const FAST_REJECT_TIMEOUT_MS: u64 = 50;
const MAX_EINTR_RETRIES: usize = 64;
pub struct Client {
    socket: TcpStream,
    api: bool,
    started: bool,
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
    pub(crate) fn new(socket: TcpStream) -> Self {
        Self {
            socket,
            api: false,
            started: false,
            write_timeout: None,
        }
    }
    pub fn connected(&self) -> bool {
        if self.socket.set_nonblocking(true).is_err() {
            return false;
        }
        let live = match self.socket.peek(&mut [0]) {
            Ok(n) => n > 0,
            Err(e) => matches!(
                e.kind(),
                ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
            ),
        };
        if self.socket.set_nonblocking(false).is_err() {
            return false;
        }
        live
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
                    io(self.socket.set_write_timeout(Some(left)))?;
                    self.write_timeout = Some(left);
                }
                first = false;
                match self.socket.write(bytes) {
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
        Ok(())
    }
    pub fn json(&mut self, status: &str, v: &Value) -> Http<()> {
        self.json_with_timeout(status, v, Duration::from_millis(HTTP_WRITE_TIMEOUT_MS))
    }
    fn json_with_timeout(&mut self, status: &str, v: &Value, timeout: Duration) -> Http<()> {
        let body = v.to_string();
        if body.len() as u64 > HTTP_OUTPUT_BYTES_MAX {
            return Err(Failure::Internal);
        }
        let mut wire = String::with_capacity(128 + body.len());
        let _ = write!(
            wire,
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        self.write_with_timeout(wire.as_bytes(), timeout)
    }
    fn fail(&mut self, e: Failure) {
        if e == Failure::Disconnected {
            return;
        }
        let v = e.body(self.api || self.started);
        let result = if self.started {
            self.event(&v)
        } else {
            self.json(e.status().0, &v)
        };
        if result.is_err() {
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
        let v = e.body(self.api || self.started);
        let _ = self.json_with_timeout(
            e.status().0,
            &v,
            Duration::from_millis(FAST_REJECT_TIMEOUT_MS),
        );
    }
    pub fn begin(&mut self) -> Http<()> {
        self.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
        )?;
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
            io(self.socket.set_read_timeout(Some(timeout)))?;
            match self.socket.read(buf) {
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
        lease: &mut Lease<'_>,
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
    fn route(&mut self, s: &Server) -> Http<()> {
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
        s.gate.check_ready()?;
        let mut lease = s.gate.lease();
        let bytes = self.body(rest, &head, start, &mut lease)?;
        let body_bytes = bytes.len() as u64;
        let prepared = handlers::prepare(s, kind, &bytes, &mut lease)?;
        drop(bytes);
        lease.release(body_bytes);
        lease.admit(|| self.connected())?;
        let job = handlers::finalize(s, prepared, &mut lease)?;
        sse::respond(self, s, job, &mut lease)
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
    fn socket_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        (server, client)
    }
    #[test]
    fn incremental_body_reads_chunks_and_rejects_premature_eof_without_upfront_charge() {
        let gate = Gate::new(1);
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
        let gate = Gate::new(1);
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
        worker.notify(Pressure::Critical);
        drop(worker);
    }
}
