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
    io::{ErrorKind, Read, Write},
    net::{TcpListener, TcpStream},
    sync::{
        Arc,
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
pub struct Server {
    pub app: App,
    pub pool: Option<Arc<CartridgePool>>,
    pub model: String,
    pub created: u64,
    gate: Gate,
    connections: AtomicU32,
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
            let bytes = self.pool.as_ref().map(|p| p.shed()).transpose();
            eprintln!(
                "{}",
                json!({"event":"memory_pressure","level":format!("{p:?}"),
         "shed_bytes":bytes.as_ref().ok().and_then(|v|v.map(|b|b.0)),
         "eviction_failed":bytes.is_err()})
            );
        }
    }
    fn connection(&self, socket: TcpStream) {
        let mut client = Client {
            socket,
            api: false,
            started: false,
        };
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
    let s = Arc::new(Server {
        model: app.weights.manifest.id.to_string(),
        app,
        pool,
        created: SystemIds.unix_ms() / 1000,
        gate: Gate::new(net.lanes),
        connections: AtomicU32::new(0),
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
        let socket = result?;
        if s.connections
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < HTTP_CONNS_MAX).then_some(n + 1)
            })
            .is_err()
        {
            Client {
                socket,
                api: false,
                started: false,
            }
            .fail(Failure::Capacity);
            continue;
        }
        let active = Connection(s.clone());
        std::thread::Builder::new()
            .name("http".into())
            .spawn(move || active.serve(socket))?;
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
const HEADER_COUNT: usize = 16384;
const IO_BYTES: usize = 8192;
pub struct Client {
    socket: TcpStream,
    api: bool,
    started: bool,
}
struct Head {
    method: String,
    path: String,
    size: usize,
    expect: bool,
}
fn parse_header(bytes: &[u8]) -> Http<Head> {
    let mut headers = vec![httparse::EMPTY_HEADER; HEADER_COUNT];
    let mut r = httparse::Request::new(&mut headers);
    if r.parse(bytes).map_err(|_| Failure::Bad)?.is_partial() || r.version != Some(1) {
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
    pub fn connected(&self) -> bool {
        if self
            .socket
            .set_read_timeout(Some(Duration::from_millis(1)))
            .is_err()
        {
            return false;
        }
        match self.socket.peek(&mut [0]) {
            Ok(n) => n > 0,
            Err(e) => matches!(
                e.kind(),
                ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
            ),
        }
    }
    pub fn write(&mut self, mut bytes: &[u8]) -> Http<()> {
        let now = Instant::now();
        let timeout = Duration::from_millis(HTTP_WRITE_TIMEOUT_MS);
        for _ in 0..bytes.len() {
            if bytes.is_empty() {
                break;
            }
            let left = timeout
                .checked_sub(now.elapsed())
                .ok_or(Failure::Disconnected)?;
            io(self.socket.set_write_timeout(Some(left)))?;
            let n = io(self.socket.write(bytes))?;
            if n == 0 {
                return Err(Failure::Disconnected);
            }
            bytes = &bytes[n..]
        }
        Ok(())
    }
    pub fn json(&mut self, status: &str, v: &Value) -> Http<()> {
        let body = v.to_string();
        if body.len() as u64 > HTTP_OUTPUT_BYTES_MAX {
            return Err(Failure::Internal);
        }
        let h = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
      Connection: close\r\n\r\n",
            body.len()
        );
        self.write(h.as_bytes())?;
        self.write(body.as_bytes())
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
            eprintln!("client disconnected while writing error response")
        }
    }
    pub fn begin(&mut self) -> Http<()> {
        self.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n\
     Cache-Control: no-cache\r\nConnection: close\r\n\r\n",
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
    fn read(&mut self, buf: &mut [u8], start: Instant) -> Http<usize> {
        let timeout = Duration::from_millis(HTTP_READ_TIMEOUT_MS);
        let left = timeout.checked_sub(start.elapsed()).ok_or(Failure::Bad)?;
        io(self.socket.set_read_timeout(Some(left)))?;
        let n = self.socket.read(buf).map_err(|_| Failure::Bad)?;
        if n == 0 {
            return Err(Failure::Disconnected);
        }
        Ok(n)
    }
    fn head(&mut self, start: Instant) -> Http<(Head, Vec<u8>)> {
        let cap = usize::try_from(HTTP_HEADER_BYTES_MAX).map_err(|_| Failure::Internal)?;
        let mut bytes = Vec::with_capacity(cap);
        let mut buf = [0; IO_BYTES];
        for _ in 0..cap {
            let offset = bytes.len().saturating_sub(3);
            let n = self.read(&mut buf[..IO_BYTES.min(cap - bytes.len())], start)?;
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
        lease.charge(h.size as u64)?;
        if h.expect {
            self.write(b"HTTP/1.1 100 Continue\r\n\r\n")?
        }
        let mut pos = buf.len();
        buf.reserve_exact(h.size - pos);
        buf.resize(h.size, 0);
        for _ in 0..h.size {
            if pos == h.size {
                break;
            }
            pos += self.read(&mut buf[pos..], start)?;
        }
        assert_eq!(pos, h.size);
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
        let mut lease = s.gate.lease();
        let bytes = self.body(rest, &head, start, &mut lease)?;
        let job = handlers::prepare(s, kind, &bytes, &mut lease)?;
        lease.admit(|| self.connected())?;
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
}
