#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used)]
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    process::{Child, Command, Stdio},
    time::Duration,
};
struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Err(e) = self.0.kill() {
            eprintln!("test server already exited {e}")
        }
        self.0.wait().unwrap();
    }
}
fn request(addr: &str, path: &str, body: Option<Value>) -> String {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(150)))
        .unwrap();
    let method = if body.is_some() { "POST" } else { "GET" };
    let payload = body.map_or_else(String::new, |v| v.to_string());
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    )
    .unwrap();
    let mut out = String::new();
    stream.read_to_string(&mut out).unwrap();
    out
}
fn json_body(s: &str) -> Value {
    assert!(s.starts_with("HTTP/1.1 200"), "{s}");
    serde_json::from_str(s.split_once("\r\n\r\n").unwrap().1).unwrap()
}
#[test]
fn automatic_config_is_local_to_serve_and_cannot_enable_remote_access() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("server.toml");
    let failure = |args: &[&str]| {
        let result = Command::new(env!("CARGO_BIN_EXE_major-metal"))
            .current_dir(dir.path())
            .env("HOME", dir.path())
            .arg("serve")
            .args(args)
            .output()
            .unwrap();
        assert!(!result.status.success());
        String::from_utf8(result.stderr).unwrap()
    };
    assert!(failure(&[]).contains("cannot read server config"));
    let user = dir.path().join(".config/major-metal");
    std::fs::create_dir_all(&user).unwrap();
    std::fs::write(
        user.join("config.toml"),
        "model='x.gguf'\nbind='0.0.0.0:8080'",
    )
    .unwrap();
    assert!(failure(&[]).contains("requires --allow-remote"));
    std::fs::write(&file, "typo=true").unwrap();
    assert!(failure(&[]).contains("unknown server setting"));
    assert!(failure(&["-m", "x", "--bind", "0.0.0.0:8080"]).contains("requires --allow-remote"));
}
#[test]
#[ignore = "requires local GGUF, loopback sockets and Metal"]
fn live_http() {
    let mut p = Command::new(env!("CARGO_BIN_EXE_major-metal"))
        .args(["serve", "--kv4", "-c", "64", "--bind", "127.0.0.1:0", "-m"])
        .arg(std::env::var_os("MAJOR_METAL_MODEL").unwrap())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(p.stderr.take().unwrap()).lines();
    let _child = ChildGuard(p);
    let banner = lines
        .by_ref()
        .take(20)
        .map(|s| s.unwrap())
        .inspect(|s| eprintln!("{s}"))
        .find(|s| s.starts_with("Listening"))
        .unwrap();
    let addr = banner.split_whitespace().nth(2).unwrap();
    let model = json_body(&request(addr, "/v1/models", None))["data"][0]["id"].clone();
    assert_eq!(json_body(&request(addr, "/info", None))["model_id"], model);
    let health = json_body(&request(addr, "/health", None));
    assert_eq!(health["active_lanes"], 0);
    assert_ne!(health["status"], "overloaded", "{health}");
    let bad = request(
        addr,
        "/v1/completions",
        Some(json!({"model":"bad","prompt":"hello"})),
    );
    assert!(bad.contains("unknown_model"), "{bad}");
    let body = json!({"model":model,"prompt":"Hello","temperature":0,"max_tokens":2,"stream":true});
    let stream = request(addr, "/v1/completions", Some(body));
    assert!(stream.ends_with("data: [DONE]\n\n"), "{stream}");
    let events: Vec<Value> = stream
        .lines()
        .filter_map(|l| l.strip_prefix("data: {"))
        .map(|v| serde_json::from_str(&format!("{{{v}")).unwrap())
        .collect();
    assert_eq!(events.len(), 3);
    assert_eq!(events[0]["choices"][0]["text"], ",");
    assert_eq!(events[2]["choices"][0]["finish_reason"], "length");
    assert!(
        events
            .iter()
            .all(|v| v["id"] == events[0]["id"] && v["model"] == model)
    );
    let body = json!({"messages":[{"role":"user","content":"Hi"}],"model":model,
    "temperature":0,"max_tokens":3});
    let chat = json_body(&request(addr, "/v1/chat/completions", Some(body)));
    assert_eq!(chat["choices"][0]["message"]["role"], "assistant");
    let input = json!({"prompt":"Hi","temperature":0,"max_tokens":3,"effort":"none"});
    let native = json_body(&request(addr, "/generate", Some(input)));
    assert_eq!(native["completion_tokens"], 3);
    assert!(native["prompt_tokens"].as_u64().unwrap() > 0);
}
