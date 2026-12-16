//! TLS 1.3 certificate loading, loopback self-signed generation, and rustls/QUIC config builders.
use crate::{Result, cli::Network};
use major_metal_core::limits::{
    HTTP3_IDLE_TIMEOUT_MS, HTTP3_MAX_CONCURRENT_STREAMS, TLS_PEM_BYTES_MAX,
};
use rustls::{
    ServerConfig,
    crypto::ring,
    pki_types::{CertificateDer, PrivateKeyDer},
    version::TLS13,
};
use sha2::{Digest, Sha256};
use std::{
    fmt::Write as _,
    fs::File,
    io::{Cursor, Read},
    path::Path,
    sync::Arc,
    time::Duration,
};

const TLS_CERT_CHAIN_MAX: usize = 16;
const HTTP3_MAX_UNI_STREAMS: u32 = 4;
/// Send a QUIC keep-alive ping after one third of the idle timeout without traffic.
const HTTP3_KEEP_ALIVE_DIVISOR: u32 = 3;

pub struct TlsMaterial {
    certs: Vec<CertificateDer<'static>>,
    key: PrivateKeyDer<'static>,
    pub self_signed: bool,
    pub fingerprint_sha256: String,
}

impl TlsMaterial {
    /// Validate TLS/protocol flags and load PEM files or generate an ephemeral loopback certificate.
    pub fn from_network(net: &Network) -> Result<Option<Self>> {
        if net.tls_self_signed && !net.bind.ip().is_loopback() {
            return Err("--tls-self-signed is only allowed on loopback bind addresses".into());
        }
        let has_files = net.tls_cert.is_some() || net.tls_key.is_some();
        if net.http3 && !has_files && !net.tls_self_signed {
            return Err(
                "--http3 requires --tls-cert and --tls-key, or --tls-self-signed on loopback"
                    .into(),
            );
        }
        if net.tls_self_signed {
            return Self::generate_self_signed().map(Some);
        }
        match (&net.tls_cert, &net.tls_key) {
            (Some(cert), Some(key)) => Self::load_pem(cert, key).map(Some),
            (None, None) => Ok(None),
            _ => Err("--tls-cert and --tls-key must both be provided".into()),
        }
    }

    pub fn load_pem(cert_path: &Path, key_path: &Path) -> Result<Self> {
        let cert_bytes = read_bounded(cert_path)?;
        let key_bytes = read_bounded(key_path)?;
        let mut certs = Vec::new();
        let mut cursor = Cursor::new(&cert_bytes);
        for item in rustls_pemfile::certs(&mut cursor) {
            if certs.len() >= TLS_CERT_CHAIN_MAX {
                return Err("TLS certificate chain exceeds maximum depth of 16".into());
            }
            let cert = item.map_err(|_| "invalid TLS certificate PEM")?;
            certs.push(cert);
        }
        if certs.is_empty() {
            return Err("TLS certificate file contains no certificates".into());
        }
        let mut key_cursor = Cursor::new(&key_bytes);
        let key = rustls_pemfile::private_key(&mut key_cursor)
            .map_err(|_| "invalid TLS private key PEM")?
            .ok_or("TLS private key file contains no private key")?;
        let fingerprint_sha256 = sha256_hex(certs[0].as_ref());
        assert!(!certs.is_empty());
        assert!(certs.len() <= TLS_CERT_CHAIN_MAX);
        let material = Self {
            certs,
            key,
            self_signed: false,
            fingerprint_sha256,
        };
        // Verify certificate and private key match eagerly before loading GPU model weights.
        let _ = material.base_tls13_config()?;
        Ok(material)
    }

    pub fn generate_self_signed() -> Result<Self> {
        let subjects = vec![
            String::from("localhost"),
            String::from("127.0.0.1"),
            String::from("::1"),
        ];
        let generated = rcgen::generate_simple_self_signed(subjects)
            .map_err(|_| "failed to generate self-signed TLS certificate")?;
        let cert_der: CertificateDer<'static> = generated.cert.der().clone();
        let key_der = PrivateKeyDer::try_from(generated.key_pair.serialize_der())
            .map_err(|_| "failed to serialize self-signed private key")?;
        let fingerprint_sha256 = sha256_hex(cert_der.as_ref());
        assert!(!cert_der.is_empty());
        assert_eq!(fingerprint_sha256.len(), 64);
        Ok(Self {
            certs: vec![cert_der],
            key: key_der,
            self_signed: true,
            fingerprint_sha256,
        })
    }

    /// Build a TLS 1.3 `rustls::ServerConfig` for TCP HTTPS (ALPN `h2` + `http/1.1` or `http/1.1`).
    pub fn tcp_server_config(&self, enable_http2: bool) -> Result<Arc<ServerConfig>> {
        let mut cfg = self.base_tls13_config()?;
        cfg.alpn_protocols = if enable_http2 {
            vec![b"h2".to_vec(), b"http/1.1".to_vec()]
        } else {
            vec![b"http/1.1".to_vec()]
        };
        assert!(!cfg.alpn_protocols.is_empty());
        assert_eq!(cfg.max_early_data_size, 0);
        Ok(Arc::new(cfg))
    }

    /// Build a QUIC `quinn::ServerConfig` for HTTP/3 (TLS 1.3, ALPN `h3`, bounded streams and idle timeout).
    pub fn quic_server_config(&self) -> Result<quinn::ServerConfig> {
        self.quic_server_config_with_idle(Duration::from_millis(HTTP3_IDLE_TIMEOUT_MS))
    }

    pub(crate) fn quic_server_config_with_idle(
        &self,
        idle: Duration,
    ) -> Result<quinn::ServerConfig> {
        let mut tls_cfg = self.base_tls13_config()?;
        tls_cfg.alpn_protocols = vec![b"h3".to_vec()];
        // Disable 0-RTT early data so non-idempotent POST inference requests cannot be replayed.
        tls_cfg.max_early_data_size = 0;
        let quic_crypto = quinn::crypto::rustls::QuicServerConfig::try_from(tls_cfg)
            .map_err(|_| "failed to build QUIC TLS config")?;
        let mut server_cfg = quinn::ServerConfig::with_crypto(Arc::new(quic_crypto));
        let mut transport = quinn::TransportConfig::default();
        transport.max_concurrent_bidi_streams(HTTP3_MAX_CONCURRENT_STREAMS.into());
        transport.max_concurrent_uni_streams(HTTP3_MAX_UNI_STREAMS.into());
        // Keep-alive pings stop QUIC from timing out a connection whose request is still
        // generating without sending bytes (queued work or a non-streaming response).
        // `http3` closes connections that have no active request, so idle peers still leave.
        let keep_alive = idle / HTTP3_KEEP_ALIVE_DIVISOR;
        if keep_alive.is_zero() {
            return Err("invalid QUIC idle timeout".into());
        }
        let idle = quinn::IdleTimeout::try_from(idle).map_err(|_| "invalid QUIC idle timeout")?;
        transport.max_idle_timeout(Some(idle));
        transport.keep_alive_interval(Some(keep_alive));
        server_cfg.transport_config(Arc::new(transport));
        const {
            assert!(HTTP3_MAX_CONCURRENT_STREAMS > 0);
            assert!(HTTP3_IDLE_TIMEOUT_MS > 0);
        }
        assert!(!self.certs.is_empty());
        assert_eq!(self.fingerprint_sha256.len(), 64);
        Ok(server_cfg)
    }

    fn base_tls13_config(&self) -> Result<ServerConfig> {
        // Use ring consistently with quinn (rustls-ring) and rcgen (ring) to avoid aws-lc CMake builds.
        #[allow(deprecated)]
        let provider = Arc::new(ring::default_provider());
        let mut cfg = ServerConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&TLS13])
            .map_err(|_| "failed to configure TLS 1.3")?
            .with_no_client_auth()
            .with_single_cert(self.certs.clone(), self.key.clone_key())
            .map_err(|_| "invalid TLS certificate and key pair")?;
        cfg.max_early_data_size = 0;
        assert!(!self.certs.is_empty());
        assert_eq!(cfg.max_early_data_size, 0);
        Ok(cfg)
    }

    #[cfg(test)]
    pub(crate) fn test_client_config(&self, alpn: Vec<Vec<u8>>) -> Arc<rustls::ClientConfig> {
        let mut roots = rustls::RootCertStore::empty();
        for cert in &self.certs {
            roots.add(cert.clone()).unwrap();
        }
        #[allow(deprecated)]
        let provider = Arc::new(ring::default_provider());
        let mut cfg = rustls::ClientConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&TLS13])
            .unwrap()
            .with_root_certificates(roots)
            .with_no_client_auth();
        cfg.alpn_protocols = alpn;
        Arc::new(cfg)
    }
}

fn read_bounded(path: &Path) -> Result<Vec<u8>> {
    let file = File::open(path)?;
    let mut bytes = Vec::new();
    file.take(TLS_PEM_BYTES_MAX + 1).read_to_end(&mut bytes)?;
    if bytes.is_empty() {
        return Err("TLS PEM file is empty".into());
    }
    if bytes.len() as u64 > TLS_PEM_BYTES_MAX {
        return Err("TLS PEM file exceeds 1 MiB limit".into());
    }
    assert!(!bytes.is_empty());
    assert!(bytes.len() as u64 <= TLS_PEM_BYTES_MAX);
    Ok(bytes)
}

fn sha256_hex(der: &[u8]) -> String {
    let digest = Sha256::digest(der);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        // Writing into an in-memory String is infallible.
        let _ = write!(hex, "{byte:02x}");
    }
    assert_eq!(hex.len(), 64);
    assert!(!der.is_empty());
    hex
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_network(bind: &str) -> Network {
        Network {
            config: None,
            bind: bind.parse().unwrap(),
            allow_remote: false,
            lanes: 1,
            http2: false,
            http3: false,
            tls_cert: None,
            tls_key: None,
            tls_self_signed: false,
        }
    }

    #[test]
    fn self_signed_generates_valid_tcp_and_quic_configs() {
        let mut net = test_network("127.0.0.1:0");
        net.tls_self_signed = true;
        net.http2 = true;
        net.http3 = true;
        let tls = TlsMaterial::from_network(&net).unwrap().unwrap();
        assert!(tls.self_signed);
        assert_eq!(tls.fingerprint_sha256.len(), 64);
        assert!(
            tls.fingerprint_sha256
                .chars()
                .all(|c| c.is_ascii_hexdigit())
        );
        let tcp_h2 = tls.tcp_server_config(true).unwrap();
        assert_eq!(
            tcp_h2.alpn_protocols,
            vec![b"h2".to_vec(), b"http/1.1".to_vec()]
        );
        let tcp_h1 = tls.tcp_server_config(false).unwrap();
        assert_eq!(tcp_h1.alpn_protocols, vec![b"http/1.1".to_vec()]);
        assert!(tls.quic_server_config().is_ok());
    }

    #[test]
    fn rejects_self_signed_on_non_loopback_and_http3_without_tls() {
        let mut remote = test_network("0.0.0.0:8080");
        remote.allow_remote = true;
        remote.tls_self_signed = true;
        assert!(TlsMaterial::from_network(&remote).is_err());

        let mut h3_no_tls = test_network("127.0.0.1:8080");
        h3_no_tls.http3 = true;
        assert!(TlsMaterial::from_network(&h3_no_tls).is_err());

        let plain = test_network("127.0.0.1:8080");
        assert!(TlsMaterial::from_network(&plain).unwrap().is_none());
    }

    #[test]
    fn pem_loading_validates_files_and_enforces_size_cap() {
        let dir = tempfile::tempdir().unwrap();
        let generated = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
        let cert_path = dir.path().join("cert.pem");
        let key_path = dir.path().join("key.pem");
        std::fs::write(&cert_path, generated.cert.pem()).unwrap();
        std::fs::write(&key_path, generated.key_pair.serialize_pem()).unwrap();

        let loaded = TlsMaterial::load_pem(&cert_path, &key_path).unwrap();
        assert!(!loaded.self_signed);
        assert_eq!(loaded.fingerprint_sha256.len(), 64);
        assert!(loaded.tcp_server_config(true).is_ok());
        assert!(loaded.quic_server_config().is_ok());

        // Oversized PEM file must be rejected.
        let huge = dir.path().join("huge.pem");
        std::fs::write(
            &huge,
            vec![b'a'; usize::try_from(TLS_PEM_BYTES_MAX + 1).unwrap()],
        )
        .unwrap();
        assert!(TlsMaterial::load_pem(&huge, &key_path).is_err());

        // Invalid PEM content must be rejected.
        let bad = dir.path().join("bad.pem");
        std::fs::write(&bad, b"not a pem").unwrap();
        assert!(TlsMaterial::load_pem(&bad, &key_path).is_err());
        assert!(TlsMaterial::load_pem(&cert_path, &bad).is_err());

        // Mismatched certificate and private key must fail eagerly in load_pem.
        let other = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
        let other_key = dir.path().join("other.key");
        std::fs::write(&other_key, other.key_pair.serialize_pem()).unwrap();
        assert!(TlsMaterial::load_pem(&cert_path, &other_key).is_err());
    }
}
