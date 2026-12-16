//! HTTPS-only GitHub Releases transport backed by macOS `curl`.
use super::release::{RELEASE_API_URL, RELEASE_DOWNLOAD_PREFIX};
use crate::{Result, error::CliError};
use major_metal_core::limits::{
    UPDATE_BINARY_BYTES_MAX, UPDATE_CHECKSUM_BYTES_MAX, UPDATE_METADATA_BYTES_MAX,
};
use std::{
    fs::File,
    io::Read,
    path::Path,
    process::{Command, Stdio},
};

const CONNECT_TIMEOUT_SECS: u64 = 20;
const METADATA_TIMEOUT_SECS: u64 = 30;
const DOWNLOAD_TIMEOUT_SECS: u64 = 300;
const RETRIES_MAX: u32 = 3;
const REDIRECTS_MAX: u32 = 5;

pub trait ReleaseFetcher {
    fn fetch_latest_metadata(&self) -> Result<Vec<u8>>;
    fn fetch_checksum(&self, url: &str) -> Result<Vec<u8>>;
    fn download_binary(&self, url: &str, max_bytes: u64, dest: &Path) -> Result<()>;
}

pub struct CurlFetcher {
    user_agent: String,
}

impl CurlFetcher {
    pub fn new(current_version: &str) -> Self {
        assert!(!current_version.is_empty());
        assert!(current_version.is_ascii());
        Self {
            user_agent: format!("major-metal/{current_version}"),
        }
    }

    fn base_command(&self, timeout_secs: u64, max_bytes: u64) -> Command {
        assert!(timeout_secs > 0);
        assert!(max_bytes > 0);
        let mut cmd = Command::new("curl");
        cmd.args([
            "-q",
            "-fL",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--tlsv1.2",
        ])
        .args(["--max-redirs", &REDIRECTS_MAX.to_string()])
        .args(["--retry", &RETRIES_MAX.to_string()])
        .args(["--connect-timeout", &CONNECT_TIMEOUT_SECS.to_string()])
        .args(["--max-time", &timeout_secs.to_string()])
        .args(["--max-filesize", &max_bytes.to_string()])
        .args(["-H", &format!("User-Agent: {}", self.user_agent)])
        .stdin(Stdio::null())
        .stdout(Stdio::null());
        cmd
    }

    fn fetch_to_vec(
        &self,
        url: &str,
        max_bytes: u64,
        extra_headers: &[&str],
        error_msg: &'static str,
    ) -> Result<Vec<u8>> {
        assert!(url.starts_with("https://"));
        assert!(max_bytes > 0);
        // Close the write handle via TempPath before curl writes, and keep readback bounded.
        let temp_path = tempfile::NamedTempFile::new()?.into_temp_path();
        let mut cmd = self.base_command(METADATA_TIMEOUT_SECS, max_bytes);
        cmd.arg("-sS");
        for header in extra_headers {
            cmd.args(["-H", header]);
        }
        let status = cmd
            .arg("-o")
            .arg(&temp_path)
            .arg("--")
            .arg(url)
            .status()
            .map_err(|_| {
                CliError::Update("Failed to run curl. Ensure curl is installed and on PATH.")
            })?;
        if !status.success() {
            return Err(CliError::Update(error_msg));
        }
        let limit = max_bytes
            .checked_add(1)
            .ok_or(CliError::Update("Fetch byte limit overflow."))?;
        let mut buf = Vec::new();
        File::open(&temp_path)?.take(limit).read_to_end(&mut buf)?;
        if u64::try_from(buf.len())? > max_bytes {
            return Err(CliError::Update(
                "Response from GitHub exceeded maximum allowed size.",
            ));
        }
        Ok(buf)
    }
}

impl ReleaseFetcher for CurlFetcher {
    fn fetch_latest_metadata(&self) -> Result<Vec<u8>> {
        self.fetch_to_vec(
            RELEASE_API_URL,
            UPDATE_METADATA_BYTES_MAX,
            &[
                "Accept: application/vnd.github+json",
                "X-GitHub-Api-Version: 2022-11-28",
            ],
            "Failed to check GitHub Releases. Check your network connection and retry.",
        )
    }

    fn fetch_checksum(&self, url: &str) -> Result<Vec<u8>> {
        assert!(url.starts_with(RELEASE_DOWNLOAD_PREFIX));
        assert!(url.ends_with(".blake3"));
        self.fetch_to_vec(
            url,
            UPDATE_CHECKSUM_BYTES_MAX,
            &[],
            "Failed to download the release BLAKE3 checksum.",
        )
    }

    fn download_binary(&self, url: &str, max_bytes: u64, dest: &Path) -> Result<()> {
        assert!(url.starts_with(RELEASE_DOWNLOAD_PREFIX));
        assert!(max_bytes > 0);
        assert!(max_bytes <= UPDATE_BINARY_BYTES_MAX);
        // Floor curl's limit at 4 KiB so small 302 redirect bodies never trip --max-filesize.
        const {
            assert!(UPDATE_CHECKSUM_BYTES_MAX <= UPDATE_BINARY_BYTES_MAX);
        }
        let curl_cap = max_bytes.clamp(UPDATE_CHECKSUM_BYTES_MAX, UPDATE_BINARY_BYTES_MAX);
        let status = self
            .base_command(DOWNLOAD_TIMEOUT_SECS, curl_cap)
            .arg("--progress-bar")
            .arg("-o")
            .arg(dest)
            .arg("--")
            .arg(url)
            .status()
            .map_err(|_| {
                CliError::Update("Failed to run curl. Ensure curl is installed and on PATH.")
            })?;
        if !status.success() {
            return Err(CliError::Update(
                "Failed to download the release binary. Check your network connection and retry.",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curl_base_command_enforces_https_tls_and_bounds() {
        let fetcher = CurlFetcher::new("0.1.4");
        let cmd = fetcher.base_command(30, 4096);
        let args: Vec<&str> = cmd
            .get_args()
            .map(|a| a.to_str().unwrap_or_default())
            .collect();
        assert!(args.contains(&"-q"));
        assert!(args.contains(&"-fL"));
        assert!(args.contains(&"--tlsv1.2"));
        assert!(args.windows(2).any(|w| w == ["--proto", "=https"]));
        assert!(args.windows(2).any(|w| w == ["--proto-redir", "=https"]));
        assert!(args.windows(2).any(|w| w == ["--max-redirs", "5"]));
        assert!(args.windows(2).any(|w| w == ["--max-time", "30"]));
        assert!(args.windows(2).any(|w| w == ["--max-filesize", "4096"]));
        assert!(
            args.windows(2)
                .any(|w| w == ["-H", "User-Agent: major-metal/0.1.4"])
        );
    }
}
