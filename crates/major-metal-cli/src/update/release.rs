//! GitHub Release metadata parsing, SemVer comparison, and staged binary verification.
use crate::{Result, error::CliError};
use major_metal_core::limits::{
    HTTP_JSON_DEPTH_MAX, UPDATE_ASSETS_MAX, UPDATE_BINARY_BYTES_MAX, UPDATE_CHECKSUM_BYTES_MAX,
    UPDATE_METADATA_BYTES_MAX,
};
use serde_json::Value;
use std::{
    fmt,
    fs::File,
    io::{self, BufRead, BufReader, Read},
    path::Path,
    process::{Child, Command, ExitStatus, Stdio},
    thread,
    time::{Duration, Instant},
};

pub const RELEASE_API_URL: &str =
    "https://api.github.com/repos/antstanley/major-metal/releases/latest";
pub const RELEASE_DOWNLOAD_PREFIX: &str =
    "https://github.com/antstanley/major-metal/releases/download/";
pub const RELEASE_PAGE_PREFIX: &str = "https://github.com/antstanley/major-metal/releases/tag/";
pub const ASSET_NAME: &str = "major-metal-aarch64-apple-darwin";
pub const CHECKSUM_ASSET_NAME: &str = "major-metal-aarch64-apple-darwin.blake3";

const BLAKE3_HEX_LEN: usize = 64;
const HASH_BUFFER_BYTES: usize = 256 * 1024;
const IO_INTERRUPTED_RETRIES_MAX: u32 = 16;
const VERSION_OUTPUT_BYTES_MAX: usize = 256;
const VERSION_CHECK_TIMEOUT_MS: u64 = 10_000;
const VERSION_POLL_INTERVAL_MS: u64 = 25;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

impl SemVer {
    pub fn parse_version(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(CliError::Update("Invalid version string."));
        }
        let parsed = parse_semver_core(trimmed)?;
        assert_eq!(parsed.to_string(), trimmed);
        assert!(!trimmed.starts_with('v'));
        Ok(parsed)
    }

    pub fn parse_tag(raw: &str) -> Result<Self> {
        let Some(rest) = raw.strip_prefix('v') else {
            return Err(CliError::Update(
                "Release tag must start with 'v' followed by MAJOR.MINOR.PATCH.",
            ));
        };
        let parsed = parse_semver_core(rest)?;
        assert_eq!(format!("v{parsed}"), raw);
        assert!(raw.starts_with('v'));
        Ok(parsed)
    }
}

fn parse_semver_core(raw: &str) -> Result<SemVer> {
    let mut parts = raw.split('.');
    let major = parse_component(parts.next())?;
    let minor = parse_component(parts.next())?;
    let patch = parse_component(parts.next())?;
    if parts.next().is_some() {
        return Err(CliError::Update("Version must have exactly three parts."));
    }
    let version = SemVer {
        major,
        minor,
        patch,
    };
    assert_eq!(version.to_string(), raw);
    assert!(raw.is_ascii());
    Ok(version)
}

fn parse_component(part: Option<&str>) -> Result<u64> {
    let Some(s) = part else {
        return Err(CliError::Update("Version is missing a numeric component."));
    };
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(CliError::Update("Version component must be ASCII digits."));
    }
    if s.len() > 1 && s.starts_with('0') {
        return Err(CliError::Update(
            "Version component must not have leading zeros.",
        ));
    }
    let value = s
        .parse::<u64>()
        .map_err(|_| CliError::Update("Version component overflows u64."))?;
    assert!(!s.is_empty());
    assert_eq!(value.to_string(), s);
    Ok(value)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseInfo {
    pub version: SemVer,
    pub tag: String,
    pub release_url: String,
    pub binary_url: String,
    pub checksum_url: String,
    pub binary_size: Option<u64>,
}

struct ReleaseAssets {
    binary_url: String,
    checksum_url: String,
    binary_size: Option<u64>,
}

/// Reject malformed or excessively nested JSON before passing bytes to `serde_json`.
pub fn check_json_depth(bytes: &[u8]) -> Result<()> {
    let len = u64::try_from(bytes.len())?;
    if len == 0 || len > UPDATE_METADATA_BYTES_MAX {
        return Err(CliError::Update(
            "GitHub release metadata is empty or exceeds the 1 MiB limit.",
        ));
    }
    let (mut level, mut quoted, mut escape) = (0u32, false, false);
    for &byte in bytes {
        if escape {
            escape = false;
            continue;
        }
        if byte == b'\\' && quoted {
            escape = true;
            continue;
        }
        if byte == b'"' {
            quoted = !quoted;
            continue;
        }
        if quoted {
            continue;
        }
        match byte {
            b'[' | b'{' => {
                level = level
                    .checked_add(1)
                    .ok_or(CliError::Update("Release JSON nesting overflow."))?;
                if level > HTTP_JSON_DEPTH_MAX {
                    return Err(CliError::Update(
                        "Release JSON exceeds nesting depth limit.",
                    ));
                }
            }
            b']' | b'}' => {
                level = level
                    .checked_sub(1)
                    .ok_or(CliError::Update("Malformed GitHub release JSON."))?;
            }
            _ => {}
        }
    }
    if level != 0 || quoted || escape {
        return Err(CliError::Update("Malformed GitHub release JSON."));
    }
    assert_eq!(level, 0);
    assert!(!quoted);
    Ok(())
}

pub fn parse_release_json(bytes: &[u8]) -> Result<ReleaseInfo> {
    check_json_depth(bytes)?;
    let root: Value = serde_json::from_slice(bytes)
        .map_err(|_| CliError::Update("GitHub release metadata is not valid JSON."))?;
    let obj = root.as_object().ok_or(CliError::Update(
        "GitHub release metadata must be an object.",
    ))?;
    if obj.get("draft") != Some(&Value::Bool(false)) {
        return Err(CliError::Update("Latest GitHub release is a draft."));
    }
    if obj.get("prerelease") != Some(&Value::Bool(false)) {
        return Err(CliError::Update("Latest GitHub release is a prerelease."));
    }
    let tag = obj
        .get("tag_name")
        .and_then(Value::as_str)
        .ok_or(CliError::Update("GitHub release is missing tag_name."))?;
    let version = SemVer::parse_tag(tag)?;
    let canonical_page = format!("{RELEASE_PAGE_PREFIX}{tag}");
    if let Some(html_url) = obj.get("html_url")
        && html_url.as_str() != Some(canonical_page.as_str())
    {
        return Err(CliError::Update(
            "GitHub release URL does not match the official repository.",
        ));
    }
    let assets = obj
        .get("assets")
        .and_then(Value::as_array)
        .ok_or(CliError::Update("GitHub release is missing assets."))?;
    let found = find_release_assets(tag, assets)?;
    assert_eq!(format!("v{version}"), tag);
    assert!(found.binary_url.starts_with(RELEASE_DOWNLOAD_PREFIX));
    Ok(ReleaseInfo {
        version,
        tag: tag.to_owned(),
        release_url: canonical_page,
        binary_url: found.binary_url,
        checksum_url: found.checksum_url,
        binary_size: found.binary_size,
    })
}

fn find_release_assets(tag: &str, assets: &[Value]) -> Result<ReleaseAssets> {
    if assets.len() > usize::try_from(UPDATE_ASSETS_MAX)? {
        return Err(CliError::Update(
            "GitHub release exceeds maximum supported asset count.",
        ));
    }
    let expected_bin_url = format!("{RELEASE_DOWNLOAD_PREFIX}{tag}/{ASSET_NAME}");
    let expected_sum_url = format!("{RELEASE_DOWNLOAD_PREFIX}{tag}/{CHECKSUM_ASSET_NAME}");
    let mut binary: Option<(String, Option<u64>)> = None;
    let mut checksum: Option<String> = None;
    for asset in assets {
        let Some(name) = asset.get("name").and_then(Value::as_str) else {
            continue;
        };
        if name == ASSET_NAME {
            if binary.is_some() {
                return Err(CliError::Update("Duplicate binary asset in release."));
            }
            let url = require_asset_url(asset, &expected_bin_url)?;
            let size = parse_asset_size(asset, 1, UPDATE_BINARY_BYTES_MAX)?;
            binary = Some((url, size));
        } else if name == CHECKSUM_ASSET_NAME {
            if checksum.is_some() {
                return Err(CliError::Update("Duplicate checksum asset in release."));
            }
            let url = require_asset_url(asset, &expected_sum_url)?;
            let _ = parse_asset_size(
                asset,
                u64::try_from(BLAKE3_HEX_LEN)?,
                UPDATE_CHECKSUM_BYTES_MAX,
            )?;
            checksum = Some(url);
        }
    }
    let (binary_url, binary_size) = binary.ok_or(CliError::Update(
        "Latest release does not include the Apple Silicon binary.",
    ))?;
    let checksum_url = checksum.ok_or(CliError::Update(
        "Latest release does not include the BLAKE3 checksum file.",
    ))?;
    assert_eq!(binary_url, expected_bin_url);
    assert_eq!(checksum_url, expected_sum_url);
    Ok(ReleaseAssets {
        binary_url,
        checksum_url,
        binary_size,
    })
}

fn require_asset_url(asset: &Value, expected: &str) -> Result<String> {
    let url = asset
        .get("browser_download_url")
        .and_then(Value::as_str)
        .ok_or(CliError::Update("Release asset is missing download URL."))?;
    if url != expected {
        return Err(CliError::Update(
            "Release asset URL does not match the official repository and tag.",
        ));
    }
    assert!(url.starts_with(RELEASE_DOWNLOAD_PREFIX));
    assert_eq!(url, expected);
    Ok(url.to_owned())
}

fn parse_asset_size(asset: &Value, min_bytes: u64, max_bytes: u64) -> Result<Option<u64>> {
    assert!(min_bytes <= max_bytes);
    assert!(max_bytes > 0);
    let Some(size_val) = asset.get("size") else {
        return Ok(None);
    };
    let size = size_val.as_u64().ok_or(CliError::Update(
        "Release asset size must be a whole number.",
    ))?;
    if size < min_bytes || size > max_bytes {
        return Err(CliError::Update(
            "Release asset size is outside allowed safety limits.",
        ));
    }
    Ok(Some(size))
}

/// Parse a `b3sum`-style sidecar file and return the lowercase 64-character BLAKE3 hex digest.
pub fn parse_blake3_file(bytes: &[u8], expected_asset: &str) -> Result<String> {
    assert!(!expected_asset.is_empty());
    let len = u64::try_from(bytes.len())?;
    if len == 0 || len > UPDATE_CHECKSUM_BYTES_MAX {
        return Err(CliError::Update(
            "Checksum file is empty or exceeds size limit.",
        ));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| CliError::Update("Checksum file is not valid UTF-8."))?;
    let mut lines = text.lines().filter(|line| !line.trim().is_empty());
    let line = lines
        .next()
        .ok_or(CliError::Update("Checksum file is empty."))?;
    if lines.next().is_some() {
        return Err(CliError::Update(
            "Checksum file must contain a single entry.",
        ));
    }
    let mut tokens = line.split_ascii_whitespace();
    let digest = tokens
        .next()
        .ok_or(CliError::Update("Checksum file is missing BLAKE3 digest."))?;
    if digest.len() != BLAKE3_HEX_LEN || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(CliError::Update("Invalid BLAKE3 digest in checksum file."));
    }
    if let Some(file_token) = tokens.next() {
        let without_star = file_token.strip_prefix('*').unwrap_or(file_token);
        let normalized = without_star.strip_prefix("./").unwrap_or(without_star);
        if normalized != expected_asset {
            return Err(CliError::Update(
                "Checksum file references an unexpected asset name.",
            ));
        }
    }
    if tokens.next().is_some() {
        return Err(CliError::Update(
            "Checksum file has unexpected extra fields.",
        ));
    }
    let lower = digest.to_ascii_lowercase();
    assert_eq!(lower.len(), BLAKE3_HEX_LEN);
    Ok(lower)
}

fn hash_regular_file(path: &Path) -> Result<(u64, blake3::Hash)> {
    assert!(!path.as_os_str().is_empty());
    let file = File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err(CliError::Update("Downloaded binary is not a regular file."));
    }
    let max_read = UPDATE_BINARY_BYTES_MAX
        .checked_add(1)
        .ok_or(CliError::Update("Binary size limit overflow."))?;
    let mut reader = BufReader::with_capacity(HASH_BUFFER_BYTES, file.take(max_read));
    let mut hasher = blake3::Hasher::new();
    let mut count = 0u64;
    let mut interrupted = 0u32;
    while count <= UPDATE_BINARY_BYTES_MAX {
        let bytes = match reader.fill_buf() {
            Ok(bytes) => {
                interrupted = 0;
                bytes
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                interrupted = interrupted
                    .checked_add(1)
                    .ok_or(CliError::Update("Interrupted read counter overflow."))?;
                if interrupted > IO_INTERRUPTED_RETRIES_MAX {
                    return Err(CliError::Io(io::ErrorKind::Interrupted));
                }
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        if bytes.is_empty() {
            break;
        }
        let n = bytes.len();
        hasher.update(bytes);
        reader.consume(n);
        count = count
            .checked_add(u64::try_from(n)?)
            .ok_or(CliError::Update("Binary byte counter overflow."))?;
    }
    if count == 0 || count > UPDATE_BINARY_BYTES_MAX {
        return Err(CliError::Update(
            "Downloaded binary is empty or exceeds the 128 MiB limit.",
        ));
    }
    assert!(count > 0);
    assert!(count <= UPDATE_BINARY_BYTES_MAX);
    Ok((count, hasher.finalize()))
}

/// Stream-hash the staged binary and verify both its size and BLAKE3 digest.
pub fn verify_staged_file(
    path: &Path,
    expected_blake3: &str,
    expected_size: Option<u64>,
) -> Result<u64> {
    assert_eq!(expected_blake3.len(), BLAKE3_HEX_LEN);
    assert!(
        expected_blake3
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    );
    let (count, hash) = hash_regular_file(path)?;
    if let Some(size) = expected_size
        && count != size
    {
        return Err(CliError::Update(
            "Downloaded binary size does not match release metadata.",
        ));
    }
    let digest = hash.to_hex();
    if digest.as_str() != expected_blake3 {
        return Err(CliError::Update(
            "BLAKE3 mismatch for downloaded binary. Existing installation was not modified.",
        ));
    }
    assert!(count > 0);
    assert!(count <= UPDATE_BINARY_BYTES_MAX);
    Ok(count)
}

/// Execute the staged binary with `--version` and confirm it reports the expected release version.
pub fn verify_staged_version(path: &Path, expected: &SemVer) -> Result<()> {
    verify_staged_version_with_timeout(path, expected, VERSION_CHECK_TIMEOUT_MS)
}

fn verify_staged_version_with_timeout(
    path: &Path,
    expected: &SemVer,
    timeout_ms: u64,
) -> Result<()> {
    assert!(!path.as_os_str().is_empty());
    assert!(timeout_ms > 0);
    let mut child = Command::new(path)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| {
            CliError::Update(
                "Downloaded binary failed to run. Existing installation was not modified.",
            )
        })?;
    let stdout_pipe = child
        .stdout
        .take()
        .ok_or(CliError::Update("Failed to capture --version output."))?;
    let cap = u64::try_from(VERSION_OUTPUT_BYTES_MAX)?
        .checked_add(1)
        .ok_or(CliError::Update("Version output limit overflow."))?;
    let reader = thread::spawn(move || {
        let mut buf = Vec::new();
        stdout_pipe.take(cap).read_to_end(&mut buf)?;
        Ok::<Vec<u8>, io::Error>(buf)
    });
    let status = wait_child_bounded(&mut child, timeout_ms)?;
    if !status.success() {
        return Err(CliError::Update(
            "Downloaded binary exited with an error during --version check.",
        ));
    }
    let raw_stdout = reader
        .join()
        .map_err(|_| CliError::Update("Failed reading --version output."))??;
    if raw_stdout.len() > VERSION_OUTPUT_BYTES_MAX {
        return Err(CliError::Update(
            "Downloaded binary produced unexpected --version output.",
        ));
    }
    let stdout = std::str::from_utf8(&raw_stdout)
        .map_err(|_| CliError::Update("Downloaded binary produced non-UTF-8 --version output."))?;
    let expected_line = format!("major-metal {expected}");
    if stdout.trim() != expected_line {
        return Err(CliError::Update(
            "Downloaded binary version does not match the requested release.",
        ));
    }
    assert_eq!(stdout.trim(), expected_line);
    Ok(())
}

fn wait_child_bounded(child: &mut Child, timeout_ms: u64) -> Result<ExitStatus> {
    assert!(timeout_ms > 0);
    const {
        assert!(VERSION_POLL_INTERVAL_MS > 0);
    }
    let polls_max = timeout_ms
        .div_ceil(VERSION_POLL_INTERVAL_MS)
        .checked_add(1)
        .ok_or(CliError::Update("Version check poll bound overflow."))?;
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let interval = Duration::from_millis(VERSION_POLL_INTERVAL_MS);
    for _ in 0..polls_max {
        if let Some(status) = child.try_wait()? {
            return Ok(status);
        }
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        thread::sleep(interval.min(deadline.saturating_duration_since(now)));
    }
    // Child may have exited between the last try_wait and kill; ignore kill error and always reap.
    let _ = child.kill();
    let _ = child.wait();
    Err(CliError::Update(
        "Downloaded binary timed out during --version check.",
    ))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    fn sample_release_json(tag: &str, binary_size: u64) -> Vec<u8> {
        serde_json::json!({
            "tag_name": tag,
            "draft": false,
            "prerelease": false,
            "html_url": format!("{RELEASE_PAGE_PREFIX}{tag}"),
            "assets": [
                {
                    "name": ASSET_NAME,
                    "size": binary_size,
                    "browser_download_url": format!("{RELEASE_DOWNLOAD_PREFIX}{tag}/{ASSET_NAME}")
                },
                {
                    "name": CHECKSUM_ASSET_NAME,
                    "size": 100,
                    "browser_download_url": format!(
                        "{RELEASE_DOWNLOAD_PREFIX}{tag}/{CHECKSUM_ASSET_NAME}"
                    )
                },
                {
                    "name": "install.sh",
                    "size": 4096,
                    "browser_download_url": format!("{RELEASE_DOWNLOAD_PREFIX}{tag}/install.sh")
                }
            ]
        })
        .to_string()
        .into_bytes()
    }

    #[test]
    fn semver_parsing_positive_and_negative_space() {
        let v014 = SemVer::parse_version("0.1.4").unwrap();
        let v0110 = SemVer::parse_tag("v0.1.10").unwrap();
        let v020 = SemVer::parse_tag("v0.2.0").unwrap();
        let v100 = SemVer::parse_tag("v1.0.0").unwrap();
        assert!(v014 < v0110);
        assert!(v0110 < v020);
        assert!(v020 < v100);
        assert_eq!(SemVer::parse_version("0.0.0").unwrap().to_string(), "0.0.0");

        for bad_version in [
            "",
            "v0.1.4",
            "0.1",
            "0.1.4.5",
            "01.2.3",
            "0.01.3",
            "0.1.04",
            "0.1.4-rc.1",
            "0.1.-4",
            "0.1.+4",
            "9999999999999999999999999.0.0",
        ] {
            assert!(
                SemVer::parse_version(bad_version).is_err(),
                "expected reject for {bad_version:?}"
            );
        }

        for bad_tag in [
            "",
            "0.1.4",
            "v",
            "v0.1",
            "vv0.1.4",
            "v01.0.0",
            "v1.0.0-beta",
        ] {
            assert!(
                SemVer::parse_tag(bad_tag).is_err(),
                "expected reject for {bad_tag:?}"
            );
        }
    }

    #[test]
    fn release_json_accepts_valid_and_checks_depth_and_flags() {
        let valid = sample_release_json("v0.2.0", 1_000_000);
        let parsed = parse_release_json(&valid).unwrap();
        assert_eq!(parsed.version, SemVer::parse_version("0.2.0").unwrap());
        assert_eq!(parsed.tag, "v0.2.0");
        assert_eq!(parsed.binary_size, Some(1_000_000));

        assert!(parse_release_json(b"").is_err());
        let oversized = vec![b' '; usize::try_from(UPDATE_METADATA_BYTES_MAX + 1).unwrap()];
        assert!(parse_release_json(&oversized).is_err());

        let mut at_limit = "[".repeat(usize::try_from(HTTP_JSON_DEPTH_MAX).unwrap());
        at_limit.push_str(&"]".repeat(usize::try_from(HTTP_JSON_DEPTH_MAX).unwrap()));
        assert!(check_json_depth(at_limit.as_bytes()).is_ok());
        let mut over_limit = "[".repeat(usize::try_from(HTTP_JSON_DEPTH_MAX + 1).unwrap());
        over_limit.push_str(&"]".repeat(usize::try_from(HTTP_JSON_DEPTH_MAX + 1).unwrap()));
        assert!(check_json_depth(over_limit.as_bytes()).is_err());

        for bad in [
            serde_json::json!({
                "tag_name": "v0.2.0", "draft": true, "prerelease": false, "assets": []
            }),
            serde_json::json!({
                "tag_name": "v0.2.0", "draft": "false", "prerelease": false, "assets": []
            }),
            serde_json::json!({
                "tag_name": "v0.2.0", "draft": false, "prerelease": true, "assets": []
            }),
            serde_json::json!({
                "tag_name": "v0.2.0", "prerelease": false, "assets": []
            }),
            serde_json::json!({
                "tag_name": "v0.2.0", "draft": false, "prerelease": false,
                "html_url": 42, "assets": []
            }),
        ] {
            assert!(parse_release_json(bad.to_string().as_bytes()).is_err());
        }
    }

    #[test]
    fn release_json_rejects_untrusted_urls_bad_sizes_and_asset_limits() {
        let spoofed = serde_json::json!({
            "tag_name": "v0.2.0",
            "draft": false,
            "prerelease": false,
            "assets": [
                {
                    "name": ASSET_NAME,
                    "size": 1000,
                    "browser_download_url": "https://evil.example/major-metal-aarch64-apple-darwin"
                },
                {
                    "name": CHECKSUM_ASSET_NAME,
                    "size": 100,
                    "browser_download_url": format!(
                        "{RELEASE_DOWNLOAD_PREFIX}v0.2.0/{CHECKSUM_ASSET_NAME}"
                    )
                }
            ]
        });
        assert!(parse_release_json(spoofed.to_string().as_bytes()).is_err());

        assert!(parse_release_json(&sample_release_json("v0.2.0", 0)).is_err());
        assert!(
            parse_release_json(&sample_release_json("v0.2.0", UPDATE_BINARY_BYTES_MAX)).is_ok()
        );
        assert!(
            parse_release_json(&sample_release_json("v0.2.0", UPDATE_BINARY_BYTES_MAX + 1))
                .is_err()
        );

        let missing_sum = serde_json::json!({
            "tag_name": "v0.2.0",
            "draft": false,
            "prerelease": false,
            "assets": [{
                "name": ASSET_NAME,
                "size": 1000,
                "browser_download_url": format!("{RELEASE_DOWNLOAD_PREFIX}v0.2.0/{ASSET_NAME}")
            }]
        });
        assert!(parse_release_json(missing_sum.to_string().as_bytes()).is_err());

        let too_many: Vec<Value> = (0..=UPDATE_ASSETS_MAX)
            .map(|i| serde_json::json!({"name": format!("f{i}")}))
            .collect();
        let many_json = serde_json::json!({
            "tag_name": "v0.2.0",
            "draft": false,
            "prerelease": false,
            "assets": too_many
        });
        assert!(parse_release_json(many_json.to_string().as_bytes()).is_err());
    }

    #[test]
    fn blake3_sidecar_parsing_accepts_standard_formats_and_rejects_bad_ones() {
        let hex = "6437B3AC38465133FFB63B75273A8DB548C558465D79DB03FD359C6CD5BD9D85";
        let lower = hex.to_ascii_lowercase();
        assert_eq!(
            parse_blake3_file(format!("{hex}  {ASSET_NAME}\n").as_bytes(), ASSET_NAME).unwrap(),
            lower
        );
        assert_eq!(
            parse_blake3_file(format!("{lower} *{ASSET_NAME}\r\n").as_bytes(), ASSET_NAME).unwrap(),
            lower
        );
        assert_eq!(
            parse_blake3_file(format!("{lower}  ./{ASSET_NAME}\n").as_bytes(), ASSET_NAME).unwrap(),
            lower
        );
        assert_eq!(
            parse_blake3_file(lower.as_bytes(), ASSET_NAME).unwrap(),
            lower
        );

        let bad_cases = [
            String::new(),
            "   \n".to_owned(),
            "not-a-hash".to_owned(),
            format!("{lower}  other-file\n"),
            format!("{lower}  {ASSET_NAME}\n{lower}  {ASSET_NAME}\n"),
            format!("{lower}  {ASSET_NAME} extra\n"),
        ];
        for bad in &bad_cases {
            assert!(parse_blake3_file(bad.as_bytes(), ASSET_NAME).is_err());
        }
    }

    #[test]
    fn verify_staged_file_and_version_enforce_digest_size_output_and_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("bin");
        fs::write(&file, b"abc").unwrap();
        let abc_b3 = "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85";
        assert_eq!(verify_staged_file(&file, abc_b3, Some(3)).unwrap(), 3);
        assert!(verify_staged_file(&file, abc_b3, Some(4)).is_err());
        assert!(verify_staged_file(&file, &"0".repeat(64), Some(3)).is_err());
        fs::write(&file, b"").unwrap();
        assert!(verify_staged_file(&file, abc_b3, None).is_err());

        let v020 = SemVer::parse_version("0.2.0").unwrap();
        let script = dir.path().join("fake-major-metal");
        fs::write(&script, "#!/bin/sh\necho 'major-metal 0.2.0'\n").unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(verify_staged_version(&script, &v020).is_ok());
        assert!(verify_staged_version(&script, &SemVer::parse_version("0.2.1").unwrap()).is_err());

        // Oversized stdout, non-zero exit, and hanging binaries must all fail cleanly.
        let flood = dir.path().join("flood");
        fs::write(&flood, "#!/bin/sh\nprintf '%512s' ''\n").unwrap();
        fs::set_permissions(&flood, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(verify_staged_version(&flood, &v020).is_err());

        let failing = dir.path().join("failing");
        fs::write(&failing, "#!/bin/sh\nexit 1\n").unwrap();
        fs::set_permissions(&failing, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(verify_staged_version(&failing, &v020).is_err());

        let hanging = dir.path().join("hanging");
        fs::write(&hanging, "#!/bin/sh\nsleep 30\n").unwrap();
        fs::set_permissions(&hanging, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(verify_staged_version_with_timeout(&hanging, &v020, 150).is_err());
    }
}
