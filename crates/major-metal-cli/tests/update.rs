#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used)]

use std::{
    fs,
    io::Write,
    os::unix::fs::{PermissionsExt, symlink},
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
};

const ASSET_NAME: &str = "major-metal-aarch64-apple-darwin";
const CHECKSUM_NAME: &str = "major-metal-aarch64-apple-darwin.blake3";
const DOWNLOAD_PREFIX: &str = "https://github.com/antstanley/major-metal/releases/download";
const TAG_PREFIX: &str = "https://github.com/antstanley/major-metal/releases/tag";

const FAKE_CURL: &str = r#"#!/bin/sh
set -eu
out=""
while [ "$#" -gt 1 ]; do
    if [ "$1" = "-o" ]; then
        out="$2"
        shift 2
        continue
    fi
    shift
done
url="$1"
dl="https://github.com/antstanley/major-metal/releases/download"
case "$url" in
    https://api.github.com/repos/antstanley/major-metal/releases/latest)
        cp "$MOCK_DIR/release.json" "$out" ;;
    "$dl"/*/major-metal-aarch64-apple-darwin.blake3)
        cp "$MOCK_DIR/asset.blake3" "$out" ;;
    "$dl"/*/major-metal-aarch64-apple-darwin)
        cp "$MOCK_DIR/asset.bin" "$out" ;;
    *)
        echo "unexpected url: $url" >&2
        exit 22 ;;
esac
"#;

struct Harness {
    _dir: tempfile::TempDir,
    bin_dir: PathBuf,
    mock_dir: PathBuf,
    real_bin: PathBuf,
    mm_link: PathBuf,
}

impl Harness {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let bin_dir = dir.path().join("bin");
        let mock_dir = dir.path().join("mock");
        let tool_dir = dir.path().join("tools");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&mock_dir).unwrap();
        fs::create_dir_all(&tool_dir).unwrap();

        let real_bin = bin_dir.join("major-metal");
        fs::copy(env!("CARGO_BIN_EXE_major-metal"), &real_bin).unwrap();
        fs::set_permissions(&real_bin, fs::Permissions::from_mode(0o755)).unwrap();

        let mm_link = bin_dir.join("mm");
        symlink("major-metal", &mm_link).unwrap();

        let curl = tool_dir.join("curl");
        fs::write(&curl, FAKE_CURL).unwrap();
        fs::set_permissions(&curl, fs::Permissions::from_mode(0o755)).unwrap();

        Self {
            _dir: dir,
            bin_dir,
            mock_dir,
            real_bin,
            mm_link,
        }
    }

    fn set_release(&self, tag: &str, binary_bytes: &[u8], checksum_override: Option<&str>) {
        let digest = checksum_override.map_or_else(
            || blake3::hash(binary_bytes).to_hex().to_string(),
            String::from,
        );
        let checksum_text = format!("{digest}  {ASSET_NAME}\n");
        let release_json = serde_json::json!({
            "tag_name": tag,
            "draft": false,
            "prerelease": false,
            "html_url": format!("{TAG_PREFIX}/{tag}"),
            "assets": [
                {
                    "name": ASSET_NAME,
                    "size": binary_bytes.len(),
                    "browser_download_url": format!("{DOWNLOAD_PREFIX}/{tag}/{ASSET_NAME}")
                },
                {
                    "name": CHECKSUM_NAME,
                    "size": checksum_text.len(),
                    "browser_download_url": format!("{DOWNLOAD_PREFIX}/{tag}/{CHECKSUM_NAME}")
                }
            ]
        });
        fs::write(self.mock_dir.join("release.json"), release_json.to_string()).unwrap();
        fs::write(self.mock_dir.join("asset.blake3"), checksum_text).unwrap();
        fs::write(self.mock_dir.join("asset.bin"), binary_bytes).unwrap();
    }

    fn run_mm(&self, args: &[&str], stdin_bytes: &[u8]) -> Output {
        let tool_dir = self._dir.path().join("tools");
        let path_env = format!("{}:/usr/bin:/bin", tool_dir.display());
        let mut child = Command::new(&self.mm_link)
            .args(args)
            .env("PATH", path_env)
            .env("MOCK_DIR", &self.mock_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(stdin_bytes)
            .unwrap();
        child.wait_with_output().unwrap()
    }

    fn entry_count(&self, dir: &Path) -> usize {
        fs::read_dir(dir).unwrap().count()
    }
}

#[test]
fn update_check_up_to_date_decline_and_eof() {
    let h = Harness::new();
    let original_bytes = fs::read(&h.real_bin).unwrap();
    let current_tag = format!("v{}", env!("CARGO_PKG_VERSION"));

    // 1. Up-to-date check exits cleanly without touching the binary.
    h.set_release(&current_tag, b"unused", None);
    let out = h.run_mm(&["update"], b"");
    assert!(out.status.success(), "{out:?}");
    assert!(
        String::from_utf8(out.stdout)
            .unwrap()
            .contains("already up to date")
    );

    // 2. --check reports newer release and leaves binary untouched.
    let v99_script = b"#!/bin/sh\necho 'major-metal 99.0.0'\n";
    h.set_release("v99.0.0", v99_script, None);
    let out = h.run_mm(&["update", "--check"], b"");
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("99.0.0"), "{stdout}");
    assert_eq!(fs::read(&h.real_bin).unwrap(), original_bytes);

    // 3. Declining confirmation on `upgrade` alias cancels cleanly.
    let out = h.run_mm(&["upgrade"], b"n\n");
    assert!(out.status.success(), "{out:?}");
    assert!(
        String::from_utf8(out.stdout)
            .unwrap()
            .contains("Update cancelled.")
    );
    assert_eq!(fs::read(&h.real_bin).unwrap(), original_bytes);

    // 4. EOF without --yes fails with update_failed.
    let out = h.run_mm(&["update"], b"");
    assert!(!out.status.success());
    assert!(
        String::from_utf8(out.stderr)
            .unwrap()
            .contains("update_failed")
    );
    assert_eq!(fs::read(&h.real_bin).unwrap(), original_bytes);
}

#[test]
fn update_and_upgrade_verify_and_replace_via_symlink() {
    let h = Harness::new();
    let original_bytes = fs::read(&h.real_bin).unwrap();
    let v99_script = b"#!/bin/sh\necho 'major-metal 99.0.0'\n";

    // 1. Corrupt BLAKE3 fails and cleans up staged file without altering binary.
    h.set_release("v99.0.0", v99_script, Some(&"0".repeat(64)));
    let out = h.run_mm(&["upgrade", "--yes"], b"");
    assert!(!out.status.success());
    assert!(
        String::from_utf8(out.stderr)
            .unwrap()
            .contains("BLAKE3 mismatch")
    );
    assert_eq!(fs::read(&h.real_bin).unwrap(), original_bytes);
    assert_eq!(h.entry_count(&h.bin_dir), 2);

    // 2. Wrong --version output fails and cleans up staged file.
    let wrong_ver = b"#!/bin/sh\necho 'major-metal 1.2.3'\n";
    h.set_release("v99.0.0", wrong_ver, None);
    let out = h.run_mm(&["update", "-y"], b"");
    assert!(!out.status.success());
    assert!(
        String::from_utf8(out.stderr)
            .unwrap()
            .contains("version does not match")
    );
    assert_eq!(fs::read(&h.real_bin).unwrap(), original_bytes);
    assert_eq!(h.entry_count(&h.bin_dir), 2);

    // 3. Interactive confirmation replaces real binary and preserves mm symlink.
    h.set_release("v99.0.0", v99_script, None);
    let out = h.run_mm(&["upgrade"], b"y\n");
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("Updated major-metal"), "{stdout}");
    assert_eq!(
        fs::read_link(&h.mm_link).unwrap(),
        PathBuf::from("major-metal")
    );
    assert_eq!(h.entry_count(&h.bin_dir), 2);

    let ver = Command::new(&h.mm_link).arg("--version").output().unwrap();
    assert!(ver.status.success());
    assert_eq!(
        String::from_utf8(ver.stdout).unwrap().trim(),
        "major-metal 99.0.0"
    );
}
