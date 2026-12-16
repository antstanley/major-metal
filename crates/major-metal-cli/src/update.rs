//! Self-update command backed by GitHub Releases with BLAKE3 and version verification.
mod fetch;
mod release;

use crate::{Result, error::CliError};
use fetch::{CurlFetcher, ReleaseFetcher};
use major_metal_core::limits::UPDATE_BINARY_BYTES_MAX;
use release::{
    ASSET_NAME, ReleaseInfo, SemVer, parse_blake3_file, parse_release_json, verify_staged_file,
    verify_staged_version,
};
use std::{
    cmp::Ordering,
    env, fs,
    io::{self, BufRead, Read, Write},
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
};

const PROMPT_ANSWER_BYTES_MAX: u64 = 4_096;
const PROMPT_ATTEMPTS_MAX: u32 = 32;
const BINARY_MODE: u32 = 0o755;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct UpdateOptions {
    check_only: bool,
    assume_yes: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UpdateOutcome {
    UpToDate,
    AheadOfLatest,
    UpdateAvailable(SemVer),
    Cancelled,
    Updated(SemVer),
}

pub fn run(check_only: bool, assume_yes: bool) -> Result<()> {
    assert!(!check_only || !assume_yes);
    ensure_supported_platform()?;
    let current = SemVer::parse_version(env!("CARGO_PKG_VERSION"))?;
    let target = if check_only {
        None
    } else {
        let exe = env::current_exe()?;
        Some(resolve_target_exe(&exe)?)
    };
    let fetcher = CurlFetcher::new(env!("CARGO_PKG_VERSION"));
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    let options = UpdateOptions {
        check_only,
        assume_yes,
    };
    let _outcome = run_with(
        current,
        options,
        target.as_deref(),
        &fetcher,
        &mut reader,
        &mut writer,
    )?;
    assert!(current.to_string() == env!("CARGO_PKG_VERSION"));
    Ok(())
}

fn ensure_supported_platform() -> Result<()> {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return Err(CliError::Update(
            "Self-update is only supported on Apple Silicon macOS.",
        ));
    }
    Ok(())
}

fn resolve_target_exe(exe: &Path) -> Result<PathBuf> {
    assert!(!exe.as_os_str().is_empty());
    // Resolve symlinks (such as mm -> major-metal) so updates replace the real binary in place.
    let resolved = fs::canonicalize(exe)?;
    let meta = fs::symlink_metadata(&resolved)?;
    if !meta.is_file() {
        return Err(CliError::Update(
            "Current executable path is not a regular file.",
        ));
    }
    let Some(parent) = resolved.parent() else {
        return Err(CliError::Update(
            "Cannot determine parent directory of executable.",
        ));
    };
    assert!(!parent.as_os_str().is_empty());
    Ok(resolved)
}

fn confirm_with_io(
    prompt: &str,
    reader: &mut impl BufRead,
    writer: &mut impl Write,
) -> Result<bool> {
    const {
        assert!(PROMPT_ATTEMPTS_MAX > 0);
    }
    assert!(!prompt.is_empty());
    assert!(prompt.is_ascii());
    for _ in 0..PROMPT_ATTEMPTS_MAX {
        write!(writer, "{prompt} [y/N] ")?;
        writer.flush()?;
        let mut answer = String::new();
        let count = reader
            .by_ref()
            .take(PROMPT_ANSWER_BYTES_MAX + 1)
            .read_line(&mut answer)?;
        if count == 0 {
            return Err(CliError::Update(
                "Update cancelled without confirmation. Pass --yes to skip the prompt.",
            ));
        }
        if u64::try_from(count)? > PROMPT_ANSWER_BYTES_MAX {
            return Err(CliError::Update(
                "Confirmation answer exceeded maximum length.",
            ));
        }
        match answer.trim().to_ascii_lowercase().as_str() {
            "y" | "yes" => return Ok(true),
            "" | "n" | "no" => return Ok(false),
            _ => writeln!(writer, "Enter y or n.")?,
        }
    }
    Err(CliError::Update("Too many invalid confirmation answers."))
}

fn run_with<F: ReleaseFetcher>(
    current: SemVer,
    options: UpdateOptions,
    target: Option<&Path>,
    fetcher: &F,
    reader: &mut impl BufRead,
    writer: &mut impl Write,
) -> Result<UpdateOutcome> {
    assert!(!options.check_only || !options.assume_yes);
    assert!(options.check_only || target.is_some());
    writeln!(writer, "Checking GitHub releases for major-metal...")?;
    writer.flush()?;
    let raw_meta = fetcher.fetch_latest_metadata()?;
    let release = parse_release_json(&raw_meta)?;
    match current.cmp(&release.version) {
        Ordering::Equal => {
            writeln!(writer, "major-metal {current} is already up to date.")?;
            return Ok(UpdateOutcome::UpToDate);
        }
        Ordering::Greater => {
            writeln!(
                writer,
                "major-metal {current} is newer than the latest release ({}).",
                release.version
            )?;
            return Ok(UpdateOutcome::AheadOfLatest);
        }
        Ordering::Less => {}
    }
    writeln!(
        writer,
        "A new release is available: {current} -> {}",
        release.version
    )?;
    writeln!(writer, "Release notes: {}", release.release_url)?;
    if options.check_only {
        writeln!(writer, "Run `major-metal update` to install it.")?;
        return Ok(UpdateOutcome::UpdateAvailable(release.version));
    }
    let Some(target) = target else {
        return Err(CliError::Update(
            "Cannot determine current executable path.",
        ));
    };
    writeln!(writer, "Binary to update: {}", target.display())?;
    if !options.assume_yes {
        let prompt = format!("Update major-metal from {current} to {}?", release.version);
        if !confirm_with_io(&prompt, reader, writer)? {
            writeln!(writer, "Update cancelled.")?;
            return Ok(UpdateOutcome::Cancelled);
        }
    }
    download_and_install(fetcher, &release, target, writer)?;
    writeln!(
        writer,
        "Updated major-metal from {current} to {}.",
        release.version
    )?;
    Ok(UpdateOutcome::Updated(release.version))
}

fn map_write_error(err: io::Error) -> CliError {
    if matches!(
        err.kind(),
        io::ErrorKind::PermissionDenied | io::ErrorKind::ReadOnlyFilesystem
    ) {
        CliError::Update(
            "Cannot write to the binary directory. \
             Check permissions or reinstall to ~/.local/bin.",
        )
    } else {
        CliError::from(err)
    }
}

fn target_binary_mode(target: &Path) -> Result<u32> {
    assert!(!target.as_os_str().is_empty());
    let meta = fs::symlink_metadata(target)?;
    if !meta.is_file() {
        return Err(CliError::Update(
            "Target executable path is no longer a regular file.",
        ));
    }
    let existing = meta.permissions().mode();
    // Preserve restrictive user permissions (e.g. 0700) while stripping setuid/setgid/sticky bits.
    let mode = if (existing & 0o100) != 0 {
        (existing & 0o777) | 0o500
    } else {
        BINARY_MODE
    };
    assert_eq!(mode & !0o777, 0);
    assert_eq!(mode & 0o500, 0o500);
    Ok(mode)
}

fn download_and_install<F: ReleaseFetcher>(
    fetcher: &F,
    release: &ReleaseInfo,
    target: &Path,
    writer: &mut impl Write,
) -> Result<()> {
    let target_dir = target.parent().ok_or(CliError::Update(
        "Cannot determine parent directory of executable.",
    ))?;
    assert!(!target_dir.as_os_str().is_empty());
    // Stage in the target directory first so permission failures abort before downloading,
    // and close the write handle via TempPath so executing --version never hits ETXTBSY.
    let stage = tempfile::NamedTempFile::new_in(target_dir)
        .map_err(map_write_error)?
        .into_temp_path();
    let raw_checksum = fetcher.fetch_checksum(&release.checksum_url)?;
    let expected_blake3 = parse_blake3_file(&raw_checksum, ASSET_NAME)?;
    writeln!(writer, "Downloading major-metal {}...", release.version)?;
    writer.flush()?;
    let max_bytes = release.binary_size.unwrap_or(UPDATE_BINARY_BYTES_MAX);
    assert!(max_bytes > 0);
    fetcher.download_binary(&release.binary_url, max_bytes, &stage)?;
    writeln!(writer, "Verifying BLAKE3 checksum...")?;
    writer.flush()?;
    install_staged_binary(
        stage,
        target,
        &expected_blake3,
        release.binary_size,
        &release.version,
    )
}

fn install_staged_binary(
    stage: tempfile::TempPath,
    target: &Path,
    expected_blake3: &str,
    expected_size: Option<u64>,
    expected_version: &SemVer,
) -> Result<()> {
    assert!(!target.as_os_str().is_empty());
    let verified_bytes = verify_staged_file(&stage, expected_blake3, expected_size)?;
    assert!(verified_bytes > 0);
    let mode = target_binary_mode(target)?;
    fs::set_permissions(&stage, fs::Permissions::from_mode(mode))?;
    {
        let file = fs::File::open(&stage)?;
        file.sync_all()?;
    }
    verify_staged_version(&stage, expected_version)?;
    stage
        .persist(target)
        .map_err(|e| map_write_error(e.error))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use release::{CHECKSUM_ASSET_NAME, RELEASE_DOWNLOAD_PREFIX, RELEASE_PAGE_PREFIX};
    use std::io::Cursor;
    use std::os::unix::fs::symlink;

    struct MockFetcher {
        metadata: Vec<u8>,
        checksum: Vec<u8>,
        binary: Vec<u8>,
    }

    impl ReleaseFetcher for MockFetcher {
        fn fetch_latest_metadata(&self) -> Result<Vec<u8>> {
            Ok(self.metadata.clone())
        }

        fn fetch_checksum(&self, _url: &str) -> Result<Vec<u8>> {
            Ok(self.checksum.clone())
        }

        fn download_binary(&self, _url: &str, _max_bytes: u64, dest: &Path) -> Result<()> {
            fs::write(dest, &self.binary)?;
            Ok(())
        }
    }

    fn blake3_hex(bytes: &[u8]) -> String {
        blake3::hash(bytes).to_hex().to_string()
    }

    fn mock_release(tag: &str, script: &[u8]) -> MockFetcher {
        let size = u64::try_from(script.len()).unwrap();
        let sum = format!("{}  {ASSET_NAME}\n", blake3_hex(script));
        let metadata = serde_json::json!({
            "tag_name": tag,
            "draft": false,
            "prerelease": false,
            "html_url": format!("{RELEASE_PAGE_PREFIX}{tag}"),
            "assets": [
                {
                    "name": ASSET_NAME,
                    "size": size,
                    "browser_download_url": format!("{RELEASE_DOWNLOAD_PREFIX}{tag}/{ASSET_NAME}")
                },
                {
                    "name": CHECKSUM_ASSET_NAME,
                    "size": sum.len(),
                    "browser_download_url": format!(
                        "{RELEASE_DOWNLOAD_PREFIX}{tag}/{CHECKSUM_ASSET_NAME}"
                    )
                }
            ]
        })
        .to_string()
        .into_bytes();
        MockFetcher {
            metadata,
            checksum: sum.into_bytes(),
            binary: script.to_vec(),
        }
    }

    #[test]
    fn confirm_handles_accept_decline_retries_eof_and_bounds() {
        let mut out = Vec::new();
        assert!(confirm_with_io("Update?", &mut Cursor::new(b"y\n"), &mut out).unwrap());
        assert!(confirm_with_io("Update?", &mut Cursor::new(b"YES\n"), &mut out).unwrap());
        assert!(!confirm_with_io("Update?", &mut Cursor::new(b"n\n"), &mut out).unwrap());
        assert!(!confirm_with_io("Update?", &mut Cursor::new(b"\n"), &mut out).unwrap());
        assert!(confirm_with_io("Update?", &mut Cursor::new(b"maybe\nyes\n"), &mut out).unwrap());
        assert!(confirm_with_io("Update?", &mut Cursor::new(b""), &mut out).is_err());

        let too_long = format!(
            "{}\n",
            "a".repeat(usize::try_from(PROMPT_ANSWER_BYTES_MAX).unwrap())
        );
        assert!(
            confirm_with_io("Update?", &mut Cursor::new(too_long.as_bytes()), &mut out).is_err()
        );

        let too_many = "maybe\n".repeat(usize::try_from(PROMPT_ATTEMPTS_MAX).unwrap());
        assert!(
            confirm_with_io("Update?", &mut Cursor::new(too_many.as_bytes()), &mut out).is_err()
        );
    }

    #[test]
    fn resolve_target_exe_follows_symlink_and_rejects_directories() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("major-metal");
        let link = dir.path().join("mm");
        fs::write(&real, b"binary").unwrap();
        symlink("major-metal", &link).unwrap();
        assert_eq!(
            resolve_target_exe(&link).unwrap(),
            fs::canonicalize(&real).unwrap()
        );
        assert!(resolve_target_exe(dir.path()).is_err());
    }

    #[test]
    fn update_workflow_check_decline_and_version_comparisons() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("major-metal");
        fs::write(&target, b"old-binary").unwrap();
        let fetcher = mock_release("v0.2.0", b"#!/bin/sh\necho 'major-metal 0.2.0'\n");
        let current = SemVer::parse_version("0.1.4").unwrap();
        let mut out = Vec::new();

        let check_opts = UpdateOptions {
            check_only: true,
            assume_yes: false,
        };
        let res = run_with(
            current,
            check_opts,
            None,
            &fetcher,
            &mut Cursor::new(b""),
            &mut out,
        )
        .unwrap();
        assert_eq!(
            res,
            UpdateOutcome::UpdateAvailable(SemVer::parse_version("0.2.0").unwrap())
        );
        assert_eq!(fs::read(&target).unwrap(), b"old-binary");

        let prompt_opts = UpdateOptions {
            check_only: false,
            assume_yes: false,
        };
        let res = run_with(
            current,
            prompt_opts,
            Some(&target),
            &fetcher,
            &mut Cursor::new(b"n\n"),
            &mut out,
        )
        .unwrap();
        assert_eq!(res, UpdateOutcome::Cancelled);
        assert_eq!(fs::read(&target).unwrap(), b"old-binary");

        let v020 = SemVer::parse_version("0.2.0").unwrap();
        assert_eq!(
            run_with(
                v020,
                prompt_opts,
                Some(&target),
                &fetcher,
                &mut Cursor::new(b""),
                &mut out
            )
            .unwrap(),
            UpdateOutcome::UpToDate
        );
        let v030 = SemVer::parse_version("0.3.0").unwrap();
        assert_eq!(
            run_with(
                v030,
                prompt_opts,
                Some(&target),
                &fetcher,
                &mut Cursor::new(b""),
                &mut out
            )
            .unwrap(),
            UpdateOutcome::AheadOfLatest
        );
    }

    #[test]
    fn update_workflow_installs_preserves_mode_and_rejects_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("major-metal");
        fs::write(&target, b"old-binary").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o700)).unwrap();

        let new_script = b"#!/bin/sh\necho 'major-metal 0.2.0'\n";
        let current = SemVer::parse_version("0.1.4").unwrap();
        let mut out = Vec::new();

        // Corrupt checksum leaves original binary untouched and removes staged file.
        let mut corrupt = mock_release("v0.2.0", new_script);
        corrupt.binary = b"#!/bin/sh\necho 'major-metal 0.2.0' # tampered\n".to_vec();
        let yes_opts = UpdateOptions {
            check_only: false,
            assume_yes: true,
        };
        let err = run_with(
            current,
            yes_opts,
            Some(&target),
            &corrupt,
            &mut Cursor::new(b""),
            &mut out,
        );
        assert!(err.is_err());
        assert_eq!(fs::read(&target).unwrap(), b"old-binary");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);

        // Confirming with 'y' verifies, preserves restrictive 0700 mode, and replaces atomically.
        let fetcher = mock_release("v0.2.0", new_script);
        let prompt_opts = UpdateOptions {
            check_only: false,
            assume_yes: false,
        };
        let res = run_with(
            current,
            prompt_opts,
            Some(&target),
            &fetcher,
            &mut Cursor::new(b"y\n"),
            &mut out,
        )
        .unwrap();
        assert_eq!(
            res,
            UpdateOutcome::Updated(SemVer::parse_version("0.2.0").unwrap())
        );
        assert_eq!(fs::read(&target).unwrap(), new_script);
        assert_eq!(
            fs::symlink_metadata(&target).unwrap().permissions().mode() & 0o777,
            0o700
        );
    }

    #[test]
    fn target_binary_mode_rejects_symlink_target() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real");
        let link = dir.path().join("link");
        fs::write(&real, b"bin").unwrap();
        symlink(&real, &link).unwrap();
        assert!(target_binary_mode(&link).is_err());
    }
}
