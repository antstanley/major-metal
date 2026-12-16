//! Packaging helper that prints or verifies a `b3sum`-compatible BLAKE3 sidecar.
#![forbid(unsafe_code)]

use major_metal_core::limits::{UPDATE_BINARY_BYTES_MAX, UPDATE_CHECKSUM_BYTES_MAX};
use std::{
    env,
    fs::File,
    io::{self, BufRead, BufReader, Read},
    path::{Component, Path},
    process::ExitCode,
};

const BUFFER_BYTES: usize = 256 * 1024;
const DIGEST_HEX_LEN: usize = 64;
const IO_INTERRUPTED_RETRIES_MAX: u32 = 16;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("blake3sum: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), &'static str> {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.as_slice() {
        [path] if !path.is_empty() => {
            let file_path = Path::new(path);
            let name = file_path
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or("input path must have a valid UTF-8 filename")?;
            validate_single_filename(name)?;
            let hex = hash_file(file_path)?;
            println!("{hex}  {name}");
            Ok(())
        }
        [flag, sum_path] if flag == "--check" && !sum_path.is_empty() => {
            verify_sidecar(Path::new(sum_path))
        }
        _ => Err("usage: blake3sum <FILE> | blake3sum --check <FILE.blake3>"),
    }
}

fn validate_single_filename(name: &str) -> Result<(), &'static str> {
    if name.is_empty()
        || name
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
    {
        return Err("filename must not be empty or contain whitespace or control characters");
    }
    let mut comps = Path::new(name).components();
    let is_single_normal = matches!(comps.next(), Some(Component::Normal(_)))
        && comps.next().is_none()
        && !name.contains('/')
        && !name.contains('\\');
    if !is_single_normal {
        return Err("checksum filename must be a plain basename without directory components");
    }
    assert!(!name.is_empty());
    assert!(!name.contains('/'));
    Ok(())
}

fn hash_file(path: &Path) -> Result<String, &'static str> {
    assert!(!path.as_os_str().is_empty());
    let file = File::open(path).map_err(|_| "cannot open input file")?;
    let meta = file.metadata().map_err(|_| "cannot stat input file")?;
    if !meta.is_file() {
        return Err("input path is not a regular file");
    }
    let max_read = UPDATE_BINARY_BYTES_MAX
        .checked_add(1)
        .ok_or("size limit overflow")?;
    let mut reader = BufReader::with_capacity(BUFFER_BYTES, file.take(max_read));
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
                interrupted = interrupted.checked_add(1).ok_or("retry counter overflow")?;
                if interrupted > IO_INTERRUPTED_RETRIES_MAX {
                    return Err("repeatedly interrupted reading input file");
                }
                continue;
            }
            Err(_) => return Err("failed reading input file"),
        };
        if bytes.is_empty() {
            break;
        }
        let n = bytes.len();
        hasher.update(bytes);
        reader.consume(n);
        let added = u64::try_from(n).map_err(|_| "length conversion overflow")?;
        count = count.checked_add(added).ok_or("byte counter overflow")?;
    }
    if count == 0 || count > UPDATE_BINARY_BYTES_MAX {
        return Err("input file is empty or exceeds the 128 MiB limit");
    }
    let hex = hasher.finalize().to_hex().to_string();
    assert_eq!(hex.len(), DIGEST_HEX_LEN);
    Ok(hex)
}

fn verify_sidecar(sum_path: &Path) -> Result<(), &'static str> {
    assert!(!sum_path.as_os_str().is_empty());
    let file = File::open(sum_path).map_err(|_| "cannot open checksum file")?;
    let max_read = UPDATE_CHECKSUM_BYTES_MAX
        .checked_add(1)
        .ok_or("checksum limit overflow")?;
    let mut content = String::new();
    file.take(max_read)
        .read_to_string(&mut content)
        .map_err(|_| "cannot read checksum file")?;
    if u64::try_from(content.len()).map_err(|_| "length overflow")? > UPDATE_CHECKSUM_BYTES_MAX {
        return Err("checksum file exceeds size limit");
    }
    let mut lines = content.lines().filter(|line| !line.trim().is_empty());
    let line = lines.next().ok_or("checksum file is empty")?;
    if lines.next().is_some() {
        return Err("checksum file must contain a single line");
    }
    let mut parts = line.split_ascii_whitespace();
    let expected = parts.next().ok_or("missing digest")?;
    let filename = parts.next().ok_or("missing filename")?;
    if parts.next().is_some()
        || expected.len() != DIGEST_HEX_LEN
        || !expected
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err("invalid checksum format");
    }
    validate_single_filename(filename)?;
    let dir = sum_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let actual = hash_file(&dir.join(filename))?;
    if actual != expected {
        return Err("BLAKE3 checksum mismatch");
    }
    assert_eq!(actual, expected);
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use std::fs;

    #[test]
    fn blake3sum_round_trip_and_negative_space() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("artifact.bin");
        fs::write(&file, b"abc").unwrap();
        let hex = hash_file(&file).unwrap();
        assert_eq!(
            hex,
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );

        let sidecar = dir.path().join("artifact.bin.blake3");
        fs::write(&sidecar, format!("{hex}  artifact.bin\n")).unwrap();
        assert!(verify_sidecar(&sidecar).is_ok());

        // Reject mismatch, multi-line smuggling, uppercase/bad hex, and path traversal.
        for bad in [
            format!("{}  artifact.bin\n", "0".repeat(64)),
            format!("{hex}\nartifact.bin\n"),
            format!("{}  artifact.bin\n", hex.to_ascii_uppercase()),
            format!("{hex}  ../artifact.bin\n"),
            format!("{hex}  /etc/passwd\n"),
            format!("{hex}  sub/artifact.bin\n"),
            format!("{hex}  artifact.bin extra\n"),
        ] {
            fs::write(&sidecar, bad).unwrap();
            assert!(verify_sidecar(&sidecar).is_err());
        }

        // Reject empty file and directories.
        let empty = dir.path().join("empty");
        fs::write(&empty, b"").unwrap();
        assert!(hash_file(&empty).is_err());
        assert!(hash_file(dir.path()).is_err());
    }
}
