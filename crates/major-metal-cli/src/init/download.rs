use super::{catalog::Model, regular_file};
use crate::Result;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

fn verify(path: &Path, model: &Model) -> Result<()> {
    let file = File::open(path)?;
    let expected = model.size.0;
    let mut reader = BufReader::with_capacity(256 * 1024, file.take(expected + 1));
    let mut hash = Sha256::new();
    let mut count = 0u64;
    while count <= expected {
        let bytes = reader.fill_buf()?;
        if bytes.is_empty() {
            break;
        }
        let n = bytes.len();
        hash.update(bytes);
        reader.consume(n);
        count += n as u64;
    }
    let digest: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if count != expected || digest != model.sha256 {
        return Err("Model size or SHA-256 mismatch. Check the GGUF before retrying.".into());
    }
    assert_eq!(count, expected);
    Ok(())
}

pub(super) fn install(dir: &Path, model: &Model) -> Result<PathBuf> {
    let path = dir.join(model.file);
    if regular_file(&path)? {
        println!("Checking existing model at {}", path.display());
        verify(&path, model)?;
        return Ok(path);
    }
    fs::create_dir_all(dir)?;
    let stage = tempfile::NamedTempFile::new_in(dir)?;
    let url = format!("https://huggingface.co/{}/{}", model.source, model.file);
    println!("Downloading {} from Hugging Face", model.file);
    let status = Command::new("curl")
        .args(["-q", "-fL", "--proto", "=https", "--proto-redir", "=https"])
        .args(["--retry", "3", "--connect-timeout", "20", "--progress-bar"])
        .arg("--max-filesize")
        .arg(model.size.0.to_string())
        .arg("-o")
        .arg(stage.path())
        .arg(url)
        .stdin(Stdio::null())
        .status()?;
    if !status.success() {
        return Err("Model download failed. Run mm init to retry.".into());
    }
    println!("Verifying model size and SHA-256");
    verify(stage.path(), model)?;
    stage.persist_noclobber(&path)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use crate::init::catalog::MODELS;

    #[test]
    fn only_verified_existing_files_are_reused() {
        let dir = tempfile::tempdir().unwrap();
        let mut model = MODELS.into_iter().next().unwrap();
        model.size = major_metal_core::Bytes(3);
        model.sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let path = dir.path().join(model.file);
        fs::write(&path, b"abc").unwrap();
        assert_eq!(install(dir.path(), &model).unwrap(), path);
        for bad in [b"abd".as_slice(), b"ab", b"abcd"] {
            fs::write(&path, bad).unwrap();
            assert!(install(dir.path(), &model).is_err());
            assert_eq!(fs::read(&path).unwrap(), bad);
        }
    }
}
