use super::{
    catalog::{Asset, Model},
    regular_file,
};
use crate::Result;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

fn verify(path: &Path, asset: &Asset) -> Result<()> {
    let file = File::open(path)?;
    let expected = asset.size.0;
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
    if count != expected || digest != asset.sha256 {
        return Err("Model size or SHA-256 mismatch. Check the file before retrying.".into());
    }
    assert_eq!(count, expected);
    Ok(())
}

fn fetch(dir: &Path, source: &str, asset: &Asset) -> Result<()> {
    let stage = tempfile::NamedTempFile::new_in(dir)?;
    let url = format!("https://huggingface.co/{source}/{}", asset.name);
    println!("Downloading {} from Hugging Face", asset.name);
    let status = Command::new("curl")
        .args(["-q", "-fL", "--proto", "=https", "--proto-redir", "=https"])
        .args(["--retry", "3", "--connect-timeout", "20", "--progress-bar"])
        .arg("--max-filesize")
        .arg(asset.size.0.to_string())
        .arg("-o")
        .arg(stage.path())
        .arg(url)
        .stdin(Stdio::null())
        .status()?;
    if !status.success() {
        return Err("Model download failed. Run mm init to retry.".into());
    }
    println!("Verifying the size and SHA-256 of {}", asset.name);
    verify(stage.path(), asset)?;
    stage.persist_noclobber(dir.join(asset.name))?;
    Ok(())
}

/// Reuse verified files and fetch the others. `accept` runs only before a download, so a
/// complete model needs no answer. `None` means that the user declined.
pub(super) fn install(
    models: &Path,
    model: &Model,
    accept: impl FnOnce() -> Result<bool>,
) -> Result<Option<PathBuf>> {
    install_with(models, model, accept, fetch)
}

fn install_with(
    models: &Path,
    model: &Model,
    accept: impl FnOnce() -> Result<bool>,
    fetch: impl Fn(&Path, &str, &Asset) -> Result<()>,
) -> Result<Option<PathBuf>> {
    let dir = models.join(model.directory);
    let mut missing = Vec::new();
    for asset in model.files {
        let path = dir.join(asset.name);
        if regular_file(&path)? {
            println!("Checking existing file at {}", path.display());
            verify(&path, asset)?;
        } else {
            missing.push(asset);
        }
    }
    if !missing.is_empty() && !accept()? {
        return Ok(None);
    }
    fs::create_dir_all(&dir)?;
    for asset in missing {
        if let Err(e) = fetch(&dir, model.source, asset) {
            if !model.directory.is_empty() {
                // Removal fails when the directory holds a verified file, which must stay.
                let _ = fs::remove_dir(&dir);
            }
            return Err(e);
        }
    }
    let path = dir.join(model.weights().name);
    assert!(path.starts_with(models));
    assert!(!model.files.is_empty());
    Ok(Some(path))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use crate::init::catalog::MODELS;
    use major_metal_core::Bytes;

    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    const PAIR: [Asset; 2] = [
        Asset {
            name: "tokenizer.json",
            sha256: ABC,
            size: Bytes(3),
        },
        Asset {
            name: "weights",
            sha256: ABC,
            size: Bytes(3),
        },
    ];
    fn pair() -> Model {
        let mut model = MODELS.into_iter().next_back().unwrap();
        model.files = &PAIR;
        model
    }

    #[test]
    fn only_verified_existing_files_are_reused() {
        let dir = tempfile::tempdir().unwrap();
        let model = pair();
        let home = dir.path().join(model.directory);
        fs::create_dir_all(&home).unwrap();
        for asset in &PAIR {
            fs::write(home.join(asset.name), b"abc").unwrap();
        }
        // A complete model needs no license answer.
        let ask = || panic!("unexpected question");
        let path = install(dir.path(), &model, ask).unwrap();
        assert_eq!(path, Some(home.join("weights")));
        for asset in &PAIR {
            let path = home.join(asset.name);
            for bad in [b"abd".as_slice(), b"ab", b"abcd"] {
                fs::write(&path, bad).unwrap();
                assert!(install(dir.path(), &model, ask).is_err());
                assert_eq!(fs::read(&path).unwrap(), bad);
            }
            fs::write(&path, b"abc").unwrap();
        }
    }
    #[test]
    fn a_failed_download_keeps_verified_files() {
        let dir = tempfile::tempdir().unwrap();
        let model = pair();
        let home = dir.path().join(model.directory);
        let calls = std::cell::RefCell::new(Vec::new());
        let run = |broken: &str| {
            calls.borrow_mut().clear();
            install_with(
                dir.path(),
                &model,
                || Ok(true),
                |to, _, asset| {
                    calls.borrow_mut().push(asset.name);
                    if asset.name == broken {
                        return Err("Model download failed.".into());
                    }
                    Ok(fs::write(to.join(asset.name), b"abc")?)
                },
            )
        };
        // The first file fails, so nothing stays.
        assert!(run("tokenizer.json").is_err());
        assert!(!home.exists());
        // The second file fails, so the first one stays and the next run skips it.
        assert!(run("weights").is_err());
        assert_eq!(*calls.borrow(), ["tokenizer.json", "weights"]);
        assert_eq!(fs::read(home.join("tokenizer.json")).unwrap(), b"abc");
        assert!(!home.join("weights").exists());
        assert_eq!(run("").unwrap(), Some(home.join("weights")));
        assert_eq!(*calls.borrow(), ["weights"]);
    }
    #[test]
    fn declined_terms_leave_no_trace() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(install(dir.path(), &pair(), || Ok(false)).unwrap(), None);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
        // An incomplete model still needs the answer, and the verified file stays.
        let home = dir.path().join("Neutrino-2");
        fs::create_dir(&home).unwrap();
        fs::write(home.join("tokenizer.json"), b"abc").unwrap();
        assert_eq!(install(dir.path(), &pair(), || Ok(false)).unwrap(), None);
        assert_eq!(fs::read(home.join("tokenizer.json")).unwrap(), b"abc");
    }
}
