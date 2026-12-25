//! Model containers that the CLI opens. A GGUF holds its own vocabulary. The Neutrino-2 file
//! needs the `tokenizer.json` that its publisher ships in the same directory.
use crate::Result;
use major_metal_core::{limits::*, ports::*, *};
use major_metal_metal::open_mmap;
use major_metal_runtime::{self as rt, *};
use major_metal_text::Tokenizer;
use std::{path::Path, sync::Arc};

pub(crate) const VOCABULARY_FILE: &str = "tokenizer.json";
pub(crate) const VOCABULARY_HINT: &str =
    "Place tokenizer.json in the same directory as the weights file.";

pub(crate) enum Source<'a> {
    Gguf(Box<Gguf<'a>>),
    Fv51 {
        model: Box<Fv51<'a>>,
        vocabulary: Arc<dyn MappedFile>,
        digest: [u8; 32],
    },
}

/// Use the directory that the user named, even when the weights file is a link.
fn open_vocabulary(weights: &Path) -> Result<Arc<dyn MappedFile>> {
    let beside = weights.with_file_name(VOCABULARY_FILE);
    if !beside.try_exists()? {
        return Err(VOCABULARY_HINT.into());
    }
    // The caller hashes the whole file, so check its size first.
    let length = std::fs::metadata(&beside)?.len();
    if !(1..=TOKENIZER_JSON_BYTES_MAX).contains(&length) {
        return Err(major_metal_text::Error::Limit.into());
    }
    Ok(open_mmap(&beside).map_err(rt::Error::from)?)
}

impl<'a> Source<'a> {
    /// Estimate the family before parsing. Both GGUF families share the smaller chunk tier.
    /// Reject the server file here, before its size can fail the memory check.
    pub fn family(file: &[u8]) -> Result<WeightFamily> {
        if is_fv51_server(file) {
            return Err(FormatError::Unsupported.into());
        }
        Ok(if is_fv51(file) {
            WeightFamily::Fv51
        } else {
            WeightFamily::Trellis
        })
    }
    /// Read the first bytes only. An unreadable file is left to the loader to report.
    pub fn is_fv51_path(path: &Path) -> bool {
        use std::io::Read;
        let mut magic = [0; 8];
        std::fs::File::open(path)
            .and_then(|mut f| f.read_exact(&mut magic))
            .is_ok_and(|()| is_fv51(&magic))
    }
    pub fn parse(file: &'a [u8], path: &Path) -> Result<Self> {
        let name = path.to_str().ok_or("invalid model path")?;
        if !is_fv51(file) {
            return Ok(Self::Gguf(Box::new(parse_named(file, name)?)));
        }
        let model = Box::new(parse_fv51(file, name)?);
        let vocabulary = open_vocabulary(path)?;
        let digest = ikv::digest(vocabulary.as_slice());
        assert_eq!(model.manifest.weight_family, WeightFamily::Fv51);
        assert!(!name.is_empty());
        Ok(Self::Fv51 {
            model,
            vocabulary,
            digest,
        })
    }
    pub fn manifest(&self) -> &ModelManifest {
        match self {
            Self::Gguf(model) => &model.manifest,
            Self::Fv51 { model, .. } => &model.manifest,
        }
    }
    /// Must equal `Weights::fingerprint` for the same files.
    pub fn fingerprint(&self, file: &[u8]) -> [u8; 32] {
        match self {
            Self::Gguf(_) => ikv::source_digest(file, None),
            Self::Fv51 { digest, .. } => ikv::source_digest(file, Some(digest)),
        }
    }
    pub fn tokenizer(&self) -> Result<Tokenizer> {
        Ok(match self {
            Self::Gguf(model) => Tokenizer::from_gguf(&model.tokenizer)?,
            Self::Fv51 { vocabulary, .. } => Tokenizer::from_json(vocabulary.as_slice())?,
        })
    }
    /// Map the weights for the device and release the vocabulary file.
    pub fn bind(self, gpu: Arc<dyn ComputeBackend>, file: Arc<dyn MappedFile>) -> Result<Weights> {
        Ok(match self {
            Self::Gguf(model) => Weights::bind(gpu, file, *model)?,
            Self::Fv51 { model, digest, .. } => Weights::bind_fv51(gpu, file, *model, digest)?,
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn magic_selects_the_container() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model");
        for (bytes, fv51) in [
            (b"FV51MAC1rest".as_slice(), true),
            (b"FERMV510rest", true),
            (b"GGUF\x03\0\0\0", false),
            (b"FV51", false),
            (b"", false),
        ] {
            std::fs::write(&path, bytes).unwrap();
            assert_eq!(Source::is_fv51_path(&path), fv51);
            let family = Source::family(bytes).ok();
            // Memory admission needs a family, so the server file cannot reach it.
            let expected = match (fv51, bytes.starts_with(b"FERM")) {
                (true, true) => None,
                (true, false) => Some(WeightFamily::Fv51),
                (false, _) => Some(WeightFamily::Trellis),
            };
            assert_eq!(family, expected);
        }
        assert!(!Source::is_fv51_path(&dir.path().join("absent")));
        assert!(!Source::is_fv51_path(dir.path()));
    }
    #[test]
    fn vocabulary_comes_from_the_named_directory() {
        let real = tempfile::tempdir().unwrap();
        let named = tempfile::tempdir().unwrap();
        let link = named.path().join("neutrino-2-mac.weights");
        std::os::unix::fs::symlink(real.path().join("blob"), &link).unwrap();
        std::fs::write(real.path().join(VOCABULARY_FILE), b"wrong").unwrap();
        let body = open_vocabulary(&link).err().unwrap().envelope();
        assert_eq!(body["code"], "invalid_argument");
        assert_eq!(body["message"], VOCABULARY_HINT);
        std::fs::write(named.path().join(VOCABULARY_FILE), b"right").unwrap();
        assert_eq!(open_vocabulary(&link).unwrap().as_slice(), b"right");
        // Check the size before the whole file is read.
        let file = std::fs::File::create(named.path().join(VOCABULARY_FILE)).unwrap();
        for (length, accepted) in [
            (0, false),
            (TOKENIZER_JSON_BYTES_MAX, true),
            (TOKENIZER_JSON_BYTES_MAX + 1, false),
        ] {
            file.set_len(length).unwrap();
            match open_vocabulary(&link) {
                Ok(_) => assert!(accepted),
                Err(e) => {
                    assert!(!accepted);
                    assert_eq!(e.envelope()["code"], "invalid_text");
                }
            }
        }
    }
    #[test]
    fn check_rejects_neutrino_before_it_opens_the_reference() {
        use crate::cli::{Cli, CliSubcommand};
        use clap::Parser;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("neutrino-2-mac.weights");
        let run = |magic: &[u8]| {
            std::fs::write(&path, magic).unwrap();
            let args = [
                "mm",
                "check",
                "-m",
                path.to_str().unwrap(),
                "--ref",
                "absent",
            ];
            let CliSubcommand::Check {
                model,
                reference,
                max_kl,
            } = Cli::parse_from(args).command
            else {
                panic!("expected check")
            };
            crate::check(&model, reference, max_kl)
                .err()
                .unwrap()
                .envelope()
        };
        let body = run(b"FV51MAC1");
        assert_eq!(body["code"], "invalid_argument");
        let expected = "check has no reference engine for Neutrino-2.";
        assert_eq!(body["message"], expected);
        assert_eq!(run(b"GGUF0000")["code"], "io_error");
    }
    #[test]
    fn server_file_has_a_specific_message() {
        let file = b"FERMV510........";
        let expected =
            "This is the Neutrino-2 server file. Download neutrino-2-mac.weights instead.";
        for error in [
            Source::family(file).err(),
            Source::parse(file, Path::new("m")).err(),
        ] {
            let body = error.unwrap().envelope();
            assert_eq!(body["code"], "invalid_format");
            assert_eq!(body["message"], expected);
        }
    }
}
