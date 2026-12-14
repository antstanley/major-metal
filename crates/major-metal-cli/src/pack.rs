use crate::{
    App, Result,
    cli::{Model, Prompt},
};
use major_metal_core::{Tokens, limits::*};
use major_metal_runtime::{Commands, KvCache, ikv::*};
use std::{
    io::{Read, Seek},
    path::PathBuf,
};

pub fn compile(
    model: &Model,
    file: PathBuf,
    output: PathBuf,
    strip: u32,
    label: Option<String>,
) -> Result<()> {
    let default = file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("cartridge");
    let name = label.unwrap_or_else(|| default.to_string());
    if output.try_exists()? {
        return Err("output already exists".into());
    }
    let dir = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    let prompt = Prompt {
        file: Some(file),
        prompt: None,
    }
    .read(None)?;
    let app = App::load(model, 1)?;
    let ids = app.tokenizer.encode(&prompt)?;
    let n = Tokens(ids.len() as u64);
    if n.0 + u64::from(strip) > model.context {
        return Err("prompt and BOS exceed context".into());
    }
    let fingerprint = app.weights.fingerprint();
    Ikv::new(
        app.config.kv_mode,
        n,
        Tokens(n.0.min(KV_SWA_WINDOW_TOKENS)),
        strip,
        &name,
        fingerprint,
    )?;
    let mut kv = KvCache::new(&app.weights, app.config)?;
    let mut c = Commands::new(&app.weights)?;
    let bos = app.tokenizer.vocab.bos_token_id;
    let all = std::iter::repeat_n(bos, usize::try_from(strip)?)
        .chain(ids)
        .collect::<Vec<_>>();
    let mut done = 0;
    for _ in 0..all.len() {
        if done == all.len() {
            break;
        }
        done += c.prefill(&mut kv, &all[done..])?;
    }
    kv.pack(&app.weights, strip, &name, &mut tmp)?;
    let len = verify(&mut tmp, &fingerprint, n, &name)?;
    tmp.persist_noclobber(output)?;
    println!("Packed {} tokens in {} bytes", n.0, len);
    Ok(())
}
fn verify(
    tmp: &mut tempfile::NamedTempFile,
    fingerprint: &[u8; 32],
    n: Tokens,
    name: &str,
) -> Result<u64> {
    tmp.as_file().sync_all()?;
    tmp.rewind()?;
    let mut buf = vec![0; usize::try_from(MIB)?];
    tmp.read_exact(&mut buf[..HEADER_SIZE])?;
    let len = tmp.as_file().metadata()?.len();
    let mut verifier = IkvVerifier::start(
        &buf[..HEADER_SIZE],
        major_metal_core::Bytes(len),
        fingerprint,
    )?;
    for start in (IKV_HEADER_BYTES..len).step_by(buf.len()) {
        let block = &mut buf[..usize::try_from((len - start).min(MIB))?];
        tmp.read_exact(block)?;
        verifier.update(block)?;
    }
    let verified = verifier.finish(None)?;
    assert_eq!(verified.header().n_tokens, n);
    assert_eq!(verified.header().label, name);
    Ok(len)
}
