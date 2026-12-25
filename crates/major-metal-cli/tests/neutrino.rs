//! Live checks of the published Neutrino-2 files. Set `MAJOR_METAL_NEUTRINO2` to the weights
//! file, with `tokenizer.json` beside it, and `MAJOR_METAL_MODEL` to the Majorana-1S GGUF.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used)] // Test fixture setup uses externally supplied files.
use major_metal_core::{limits::*, ports::*, *};
use major_metal_metal::{MemoryProbe, Metal, open_mmap};
use major_metal_runtime::*;
use major_metal_text::{Effort, Tokenizer};
use std::{path::PathBuf, sync::Arc};

/// Two paragraphs of Charles Darwin, The Voyage of the Beagle, chapter VIII (public domain).
const PASSAGE: &str = include_str!("data/patagonia.txt");
const CONTEXT: u64 = 1024;

fn path(variable: &str) -> PathBuf {
    std::env::var_os(variable).unwrap().into()
}
fn vocabulary() -> Arc<dyn MappedFile> {
    let weights = path("MAJOR_METAL_NEUTRINO2");
    open_mmap(weights.with_file_name("tokenizer.json")).unwrap()
}
fn device(manifest: &ModelManifest) -> Arc<Metal> {
    let scratch = Reservations {
        host_bytes: Bytes(512 * MIB),
        params_bytes: Bytes(FV51_CONVERTED_BYTES),
        prefill_scratch_bytes: Bytes(ARENA_BYTES + INPUT_BYTES + UNIFORM_BYTES),
        ..Default::default()
    };
    let probe = MemoryProbe.probe_device().unwrap();
    let budget = MemoryBudget::plan(&probe, manifest, &scratch).unwrap();
    Arc::new(Metal::new(budget.effective_wired_cap_bytes).unwrap())
}
fn neutrino() -> (Weights, Tokenizer) {
    let name = path("MAJOR_METAL_NEUTRINO2");
    let file = open_mmap(&name).unwrap();
    let model = parse_fv51(file.as_slice(), name.to_str().unwrap()).unwrap();
    assert_eq!(model.manifest.quant_tensors.len(), 510);
    assert!((model.manifest.bits_per_weight - 1.486).abs() < 1e-3);
    let json = vocabulary();
    let gpu = device(&model.manifest);
    let digest = ikv::digest(json.as_slice());
    let weights = Weights::bind_fv51(gpu, file.clone(), model, digest).unwrap();
    (weights, Tokenizer::from_json(json.as_slice()).unwrap())
}
fn majorana() -> (Weights, Tokenizer) {
    let file = open_mmap(path("MAJOR_METAL_MODEL")).unwrap();
    let model = parse_gguf(file.as_slice()).unwrap();
    let tokenizer = Tokenizer::from_gguf(&model.tokenizer).unwrap();
    let gpu = device(&model.manifest);
    (Weights::bind(gpu, file.clone(), model).unwrap(), tokenizer)
}
fn cache(w: &Weights) -> KvCache {
    let config = KvCacheConfig {
        kv_mode: KvMode::WhtKv4,
        max_context_tokens: Tokens(CONTEXT),
        kv_disk_spill: false,
    };
    KvCache::new(w, config).unwrap()
}
/// Mean negative log-likelihood in nats per predicted token.
fn score(w: &Weights, ids: &[u32]) -> f64 {
    let mut commands = Commands::new(w).unwrap();
    let mut kv = cache(w);
    let mut total = 0.;
    for pair in ids.windows(2) {
        let logits = commands.forward(&mut kv, pair[0], false, 0.).unwrap();
        let top = logits.iter().copied().fold(f32::MIN, f32::max);
        let sum: f64 = logits.iter().map(|x| f64::from(x - top).exp()).sum();
        total += sum.ln() - f64::from(logits[pair[1] as usize] - top);
    }
    total / (ids.len() - 1) as f64
}

#[test]
#[ignore = "requires neutrino-2-mac.weights and a Majorana-1S GGUF"]
fn live_likelihood_matches_majorana() {
    let (w, tok) = neutrino();
    let ids = tok.encode(PASSAGE.trim_end()).unwrap();
    assert!((512..CONTEXT).contains(&(ids.len() as u64)));
    let ours = score(&w, &ids);
    drop(w);
    let (w, tok) = majorana();
    let ids = tok.encode(PASSAGE.trim_end()).unwrap();
    let reference = score(&w, &ids);
    eprintln!("tokens {} fv51 {ours:.4} trellis {reference:.4}", ids.len());
    assert!((ours - reference).abs() < 0.15);
}

#[test]
#[ignore = "requires neutrino-2-mac.weights"]
fn live_prefill_matches_scalar() {
    let (w, tok) = neutrino();
    let ids = tok.encode(PASSAGE).unwrap();
    let mut commands = Commands::new(&w).unwrap();
    let mut single = cache(&w);
    let mut tiled = cache(&w);
    for id in &ids[..48] {
        commands.prefill_token(&mut single, *id).unwrap();
    }
    let mut done = 0;
    while done < 48 {
        let n = (48 - done).min(16);
        done += commands.prefill(&mut tiled, &ids[done..done + n]).unwrap();
    }
    let mut next = ids[48];
    for step in 0..16 {
        let a = commands.forward(&mut single, next, false, 0.).unwrap();
        let b = commands.forward(&mut tiled, next, false, 0.).unwrap();
        let worst = a.iter().zip(&b).map(|(a, b)| (a - b).abs());
        let worst = worst.fold(0f32, f32::max);
        eprintln!("step {step} max logit difference {worst}");
        assert!(worst < 0.05);
        assert_eq!(argmax(&a).unwrap(), argmax(&b).unwrap());
        next = argmax(&a).unwrap();
    }
}

#[test]
#[ignore = "requires neutrino-2-mac.weights"]
fn live_greedy_answers_are_factual() {
    let (w, tok) = neutrino();
    let mut commands = Commands::new(&w).unwrap();
    let stop = tok.vocab.eot_token_id;
    for (question, answer) in [
        ("What is the capital of Japan?", "Tokyo"),
        ("Which planet is known as the Red Planet?", "Mars"),
        ("What is 17 multiplied by 6?", "102"),
        ("Who wrote the play Hamlet?", "Shakespeare"),
        ("What is the chemical symbol for gold?", "Au"),
        ("How many days are there in a leap year?", "366"),
    ] {
        let turn = ChatTurn {
            role: Role::User,
            content: question.into(),
        };
        let prompt = tok.chat(&[turn], Effort::None, &[]).unwrap();
        let mut kv = cache(&w);
        let mut logits = Vec::new();
        for id in &prompt {
            logits = commands.forward(&mut kv, *id, false, 0.).unwrap();
        }
        let mut reply = Vec::new();
        for _ in 0..32 {
            let id = argmax(&logits).unwrap();
            if id == stop {
                break;
            }
            reply.push(id);
            logits = commands.forward(&mut kv, id, false, 0.).unwrap();
        }
        let text = tok.decode(&reply).unwrap();
        eprintln!("{question} {text}");
        assert!(text.contains(answer), "{question} {text}");
    }
}

#[test]
#[ignore = "requires tokenizer.json and a Majorana-1S GGUF"]
fn live_vocabulary_matches_majorana() {
    let file = open_mmap(path("MAJOR_METAL_MODEL")).unwrap();
    let data = parse_gguf(file.as_slice()).unwrap().tokenizer;
    let json = vocabulary();
    let ours = Tokenizer::from_json(json.as_slice()).unwrap();
    let theirs = Tokenizer::from_gguf(&data).unwrap();
    for id in 0..VOCAB {
        assert_eq!(ours.decode_lossy(&[id]), theirs.decode_lossy(&[id]));
    }
    let raw: serde_json::Value = serde_json::from_slice(json.as_slice()).unwrap();
    let merges = raw["model"]["merges"].as_array().unwrap();
    assert_eq!(merges.len(), data.merges.len());
    for (a, b) in merges.iter().zip(&data.merges) {
        let joined = format!("{} {}", a[0].as_str().unwrap(), a[1].as_str().unwrap());
        assert_eq!(joined, *b);
    }
    assert_eq!(ours.encode("kwargs").unwrap().len(), 1);
    assert_eq!(ours.vocab.bos_token_id, theirs.vocab.bos_token_id);
    assert_eq!(ours.vocab.eos_token_id, theirs.vocab.eos_token_id);
}
