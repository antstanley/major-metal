use crate::{App, Result};
use major_metal_core::*;
use major_metal_runtime::*;
use serde_json::{Value, json};
use std::time::Instant;
/// Neutrino-2 has no engine that can produce an independent dump.
pub const NO_REFERENCE: &str = "check has no reference engine for Neutrino-2.";

pub fn check(app: &App, file: std::fs::File, max_kl: f64) -> Result<()> {
    let mut kv = app.resident_cache(false)?;
    let (reference, name) = match app.weights.manifest.weight_family {
        WeightFamily::Trellis => (ReferenceEngine::LlamaCppMach, "llama_cpp_mach"),
        WeightFamily::BlockQuant => (ReferenceEngine::LlamaCpp, "llama_cpp"),
        WeightFamily::Fv51 => return Err(NO_REFERENCE.into()),
    };
    let r = check_dump(&app.weights, &mut kv, file, reference, max_kl)?;
    let report = json!({"id":r.id.to_string(),"reference_engine":name,
  "tokens_checked":r.tokens_checked.0,"exact_argmax_matches":r.exact_argmax_matches.0,
  "max_logit_diff":r.max_logit_diff,"max_kl_divergence":r.max_kl_divergence,
  "passed":r.passed});
    println!("{report}");
    if !r.passed {
        return Err("reference gate failed".into());
    }
    assert_eq!(r.exact_argmax_matches, r.tokens_checked);
    assert!(r.tokens_checked.0 > 0);
    Ok(())
}
fn measure(app: &App, req: Request<'_>, lanes: u8) -> Result<Value> {
    let start = Instant::now();
    let results = std::thread::scope(|s| -> Result<Vec<_>> {
        let mut workers = Vec::new();
        for _ in 0..lanes {
            workers
                .push(s.spawn(move || -> Result<_> { Ok(app.lane()?.generate(req, |_| true)?) }));
        }
        workers
            .into_iter()
            .map(|w| w.join().map_err(|_| "lane failed")?)
            .collect()
    })?;
    let wall = start.elapsed().as_secs_f64() * 1e3;
    let first = results.first().ok_or("no active lane")?;
    let p = first.prefill;
    let duration = results
        .iter()
        .map(|r| r.decode.decode_ms.0)
        .fold(0.0, f64::max);
    let count = Tokens(req.max_tokens.0 * u64::from(lanes));
    let d = DecodeStepStats::measured(
        Tokens(count.0 - u64::from(lanes)),
        lanes,
        Milliseconds(duration),
    )?;
    assert!(wall >= duration);
    assert_eq!(results.len(), usize::from(lanes));
    Ok(
        json!({"active_lanes":lanes,"wall_ms":wall,"prompt_tokens":p.prompt_tokens.0,
  "chunk_tokens":p.chunk_tokens.0,"prefill_ms":p.prefill_ms.0,"prefill_tok_s":p.prefill_tok_s,
  "decode_ms":duration,"generated_tokens":count.0,"decode_tok_s":d.decode_tok_s,
  "agg_decode_tok_s":d.agg_decode_tok_s}),
    )
}
pub fn bench(app: &App, text: &str, max_tokens: Tokens, lanes: u8, machine: bool) -> Result<()> {
    let prompt = app.tokenizer.encode(text)?;
    let req = Request {
        prompt: &prompt,
        max_tokens,
        stops: &[],
        sampling: SamplingParams {
            temperature: 0.,
            ..Default::default()
        },
    };
    let single = measure(app, req, 1)?;
    let multi = if lanes == 1 {
        single.clone()
    } else {
        measure(app, req, lanes)?
    };
    if machine {
        println!(
            "{}",
            json!({"load_ms":app.load_ms,"single":single,"multi":multi})
        );
    } else {
        println!(
            "Load {:.1} ms, prefill {} tok/s, decode {} tok/s, {} lanes {} tok/s",
            app.load_ms,
            single["prefill_tok_s"],
            single["decode_tok_s"],
            lanes,
            multi["agg_decode_tok_s"]
        );
    }
    Ok(())
}
