//! Composition root. All device and storage access goes through the adapters.
#![forbid(unsafe_code)]
mod admission;
mod cli;
mod error;
mod handlers;
mod http;
mod http2;
mod http3;
mod init;
mod load;
mod pack;
mod pool;
mod server_config;
mod source;
mod sse;
mod telemetry;
mod tls;
mod update;
use cli::{Cli, CliSubcommand::*};
use load::App;
use major_metal_core::{limits::*, *};
use major_metal_runtime::{Request, SamplingParams};
use major_metal_text::{Effort, Reply, Utf8Stream};
use std::io::{self, BufRead, Read, Write};
type Result<T> = std::result::Result<T, error::CliError>;
fn main() -> std::process::ExitCode {
    let cli = server_config::parse(std::env::args_os().collect()).unwrap_or_else(|e| e.exit());
    match execute(cli) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{}", e.envelope());
            std::process::ExitCode::FAILURE
        }
    }
}
fn execute(cli: Cli) -> Result<()> {
    match cli.command {
        Init { config } => init::run(config),
        Update { check, yes } => update::run(check, yes),
        Serve { model, network } => http::serve(model, network, None),
        ServePool {
            model,
            network,
            pool,
        } => http::serve(model, network, Some(pool)),
        Run {
            model,
            prompt,
            sample,
            effort,
        } => {
            let params = sample.params()?;
            let input = prompt.read(None)?;
            let app = App::load(&model, 1)?;
            run(&app, &input, params, Tokens(sample.max_tokens), effort)
        }
        Chat {
            model,
            sample,
            system,
            hide_thinking,
            effort,
        } => {
            let params = sample.params()?;
            let app = App::load(&model, 1)?;
            chat(
                &app,
                system,
                params,
                Tokens(sample.max_tokens),
                effort,
                hide_thinking,
            )
        }
        Bench {
            model,
            prompt,
            max_tokens,
            lanes,
            json,
        } => {
            let text = prompt.read(Some("Hello, world"))?;
            let app = App::load(&model, lanes)?;
            telemetry::bench(&app, &text, Tokens(max_tokens), lanes, json)
        }
        Pack {
            model,
            file,
            output,
            bos_strip,
            label,
        } => {
            if model.ikv.is_some() || model.kv_disk_spill {
                return Err("cannot pack a mounted or spilled prefix".into());
            }
            pack::compile(&model, file, output, bos_strip, label)
        }
        Check {
            model,
            reference,
            max_kl,
        } => check(&model, reference, max_kl),
    }
}
fn check(model: &cli::Model, reference: std::path::PathBuf, max_kl: f64) -> Result<()> {
    if model.ikv.is_some() || model.kv_disk_spill {
        return Err("check requires an empty resident context".into());
    }
    if !(0.0..=0.01).contains(&max_kl) {
        return Err("max-kl must be in 0..=0.01".into());
    }
    if source::Source::is_fv51_path(&model.model) {
        return Err(telemetry::NO_REFERENCE.into());
    }
    let file = std::fs::File::open(reference)?;
    telemetry::check(&App::load(model, 1)?, file, max_kl)
}
fn run(
    app: &App,
    text: &str,
    sampling: SamplingParams,
    max_tokens: Tokens,
    effort: Option<Effort>,
) -> Result<()> {
    let tok = &app.tokenizer;
    let prompt = if let Some(level) = effort {
        tok.chat(
            &[ChatTurn {
                role: Role::User,
                content: text.into(),
            }],
            level,
            &[],
        )?
    } else {
        tok.encode(text)?
    };
    let request = Request {
        prompt: &prompt,
        max_tokens,
        sampling,
        stops: &app.stops(),
    };
    let mut out = io::stdout().lock();
    let mut tokens = Vec::new();
    let mut stream = Utf8Stream::new();
    let g = app.lane()?.generate(request, |event| {
        if let Some(id) = event {
            if effort.is_none() {
                let Ok(bytes) = tok.piece(id) else {
                    return false;
                };
                let chunk = stream.push(bytes);
                if chunk.is_empty() {
                    return true;
                }
                return out
                    .write_all(chunk.as_bytes())
                    .and_then(|()| out.flush())
                    .is_ok();
            }
            tokens.push(id)
        }
        true
    })?;
    if effort.is_some() {
        write!(
            out,
            "{}",
            Reply::parse_lossy(tok, &tokens, "run", !g.stopped)?.text
        )?;
    } else {
        let tail = stream.finish();
        if !tail.is_empty() {
            out.write_all(tail.as_bytes())?;
        }
    }
    writeln!(out)?;
    Ok(())
}
fn chat(
    app: &App,
    system: Option<String>,
    sampling: SamplingParams,
    max_tokens: Tokens,
    effort: Option<Effort>,
    hide: bool,
) -> Result<()> {
    let tok = &app.tokenizer;
    let effort = effort.unwrap_or_else(|| tok.default_effort());
    let mut lane = app.lane()?;
    let mut turns: Vec<_> = system
        .into_iter()
        .map(|content| ChatTurn {
            role: Role::System,
            content,
        })
        .collect();
    let mut stdin = io::stdin().lock();
    for turn in 0..app.config.max_context_tokens.0 {
        eprint!("> ");
        let mut line = String::new();
        let n = stdin
            .by_ref()
            .take(CLI_PROMPT_FILE_BYTES_MAX + 1)
            .read_line(&mut line)?;
        if n == 0 || line.trim() == "/exit" {
            break;
        }
        if n as u64 > CLI_PROMPT_FILE_BYTES_MAX {
            return Err("line too long".into());
        }
        let content = line.trim_end().into();
        let role = Role::User;
        turns.push(ChatTurn { role, content });
        let all = tok.chat(&turns, effort, &[])?;
        // Re-encoding can canonicalize tool arguments or partial frames. Rebuild on mismatch.
        if !all.starts_with(lane.context()) {
            drop(lane);
            lane = app.lane()?;
        }
        let suffix = &all[lane.context().len()..];
        let request = Request {
            prompt: suffix,
            max_tokens,
            sampling,
            stops: &app.stops(),
        };
        let mut result = Vec::new();
        let g = lane.generate(request, |id| {
            result.extend(id);
            true
        })?;
        let reply = Reply::parse_lossy(tok, &result, &format!("t{turn}"), !g.stopped)?;
        if !hide && !reply.thinking.is_empty() {
            println!("{}", reply.thinking)
        }
        println!("{}", reply.text);
        turns.push(ChatTurn {
            role: Role::Assistant {
                thinking: Some(reply.thinking),
                tool_calls: reply.calls,
            },
            content: reply.text,
        });
        assert!(lane.context().len() <= all.len() + result.len());
        assert!(!lane.context().is_empty());
    }
    Ok(())
}
