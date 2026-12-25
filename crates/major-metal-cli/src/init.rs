//! Interactive local setup. No model allocation or running server is needed.
mod catalog;
mod download;

use crate::{
    Result, server_config,
    source::{VOCABULARY_FILE, VOCABULARY_HINT},
};
use catalog::{LOCAL_CHOICE, SETTINGS_CHOICE};
use major_metal_core::{KvMode, Tokens, limits::*};
use major_metal_runtime::KvCacheConfig;
use std::{
    env, fs,
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
};
use toml_edit::{DocumentMut, value};

const ANSWER_MAX: u64 = 4096;
const ATTEMPTS: usize = 32;

fn ask(prompt: &str) -> Result<String> {
    print!("{prompt} ");
    io::stdout().flush()?;
    let mut answer = String::new();
    let count = io::stdin()
        .lock()
        .take(ANSWER_MAX + 1)
        .read_line(&mut answer)?;
    if count == 0 || count as u64 > ANSWER_MAX {
        return Err("Setup cancelled or input too long.".into());
    }
    Ok(answer.trim().to_owned())
}

fn confirm(prompt: &str) -> Result<bool> {
    for _ in 0..ATTEMPTS {
        match ask(&format!("{prompt} [y/N]"))?
            .to_ascii_lowercase()
            .as_str()
        {
            "y" | "yes" => return Ok(true),
            "" | "n" | "no" => return Ok(false),
            _ => println!("Enter y or n."),
        }
    }
    Err("Too many invalid answers.".into())
}

fn number(prompt: &str, default: u64, max: u64) -> Result<u64> {
    assert!((1..=max).contains(&default));
    for _ in 0..ATTEMPTS {
        let input = ask(&format!("{prompt} [{default}]"))?;
        if input.is_empty() {
            return Ok(default);
        }
        if let Ok(n) = input.parse::<u64>()
            && (1..=max).contains(&n)
        {
            return Ok(n);
        }
        println!("Enter a whole number from 1 through {max}.");
    }
    Err("Too many invalid answers.".into())
}

struct Settings {
    port: u64,
    lanes: u8,
    cache: KvCacheConfig,
}

impl Settings {
    fn prompt() -> Result<Self> {
        let port = number("Local HTTP port on 127.0.0.1", 8080, 65535)?;
        let context = number("Context size in tokens", 4096, CONTEXT_TOKENS_MAX)?;
        let count = number("Concurrent lanes", 1, u64::from(BATCH_LANES_MAX))?;
        let lanes = u8::try_from(count).map_err(|_| "invalid lane count")?;
        for _ in 0..ATTEMPTS {
            let input = ask("KV cache format (kv4, kv8, fp16) [kv4]")?;
            let kv_mode = match input.to_ascii_lowercase().as_str() {
                "" | "kv4" => KvMode::WhtKv4,
                "kv8" => KvMode::Kv8,
                "fp16" => KvMode::Fp16,
                _ => continue,
            };
            let cache = KvCacheConfig {
                kv_mode,
                max_context_tokens: Tokens(context),
                kv_disk_spill: false,
            };
            cache.validate()?;
            return Ok(Self { port, lanes, cache });
        }
        Err("Too many invalid answers.".into())
    }

    fn document(&self, model: &Path) -> Result<DocumentMut> {
        let mut doc = DocumentMut::new();
        doc["model"] = value(model.to_str().ok_or("invalid model path")?);
        doc["bind"] = value(format!("127.0.0.1:{}", self.port));
        doc["context"] =
            value(i64::try_from(self.cache.max_context_tokens.0).map_err(|_| "invalid context")?);
        doc["lanes"] = value(i64::from(self.lanes));
        match self.cache.kv_mode {
            KvMode::WhtKv4 => doc["kv4"] = value(true),
            KvMode::Kv8 => doc["kv8"] = value(true),
            KvMode::Fp16 => {}
        }
        Ok(doc)
    }
}

fn regular_file(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => Ok(true),
        Ok(_) => Err("Path is not a regular file. Choose a different path.".into()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}

fn local_model(home: &Path, dir: &Path) -> Result<PathBuf> {
    let default = dir.join(catalog::MODELS[0].weights().name);
    let input = ask(&format!("Model path [{}]", default.display()))?;
    let path = if input.is_empty() {
        fs::create_dir_all(dir)?;
        default
    } else if let Some(relative) = input.strip_prefix("~/") {
        home.join(relative)
    } else {
        env::current_dir()?.join(input)
    };
    match fs::metadata(&path) {
        Ok(meta) if meta.is_file() => {}
        Ok(_) => return Err("Choose a regular model file.".into()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            println!("Before starting, place your model at {}", path.display());
        }
        Err(e) => return Err(e.into()),
    }
    let separate = path.extension().is_some_and(|x| x == "weights");
    if separate && !path.with_file_name(VOCABULARY_FILE).try_exists()? {
        println!("{VOCABULARY_HINT}");
    }
    Ok(path)
}

/// Show the terms of a restricted model. The default answer declines them.
fn accept(model: &catalog::Model) -> Result<bool> {
    let Some(terms) = model.terms else {
        return Ok(true);
    };
    println!("{terms}");
    confirm("Do you accept this license and want to download the model?")
}

fn choose_model(home: &Path, settings: &mut Settings) -> Result<PathBuf> {
    let dir = home.join(".local/share/major-metal/models");
    let mut estimates = catalog::menu(settings.cache, settings.lanes)?;
    let prompt = format!(
        "Choose a download (1-{}), local file ({LOCAL_CHOICE}) or new settings \
         ({SETTINGS_CHOICE}) [{LOCAL_CHOICE}]",
        LOCAL_CHOICE - 1
    );
    for _ in 0..ATTEMPTS {
        let input = ask(&prompt)?;
        let choice = if input.is_empty() {
            LOCAL_CHOICE
        } else {
            input.parse().unwrap_or(0)
        };
        let index = match choice {
            LOCAL_CHOICE => return local_model(home, &dir),
            SETTINGS_CHOICE => {
                *settings = Settings::prompt()?;
                estimates = catalog::menu(settings.cache, settings.lanes)?;
                continue;
            }
            1..LOCAL_CHOICE => choice - 1,
            _ => continue,
        };
        if estimates[index].fits() == Some(false)
            && !confirm("This model exceeds the server budget. Install anyway?")?
        {
            continue;
        }
        let model = &catalog::MODELS[index];
        if let Some(path) = download::install(&dir, model, || accept(model))? {
            return Ok(path);
        }
    }
    Err("Too many invalid answers.".into())
}

fn quoted(path: &Path) -> String {
    format!("'{}'", path.to_string_lossy().replace('\'', "'\\''"))
}

fn fish_quoted(path: &Path) -> String {
    let escaped = path
        .to_string_lossy()
        .replace('\\', "\\\\")
        .replace('\'', "\\'");
    format!("'{escaped}'")
}

fn shell_quoted(path: &Path, is_fish: bool) -> String {
    if is_fish {
        fish_quoted(path)
    } else {
        quoted(path)
    }
}

fn normalize_path(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::Normal(_)) => {
                    out.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                Some(Component::ParentDir | Component::CurDir) | None => {
                    out.push(comp.as_os_str());
                }
            },
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::Normal(s) => out.push(s),
        }
    }
    out
}

fn same_path(a: &Path, b: &Path) -> Result<bool> {
    let a_abs = normalize_path(&std::path::absolute(a)?);
    let b_abs = normalize_path(&std::path::absolute(b)?);
    Ok(a_abs == b_abs)
}

fn instructions(config: &Path, model: &Path, settings: &Settings) {
    let mode = match settings.cache.kv_mode {
        KvMode::WhtKv4 => " --kv4",
        KvMode::Kv8 => " --kv8",
        KvMode::Fp16 => "",
    };
    let context = settings.cache.max_context_tokens.0;
    let options = format!("-c {context}{mode}");
    let is_fish = env::var("SHELL").is_ok_and(|s| s.ends_with("/fish"));
    println!("\nStart the server at http://127.0.0.1:{}", settings.port);
    println!(
        "  major-metal serve --config {}",
        shell_quoted(config, is_fish)
    );
    println!("\nOr use the CLI directly");
    let set = if is_fish { "set MODEL " } else { "MODEL=" };
    println!("  {set}{}", shell_quoted(model, is_fish));
    println!("  major-metal run -m \"$MODEL\" {options} --greedy -p \"Hello\" -n 16");
    println!("  major-metal chat -m \"$MODEL\" {options} --effort none");
}

pub fn run(config: Option<PathBuf>) -> Result<()> {
    let home = env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .ok_or("An absolute HOME directory is required.")?;
    let path = config.unwrap_or_else(|| server_config::user_config(&home));
    let replace = regular_file(&path)?;
    if replace && !confirm(&format!("Replace {} and choose a model?", path.display()))? {
        let is_fish = env::var("SHELL").is_ok_and(|s| s.ends_with("/fish"));
        println!("Keeping {}", path.display());
        println!(
            "  major-metal serve --config {}",
            shell_quoted(&path, is_fish)
        );
        return Ok(());
    }
    println!("Choose server settings to estimate memory for each model.");
    println!("Press Enter to accept each default. No model is downloaded by default.\n");
    let mut settings = Settings::prompt()?;
    let model = choose_model(&home, &mut settings)?;
    if same_path(&path, &model)? {
        return Err("Choose separate paths for the config and model.".into());
    }
    let doc = settings.document(&model)?;
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    write!(temp, "{doc}")?;
    temp.as_file().sync_all()?;
    if replace {
        temp.persist(&path)?;
    } else {
        temp.persist_noclobber(&path)?;
    }
    println!("Saved {}", path.display());
    instructions(&path, &model, &settings);
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn generated_settings_round_trip_through_serve() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("custom.toml");
        let path = dir.path().join(r#"my "quoted" model's \ file.gguf"#);
        for mode in [KvMode::Fp16, KvMode::WhtKv4, KvMode::Kv8] {
            let settings = Settings {
                port: 9090,
                lanes: 2,
                cache: KvCacheConfig {
                    kv_mode: mode,
                    max_context_tokens: Tokens(8192),
                    kv_disk_spill: false,
                },
            };
            fs::write(&file, settings.document(&path).unwrap().to_string()).unwrap();
            let args = vec![
                "mm".into(),
                "serve".into(),
                "--config".into(),
                file.clone().into(),
            ];
            let crate::cli::CliSubcommand::Serve { model, network } =
                server_config::parse(args).unwrap().command
            else {
                panic!("expected serve")
            };
            assert_eq!(model.model, path);
            assert_eq!(model.config().kv_mode, mode);
            assert_eq!(model.context, 8192);
            assert_eq!(network.lanes, 2);
            assert_eq!(network.bind.to_string(), "127.0.0.1:9090");
        }
    }

    #[test]
    fn path_normalization_catches_parent_and_current_dir_aliases() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("model.gguf");
        let aliased = dir.path().join("sub/.././model.gguf");
        assert!(same_path(&target, &aliased).unwrap());
        let other = dir.path().join("sub/../other.gguf");
        assert!(!same_path(&target, &other).unwrap());
        assert_eq!(normalize_path(Path::new("/")), Path::new("/"));
        assert_eq!(normalize_path(Path::new("/../../foo")), Path::new("/foo"));
        assert_eq!(normalize_path(Path::new("../foo")), Path::new("../foo"));
        assert_eq!(normalize_path(Path::new("a/../../b")), Path::new("../b"));
    }

    #[test]
    fn fish_quoting_escapes_backslashes_and_single_quotes() {
        let path = Path::new(r#"/tmp/my "weights"\file's.gguf"#);
        assert_eq!(quoted(path), r#"'/tmp/my "weights"\file'\''s.gguf'"#);
        assert_eq!(fish_quoted(path), r#"'/tmp/my "weights"\\file\'s.gguf'"#);
    }
}
