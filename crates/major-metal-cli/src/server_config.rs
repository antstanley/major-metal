//! Turn flat TOML settings into ordinary server options so clap validates
//! ranges, conflicts and dependencies on the combined input.
use crate::cli::Cli;
use clap::{
    Arg, ArgAction, ArgMatches, Command, CommandFactory, Error, Parser, builder::Resettable,
    error::ErrorKind, parser::ValueSource,
};
use std::{
    any::TypeId,
    ffi::OsString,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};
use toml_edit::{Document, Item};

#[cfg(test)]
mod tests;

const CONFIG_BYTES_MAX: u64 = 64 * 1024;

pub fn parse(mut args: Vec<OsString>) -> Result<Cli, Error> {
    let Some(name @ ("serve" | "serve-pool")) = args.get(1).and_then(|v| v.to_str()) else {
        return Cli::try_parse_from(args);
    };
    // Discover explicit flags without requiring values the file may supply.
    // Parse again with all constraints enabled before opening any model.
    let mut server = Cli::command()
        .find_subcommand(name)
        .cloned()
        .ok_or_else(|| Error::raw(ErrorKind::InvalidSubcommand, "unknown server"))?
        .mut_args(|a| a.required(false).requires(Resettable::Reset));
    let flags = match server.try_get_matches_from_mut(&args[1..]) {
        Ok(flags) => flags,
        Err(e) if matches!(e.kind(), ErrorKind::DisplayHelp | ErrorKind::DisplayVersion) => {
            return Cli::try_parse_from(args);
        }
        Err(e) => return Err(e),
    };
    let file = match flags.get_one::<PathBuf>("config") {
        Some(path) => path.clone(),
        None if name == "serve" && !flags.contains_id("model") => default_config(),
        None => return Cli::try_parse_from(args),
    };
    let settings = read(&file)?;
    args.extend(options(&file, &settings, &server, &flags)?);
    Cli::try_parse_from(args)
}

pub(crate) fn user_config(home: &Path) -> PathBuf {
    home.join(".config/major-metal/config.toml")
}

fn default_config() -> PathBuf {
    let local = PathBuf::from("server.toml");
    // A broken project config must surface its error instead of silently switching models.
    match std::fs::symlink_metadata(&local) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        _ => return local,
    }
    let Some(home) = std::env::var_os("HOME").filter(|p| Path::new(p).is_absolute()) else {
        return local;
    };
    user_config(Path::new(&home))
}

fn read(path: &Path) -> Result<Document<String>, Error> {
    let io = |e: std::io::Error| {
        Error::raw(
            ErrorKind::Io,
            format!(
                "cannot read server config {} ({})",
                path.display(),
                e.kind()
            ),
        )
    };
    let mut text = String::new();
    File::open(path)
        .map_err(io)?
        .take(CONFIG_BYTES_MAX + 1)
        .read_to_string(&mut text)
        .map_err(io)?;
    if text.len() as u64 > CONFIG_BYTES_MAX {
        return Err(invalid(path, "server config exceeds 64 KiB"));
    }
    Document::parse(text).map_err(|err| {
        let at = err.span().map_or(0, |s| s.start);
        invalid(
            path,
            &format!("invalid TOML at byte {at}: {}", err.message()),
        )
    })
}

fn invalid(path: &Path, message: &str) -> Error {
    Error::raw(
        ErrorKind::InvalidValue,
        format!("{}: {message}", path.display()),
    )
}

fn options(
    file: &Path,
    settings: &Document<String>,
    server: &Command,
    flags: &ArgMatches,
) -> Result<Vec<OsString>, Error> {
    let mut args = Vec::new();
    let explicit = |key: &str| flags.value_source(key) == Some(ValueSource::CommandLine);
    for (key, item) in settings.iter() {
        if key == "allow_remote" {
            return Err(invalid(
                file,
                "remote access requires --allow-remote on the command line",
            ));
        }
        let arg = server.get_arguments().find(|a| a.get_id().as_str() == key);
        let Some(arg) = arg.filter(|_| !matches!(key, "help" | "version" | "config")) else {
            return Err(invalid(file, &format!("unknown server setting '{key}'")));
        };
        let Some(value) = option(file, arg, item)? else {
            continue;
        };
        if explicit(key) || conflicts_with_cli(key, explicit) {
            continue;
        }
        args.push(value);
    }
    assert!(args.len() <= server.get_arguments().count());
    Ok(args)
}

fn conflicts_with_cli(key: &str, explicit: impl Fn(&str) -> bool) -> bool {
    match key {
        "kv4" => explicit("kv8") || explicit("kv_disk_spill"),
        "kv8" => explicit("kv4") || explicit("kv_disk_spill"),
        "kv_disk_spill" => explicit("kv4") || explicit("kv8") || explicit("ikv"),
        "ikv" => explicit("kv_disk_spill"),
        "tls_cert" | "tls_key" => explicit("tls_self_signed"),
        "tls_self_signed" => explicit("tls_cert") || explicit("tls_key"),
        _ => false,
    }
}

fn option(file: &Path, arg: &Arg, item: &Item) -> Result<Option<OsString>, Error> {
    let key = arg.get_id();
    let fail = |kind: &str| invalid(file, &format!("'{key}' must be {kind}"));
    let long = arg.get_long().ok_or_else(|| fail("a named option"))?;
    let mut flag = OsString::from(format!("--{long}"));
    if matches!(arg.get_action(), ArgAction::SetTrue) {
        let enabled = item.as_bool().ok_or_else(|| fail("a boolean"))?;
        return Ok(enabled.then_some(flag));
    }
    // A single --name=value argument keeps spaces and leading dashes literal.
    flag.push("=");
    let ty = arg.get_value_parser().type_id();
    if ty == TypeId::of::<PathBuf>() {
        let value = item
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| fail("a path"))?;
        flag.push(file.parent().unwrap_or(Path::new("")).join(value));
    } else if ty == TypeId::of::<String>() || ty == TypeId::of::<std::net::SocketAddr>() {
        flag.push(item.as_str().ok_or_else(|| fail("a string"))?);
    } else {
        let n = item.as_integer().ok_or_else(|| fail("an integer"))?;
        flag.push(n.to_string());
    }
    Ok(Some(flag))
}
