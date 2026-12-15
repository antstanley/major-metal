#![allow(clippy::unwrap_used)]
use super::*;
use crate::cli::CliSubcommand::{Serve, ServePool};

fn configured(command: &str, toml: &str, extra: &[&str]) -> Result<Cli, Error> {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("test server.toml");
    std::fs::write(&file, toml).unwrap();
    let mut args = vec![
        "mm".into(),
        command.into(),
        "--config".into(),
        file.into_os_string(),
    ];
    args.extend(extra.iter().map(OsString::from));
    parse(args)
}

#[test]
fn paths_follow_the_file_and_flags_keep_their_defaults() {
    let settings = r#"
        model = "models/my weights.gguf"
        ikv = "/absolute/notes.ikv"
        kv4 = false
        lanes = 2
        bind = "[::1]:9000"
    "#;
    let Serve { model, network } = configured("serve", settings, &[]).unwrap().command else {
        panic!("expected serve")
    };
    let file = network.config.unwrap();
    assert_eq!(
        model.model,
        file.parent().unwrap().join("models/my weights.gguf")
    );
    assert_eq!(model.ikv.unwrap(), Path::new("/absolute/notes.ikv"));
    assert!(!model.kv4);
    assert_eq!(model.context, 1024);
    assert_eq!(network.lanes, 2);
    assert_eq!(network.bind.to_string(), "[::1]:9000");
}

#[test]
fn flags_override_file_values_and_cache_mode() {
    let settings = "model='file.gguf'\ncontext=2048\nkv4=true\nlanes=2\nbind='127.0.0.1:9876'";
    let extra = ["-m", "cli.gguf", "-c", "512", "--kv8", "--bind=127.0.0.1:0"];
    let Serve { model, network } = configured("serve", settings, &extra).unwrap().command else {
        panic!("expected serve")
    };
    assert_eq!(model.model, Path::new("cli.gguf"));
    assert_eq!(model.context, 512);
    assert!(model.kv8);
    assert!(!model.kv4);
    assert_eq!(network.lanes, 2);
    assert_eq!(network.bind.port(), 0);
}

#[test]
fn pool_and_sparse_requirements_can_span_both_inputs() {
    let settings = r#"
        model = "x.gguf"
        ikv_dir = "chunks"
        router_index = "router.idx"
        preload_chunks = true
        sparse = true
        sparse_leaders = "cross_pass_4"
        ivf_clusters = 16
    "#;
    let extra = ["--ivf-nprobe", "2", "--top-chunks", "3"];
    let ServePool {
        model,
        network,
        pool,
    } = configured("serve-pool", settings, &extra).unwrap().command
    else {
        panic!("expected serve-pool")
    };
    let file = network.config.unwrap();
    assert_eq!(pool.ikv_dir, file.with_file_name("chunks"));
    assert_eq!(pool.router_index, file.with_file_name("router.idx"));
    assert!(pool.preload_chunks);
    assert_eq!(pool.top_chunks, 3);
    assert!(model.sparse.sparse);
    assert_eq!(model.sparse.config().unwrap().ivf_nprobe, Some(2));
    assert!(configured("serve-pool", settings, &[]).is_err());
    assert!(configured("serve-pool", "model='x'", &[]).is_err());
}

#[test]
fn reject_bad_types_conflicts_and_unknown_keys() {
    for setting in [
        "context=0",
        "lanes=17",
        "lanes='2'",
        "kv4=1",
        "kv8=true\nkv4=true",
        "sparse_leaders='bad'",
        "bind='invalid'",
        "ikv=''",
        "modle='x'",
        "config='other.toml'",
        "allow_remote=true",
        "router_index='file'",
        "lanes=1\nlanes=2",
        "[model]",
        "context = ",
    ] {
        let toml = format!("model='x'\n{setting}");
        assert!(configured("serve", &toml, &[]).is_err(), "{setting}");
    }
    assert!(configured("serve", "lanes=2", &[]).is_err());
    assert!(configured("run", "model='x'", &["-m", "x"]).is_err());
}

#[test]
fn size_limit_is_inclusive() {
    let mut text = "model='x'\n#".to_string();
    text.push_str(&"a".repeat(usize::try_from(CONFIG_BYTES_MAX).unwrap() - text.len()));
    assert!(configured("serve", &text, &[]).is_ok());
    text.push('a');
    let err = configured("serve", &text, &[]).err().unwrap();
    assert!(err.to_string().contains("64 KiB"));
}
