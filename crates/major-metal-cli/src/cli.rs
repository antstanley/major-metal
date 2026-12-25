use crate::Result;
use clap::{Args, Parser, Subcommand};
use major_metal_core::{limits::*, *};
use major_metal_runtime::{KvCacheConfig, SamplingParams};
use major_metal_text::Effort;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "major-metal",
    version,
    about = "Local Inkling inference for Apple Silicon"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: CliSubcommand,
}
#[derive(Subcommand)]
pub enum CliSubcommand {
    /// Choose a model for this Mac and create a server config.
    Init {
        /// Write settings here instead of ~/.config/major-metal/config.toml.
        #[arg(long, value_name = "FILE")]
        config: Option<PathBuf>,
    },
    /// Check GitHub Releases and update the major-metal binary.
    #[command(visible_alias = "upgrade")]
    Update {
        /// Check for a newer release without downloading or installing it.
        #[arg(long, conflicts_with = "yes")]
        check: bool,
        /// Skip the confirmation prompt and install if a newer release exists.
        #[arg(short = 'y', long, conflicts_with = "check")]
        yes: bool,
    },
    /// Serve the versioned completion APIs and diagnostics.
    #[command(
        override_usage = "major-metal serve [OPTIONS]",
        after_help = "With no --model or --config, serve reads ./server.toml or\n\
                      ~/.config/major-metal/config.toml."
    )]
    Serve {
        #[command(flatten)]
        model: Model,
        #[command(flatten)]
        network: Network,
    },
    /// Serve routed IKV1 cartridges with a paged prefix.
    #[command(
        override_usage = "major-metal serve-pool [OPTIONS]",
        after_help = "Supply model, ikv_dir and router_index in --config or on the command line."
    )]
    ServePool {
        #[command(flatten)]
        model: Model,
        #[command(flatten)]
        network: Network,
        #[command(flatten)]
        pool: Pool,
    },
    /// Generate a text continuation or a chat answer with --effort.
    Run {
        #[command(flatten)]
        model: Model,
        #[command(flatten)]
        prompt: Prompt,
        #[command(flatten)]
        sample: Sample,
        #[arg(long)]
        effort: Option<Effort>,
    },
    /// Keep the context between input lines. Type /exit to leave.
    Chat {
        #[command(flatten)]
        model: Model,
        #[command(flatten)]
        sample: Sample,
        #[arg(long)]
        system: Option<String>,
        #[arg(long)]
        hide_thinking: bool,
        /// Reasoning effort. The default is medium for Neutrino-2 and high for other models.
        #[arg(long)]
        effort: Option<Effort>,
    },
    /// Measure cold load, prefill and decode with one or more lanes.
    Bench {
        #[command(flatten)]
        model: Model,
        #[command(flatten)]
        prompt: Prompt,
        #[arg(short='n',long,default_value_t=16,value_parser=count())]
        max_tokens: u64,
        #[arg(long,default_value_t=1,value_parser=lanes())]
        lanes: u8,
        #[arg(long)]
        json: bool,
    },
    /// Compile a verified cartridge. Leading BOS tokens are added before prefill.
    Pack {
        #[command(flatten)]
        model: Model,
        #[arg(short, long)]
        file: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long,default_value_t=IKV_BOS_STRIP_DEFAULT,
            value_parser=clap::value_parser!(u32).range(0..=i64::from(IKV_BOS_STRIP_MAX)))]
        bos_strip: u32,
        #[arg(long)]
        label: Option<String>,
    },
    /// Compare teacher-forced logits to the model family's reference dump.
    Check {
        #[command(flatten)]
        model: Model,
        #[arg(long = "ref")]
        reference: PathBuf,
        #[arg(long, default_value_t = 0.01)]
        max_kl: f64,
    },
}
#[derive(Args)]
pub struct Network {
    /// Read TOML server settings. Command-line options take precedence.
    #[arg(long, value_name = "FILE")]
    pub config: Option<PathBuf>,
    #[arg(long, default_value = "127.0.0.1:8080")]
    pub bind: std::net::SocketAddr,
    /// Allow a non-loopback bind on this unauthenticated server. Command line only.
    #[arg(long)]
    pub allow_remote: bool,
    #[arg(long,default_value_t=1,value_parser=lanes())]
    pub lanes: u8,
    /// Enable HTTP/2 on --bind (ALPN h2 over TLS, and cleartext h2c on loopback or plain TCP).
    #[arg(long)]
    pub http2: bool,
    /// Enable HTTP/3 over QUIC/UDP on --bind alongside TCP. Requires TLS.
    #[arg(long)]
    pub http3: bool,
    /// PEM certificate chain for TLS 1.3 (HTTPS HTTP/1.1, HTTP/2, and HTTP/3).
    #[arg(
        long,
        value_name = "FILE",
        requires = "tls_key",
        conflicts_with = "tls_self_signed"
    )]
    pub tls_cert: Option<PathBuf>,
    /// PEM private key matching --tls-cert.
    #[arg(
        long,
        value_name = "FILE",
        requires = "tls_cert",
        conflicts_with = "tls_self_signed"
    )]
    pub tls_key: Option<PathBuf>,
    /// Generate an ephemeral self-signed TLS 1.3 certificate for loopback testing.
    #[arg(long, conflicts_with_all = ["tls_cert", "tls_key"])]
    pub tls_self_signed: bool,
}
#[derive(Args)]
pub struct Pool {
    #[arg(long)]
    pub ikv_dir: PathBuf,
    #[arg(long)]
    pub router_index: PathBuf,
    #[arg(long, default_value_t = 1)]
    pub ram_budget_gib: u64,
    #[arg(long, default_value_t = 256)]
    pub slab_pages: u32,
    #[arg(long)]
    pub far_v_u3: bool,
    #[arg(long)]
    pub preload_chunks: bool,
    #[arg(long)]
    pub anchor_chunk_label: Option<String>,
    #[arg(long, default_value_t = 2)]
    pub top_chunks: u32,
    #[arg(long)]
    pub max_active_tokens: Option<u64>,
    /// Build a fresh router index using one matching .md per .ikv basename.
    #[arg(long)]
    pub build_index: Option<PathBuf>,
}
pub fn count() -> clap::builder::RangedU64ValueParser {
    clap::value_parser!(u64).range(1..=GENERATE_MAX_TOKENS_CAP)
}
pub fn lanes() -> clap::builder::RangedI64ValueParser<u8> {
    clap::value_parser!(u8).range(1..=i64::from(BATCH_LANES_MAX))
}
#[derive(Args)]
pub struct Model {
    #[arg(short, long)]
    pub model: PathBuf,
    #[arg(short='c',long,default_value_t=1024,
 value_parser=clap::value_parser!(u64).range(1..=CONTEXT_TOKENS_MAX))]
    pub context: u64,
    #[arg(long, conflicts_with = "kv8")]
    pub kv4: bool,
    #[arg(long)]
    pub kv8: bool,
    /// Spill complete FP16 pages to an uncached anonymous file per sparse lane.
    #[arg(long, requires = "sparse", conflicts_with_all = ["kv4","kv8","ikv"])]
    pub kv_disk_spill: bool,
    /// Mount one immutable cartridge under the same model and KV format.
    #[arg(long)]
    pub ikv: Option<PathBuf>,
    #[command(flatten)]
    pub sparse: SparseOptions,
}
#[derive(Args)]
pub struct SparseOptions {
    #[arg(long)]
    pub sparse: bool,
    #[arg(long,default_value="8",value_parser=["8","4","cross_pass_4"])]
    sparse_leaders: String,
    #[arg(long,default_value_t=SPARSE_TOP_K_PAGES_DEFAULT)]
    top_k_pages: u32,
    #[arg(long)]
    centroids: bool,
    #[arg(long, requires = "ivf_nprobe")]
    ivf_clusters: Option<u32>,
    #[arg(long, requires = "ivf_clusters")]
    ivf_nprobe: Option<u32>,
}
impl SparseOptions {
    pub fn config(&self) -> Result<major_metal_runtime::SparseIndexConfig> {
        use major_metal_runtime::{SparseIndexConfig, SparseLeaderMode::*};
        let cfg = SparseIndexConfig {
            enabled: self.sparse,
            top_k_pages: self.top_k_pages,
            leader_mode: match self.sparse_leaders.as_str() {
                "8" => Full8,
                "4" => Basin4,
                "cross_pass_4" => CrossPass4,
                _ => return Err("unknown sparse leader schedule".into()),
            },
            use_centroids: self.centroids,
            ivf_clusters: self.ivf_clusters,
            ivf_nprobe: self.ivf_nprobe,
        };
        cfg.validate()?;
        if self.centroids && !self.sparse {
            return Err("centroids require sparse selection".into());
        }
        Ok(cfg)
    }
}
impl Model {
    pub fn config(&self) -> KvCacheConfig {
        let mode = if self.kv4 {
            KvMode::WhtKv4
        } else if self.kv8 {
            KvMode::Kv8
        } else {
            KvMode::Fp16
        };
        assert!(self.context > 0);
        assert!(!self.kv4 || !self.kv8);
        KvCacheConfig {
            kv_mode: mode,
            max_context_tokens: Tokens(self.context),
            kv_disk_spill: self.kv_disk_spill,
        }
    }
}
#[derive(Args)]
pub struct Prompt {
    #[arg(short, long, conflicts_with = "file")]
    pub prompt: Option<String>,
    #[arg(short, long)]
    pub file: Option<PathBuf>,
}
impl Prompt {
    pub fn read(self, default: Option<&str>) -> Result<String> {
        use std::io::Read;
        let input = if let Some(path) = self.file {
            let f = std::fs::File::open(path)?;
            if f.metadata()?.len() > CLI_PROMPT_FILE_BYTES_MAX {
                return Err("prompt file too large".into());
            }
            let mut s = String::new();
            f.take(CLI_PROMPT_FILE_BYTES_MAX + 1)
                .read_to_string(&mut s)?;
            s
        } else {
            self.prompt
                .or_else(|| default.map(String::from))
                .ok_or("pass -p or -f")?
        };
        if input.is_empty() || input.len() as u64 > CLI_PROMPT_FILE_BYTES_MAX {
            return Err("empty or oversized prompt".into());
        }
        assert!(!input.is_empty());
        assert!(input.is_char_boundary(input.len()));
        Ok(input)
    }
}
#[derive(Args)]
pub struct Sample {
    #[arg(short='n',long,default_value_t=128,value_parser=count())]
    pub max_tokens: u64,
    #[arg(long, conflicts_with = "temp")]
    greedy: bool,
    #[arg(long)]
    temp: Option<f32>,
    #[arg(long, default_value_t = 1.)]
    top_p: f32,
    #[arg(long, default_value_t = 0)]
    top_k: u32,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, default_value_t = 0.)]
    loopcd: f32,
}
impl Sample {
    pub fn params(&self) -> Result<SamplingParams> {
        let p = SamplingParams {
            temperature: if self.greedy {
                0.
            } else {
                self.temp.unwrap_or(1.)
            },
            top_p: self.top_p,
            top_k: self.top_k,
            seed: self.seed,
            loopcd_omega: self.loopcd,
        };
        p.validate()?;
        assert!(p.temperature >= 0.);
        assert!(p.top_p > 0.);
        Ok(p)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conflicts() {
        for pair in [
            ["--kv8", "--kv4"],
            ["--kv8", "--kv-disk-spill"],
            ["-c", "0"],
            ["--lanes", "17"],
            ["-n", "65537"],
            ["-f", "x"],
        ] {
            assert!(
                Cli::try_parse_from(
                    ["mm", "bench", "-m", "x", "-p", "text"]
                        .into_iter()
                        .chain(pair)
                )
                .is_err()
            );
        }
        assert!(Cli::try_parse_from(["mm", "run", "-m", "x", "-p", "hi", "--greedy"]).is_ok());
        assert!(Cli::try_parse_from(["mm", "update"]).is_ok());
        assert!(Cli::try_parse_from(["mm", "upgrade"]).is_ok());
        assert!(Cli::try_parse_from(["mm", "update", "--check"]).is_ok());
        assert!(Cli::try_parse_from(["mm", "upgrade", "--yes"]).is_ok());
        assert!(Cli::try_parse_from(["mm", "upgrade", "-y"]).is_ok());
        assert!(Cli::try_parse_from(["mm", "update", "--check", "--yes"]).is_err());
    }
}
