use crate::{Result, cli::Model};
use major_metal_core::{limits::*, ports::*, *};
use major_metal_metal::{MemoryProbe, Metal, open_mmap};
use major_metal_runtime::{self as rt, *};
use major_metal_text::Tokenizer;
use std::{sync::Arc, time::Instant};

/// Includes tokenizer construction and the bounded prompt workspace.
const HOST_BASE: u64 = 512 * MIB;
const HOST_LANE: u64 = 32 * MIB;
pub struct App {
    pub weights: Weights,
    pub tokenizer: Tokenizer,
    pub config: KvCacheConfig,
    pub budget: MemoryBudget,
    pub load_ms: f64,
    pub mount: Option<SharedPrefixMount>,
}
impl App {
    pub fn load(args: &Model, lanes: u8) -> Result<Self> {
        let start = Instant::now();
        let config = args.config();
        if !(1..=BATCH_LANES_MAX).contains(&lanes) {
            return Err("invalid lane count".into());
        }
        let device = MemoryProbe.probe_device()?;
        let file = open_mmap(&args.model).map_err(rt::Error::from)?;
        let size = u64::from(lanes);
        let prefix = args
            .ikv
            .as_ref()
            .map(open_mmap)
            .transpose()
            .map_err(rt::Error::from)?;
        let mapped = prefix.as_ref().map_or(Bytes(0), |f| f.len_bytes());
        let count = prefix
            .as_ref()
            .map(|f| ikv::Ikv::parse_header(f.as_slice(), mapped))
            .transpose()?
            .map_or(0, |p| p.header().n_tokens.0);
        let mut suffix = config;
        suffix.max_context_tokens =
            Tokens(args.context.checked_sub(count).ok_or(rt::Error::Context)?);
        let kv = device.rounded(suffix.reservation()?)?.0 * size;
        let charge = kv
            .checked_add(device.rounded(mapped)?.0)
            .ok_or(rt::Error::Limit)?;
        let cfg = Reservations {
            host_bytes: Bytes(HOST_BASE + size * HOST_LANE),
            params_bytes: Bytes(size * (INPUT_BYTES + UNIFORM_BYTES)),
            kv_and_index_bytes: Bytes(charge),
            prefill_scratch_bytes: Bytes(size * ARENA_BYTES),
        };
        MemoryBudget::admit(
            &device,
            file.len_bytes(),
            WeightFamily::Trellis,
            &cfg,
            &SystemIds,
        )?;
        let model = parse_named(
            file.as_slice(),
            args.model.to_str().ok_or("invalid model path")?,
        )?;
        let budget = MemoryBudget::plan(&device, &model.manifest, &cfg)?;
        let tokenizer = Tokenizer::from_gguf(&model.tokenizer)?;
        let gpu = Metal::new(budget.effective_wired_cap_bytes).map_err(rt::Error::from)?;
        let weights = Weights::bind(Arc::new(gpu), file.clone(), model)?;
        let mount = prefix
            .map(|p| SharedPrefixMount::open(&weights, p, lanes, config))
            .transpose()?;
        assert!(budget.weights_bytes >= file.len_bytes());
        assert!(budget.prefill_chunk_tokens.0 > 0);
        Ok(Self {
            weights,
            mount,
            tokenizer,
            config,
            budget,
            load_ms: start.elapsed().as_secs_f64() * 1e3,
        })
    }
    pub fn lane(&self) -> Result<Lane<'_>> {
        let mut kv = KvCache::new(&self.weights, self.config)?;
        if let Some(mount) = &self.mount {
            kv.attach(&self.weights, &mount.prefix)?;
        }
        Ok(Lane::new(
            &self.weights,
            kv,
            self.budget.prefill_chunk_tokens,
        )?)
    }
    pub fn stops(&self) -> [u32; 2] {
        let vocab = &self.tokenizer.vocab;
        [vocab.eos_token_id, vocab.eot_token_id]
    }
}
