use crate::{Result, cli::Model, source::Source};
use major_metal_core::{limits::*, ports::*, *};
use major_metal_metal::{MemoryProbe, Metal, open_mmap};
use major_metal_runtime::{self as rt, *};
use major_metal_text::Tokenizer;
use std::{sync::Arc, time::Instant};

/// Includes tokenizer construction and the bounded prompt workspace.
pub(crate) const HOST_BASE: u64 = 512 * MIB;
const HOST_LANE: u64 = 32 * MIB;
pub struct App {
    pub device: AppleSiliconDevice,
    pub gpu: Arc<Metal>,
    pub reserved: Reservations,
    pub weights: Weights,
    pub tokenizer: Tokenizer,
    pub config: KvCacheConfig,
    pub budget: MemoryBudget,
    pub load_ms: f64,
    pub sparse: SparseIndexConfig,
    cards: Option<PrefixCards>,
    pub mount: Option<SharedPrefixMount>,
}
impl App {
    pub fn load(args: &Model, lanes: u8) -> Result<Self> {
        Self::open(args, lanes, None, false)
    }
    pub fn open(
        args: &Model,
        lanes: u8,
        pool: Option<&mut crate::pool::Setup>,
        serve: bool,
    ) -> Result<Self> {
        let start = Instant::now();
        let config = args.config();
        let sparse = args.sparse.config()?;
        if pool.is_some() && config.kv_disk_spill {
            return Err("disk spill requires an unmounted context".into());
        }
        if !(1..=BATCH_LANES_MAX).contains(&lanes) {
            return Err("invalid lane count".into());
        }
        let device = MemoryProbe.probe_device()?;
        let file = open_mmap(&args.model).map_err(rt::Error::from)?;
        let prefix = args
            .ikv
            .as_ref()
            .map(open_mmap)
            .transpose()
            .map_err(rt::Error::from)?;
        let mut cfg = reservations(args, lanes, sparse, &device, &prefix, serve)?;
        let family = Source::family(file.as_slice())?;
        cfg.params_bytes.0 += device.rounded(converted_bytes(family))?.0;
        MemoryBudget::admit(&device, file.len_bytes(), family, &cfg, &SystemIds)?;
        let model = Source::parse(file.as_slice(), &args.model)?;
        // Validate the vocabulary before the pool builds an index from this model.
        let tokenizer = model.tokenizer()?;
        if let Some(setup) = pool {
            let fingerprint = || model.fingerprint(file.as_slice());
            setup.prepare(&device, model.manifest(), fingerprint)?;
            setup.reserve(&mut cfg, &device, args, lanes)?;
        }
        let budget = MemoryBudget::plan(&device, model.manifest(), &cfg)?;
        let gpu = Arc::new(Metal::new(budget.effective_wired_cap_bytes).map_err(rt::Error::from)?);
        let weights = model.bind(gpu.clone(), file.clone())?;
        let mount = prefix
            .map(|p| SharedPrefixMount::open(&weights, p, lanes, config))
            .transpose()?;
        let cards = if sparse.enabled {
            mount
                .as_ref()
                .map(|m| PrefixCards::build(&weights, &m.prefix, sparse))
                .transpose()?
        } else {
            None
        };
        assert!(budget.weights_bytes >= file.len_bytes());
        assert!(budget.prefill_chunk_tokens.0 > 0);
        Ok(Self {
            device,
            gpu,
            reserved: cfg,
            weights,
            sparse,
            cards,
            mount,
            tokenizer,
            config,
            budget,
            load_ms: start.elapsed().as_secs_f64() * 1e3,
        })
    }
    pub fn recheck(&self) -> bool {
        MemoryProbe.probe_device().is_ok_and(|d| {
            MemoryBudget::plan(&d, &self.weights.manifest, &self.reserved)
                .is_ok_and(|b| b.effective_wired_cap_bytes >= self.gpu.allocation_bytes())
        })
    }
    pub fn lane(&self) -> Result<Lane<'_>> {
        self.request_lane(true, None)
    }
    /// Pack and check must use the same resident cache policy as generation.
    pub fn resident_cache(&self, mounted: bool) -> Result<KvCache> {
        let mut kv = KvCache::new(&self.weights, self.config)?;
        if mounted && let Some(mount) = &self.mount {
            kv.attach(&self.weights, &mount.prefix)?;
        }
        if self.sparse.enabled {
            kv.enable_sparse(
                &self.weights,
                self.sparse,
                if mounted { self.cards.clone() } else { None },
            )?;
        }
        Ok(kv)
    }
    pub fn request_lane(&self, mounted: bool, active: Option<ActiveSet>) -> Result<Lane<'_>> {
        if !self.recheck() {
            return Err(rt::Error::Busy.into());
        }
        if let Some(set) = active {
            let mut cfg = self.config;
            cfg.max_context_tokens =
                Tokens((set.prefix_tokens().0 + cfg.max_context_tokens.0).min(CONTEXT_TOKENS_MAX));
            let kv = set.mount(&self.weights, cfg)?;
            return Ok(Lane::new(
                &self.weights,
                kv,
                self.budget.prefill_chunk_tokens,
            )?);
        }
        if self.config.kv_disk_spill {
            let file = major_metal_metal::spill_file().map_err(rt::Error::from)?;
            let kv = KvCache::with_spill(&self.weights, self.config, self.sparse, file)?;
            return Ok(Lane::new(
                &self.weights,
                kv,
                self.budget.prefill_chunk_tokens,
            )?);
        }
        let kv = self.resident_cache(mounted)?;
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

/// Shared memory that a family needs beside its mapped file.
pub(crate) fn converted_bytes(family: WeightFamily) -> Bytes {
    match family {
        WeightFamily::Trellis | WeightFamily::BlockQuant => Bytes(0),
        WeightFamily::Fv51 => Bytes(FV51_CONVERTED_BYTES),
    }
}

/// Keep installer projections and server admission on the same per-lane budget.
pub(crate) fn lane_reservations(kv: Bytes, lanes: u8, serve: bool) -> Result<Reservations> {
    if !(1..=BATCH_LANES_MAX).contains(&lanes) {
        return Err("invalid lane count".into());
    }
    let size = u64::from(lanes);
    let http = if serve {
        crate::admission::HOST_HTTP_BYTES
    } else {
        0
    };
    let cfg = Reservations {
        host_bytes: Bytes(HOST_BASE + size * HOST_LANE + http),
        params_bytes: Bytes(size * (INPUT_BYTES + UNIFORM_BYTES)),
        kv_and_index_bytes: Bytes(kv.0.checked_mul(size).ok_or(rt::Error::Limit)?),
        prefill_scratch_bytes: Bytes(size * ARENA_BYTES),
    };
    assert!(cfg.host_bytes.0 >= HOST_BASE);
    assert!(cfg.kv_and_index_bytes >= kv);
    Ok(cfg)
}

pub(crate) fn reservations(
    args: &Model,
    lanes: u8,
    sparse: SparseIndexConfig,
    device: &AppleSiliconDevice,
    prefix: &Option<Arc<dyn MappedFile>>,
    serve: bool,
) -> Result<Reservations> {
    let size = u64::from(lanes);
    let mapped = prefix.as_ref().map_or(Bytes(0), |f| f.len_bytes());
    let count = prefix
        .as_ref()
        .map(|f| ikv::Ikv::parse_header(f.as_slice(), mapped))
        .transpose()?
        .map_or(0, |p| p.header().n_tokens.0);
    let mut suffix = args.config();
    suffix.max_context_tokens = Tokens(args.context.checked_sub(count).ok_or(rt::Error::Context)?);
    if serve {
        suffix = args.config()
    }
    let kv = device.rounded(suffix.reservation()?)?;
    let mut cfg = lane_reservations(kv, lanes, serve)?;
    let (index, host) = sparse.reservations(device, Tokens(args.context), Tokens(count), lanes)?;
    cfg.host_bytes.0 += host.0;
    cfg.kv_and_index_bytes.0 = cfg
        .kv_and_index_bytes
        .0
        .checked_add(device.rounded(mapped)?.0)
        .and_then(|n| n.checked_add(index.0))
        .ok_or(rt::Error::Limit)?;
    if suffix.kv_disk_spill {
        cfg.kv_and_index_bytes.0 += size * spill_reservation(device, sparse)?.0;
        cfg.host_bytes.0 += size * (POOL_STAGING_RING_BYTES + 4 * MIB);
    }
    if serve && count > 0 && sparse.enabled {
        cfg.kv_and_index_bytes.0 += sparse
            .reservations(device, Tokens(count), Tokens(0), lanes)?
            .0
            .0;
    }
    assert!(cfg.kv_and_index_bytes >= mapped);
    assert!(size > 0);
    Ok(cfg)
}
