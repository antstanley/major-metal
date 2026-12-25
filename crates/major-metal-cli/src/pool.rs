use crate::{
    App, Result,
    cli::{Model, Pool, Prompt},
};
use major_metal_core::{limits::*, *};
use major_metal_metal::{ApfsStore, open_mmap};
use major_metal_runtime::{
    self as rt,
    irx::{self, Chunk, Note},
    *,
};
use std::{
    fs::File,
    io::{Read, Write},
    path::PathBuf,
    sync::Arc,
};
// Includes the encoded bytes, decoded tables and a single posting-scoring workspace.
const INDEX_WORKSPACE_FACTOR: u64 = 12;
pub struct Setup {
    config: ChunkPoolConfig,
    options: Pool,
    index: Option<(File, u64)>,
    source: Option<[u8; 32]>,
}
impl Setup {
    pub fn new(options: Pool, model: &Model) -> Result<Self> {
        if model.ikv.is_some() {
            return Err("pool and single-prefix mounts conflict".into());
        }
        let config = ChunkPoolConfig {
            ikv_dir: options.ikv_dir.to_str().ok_or("invalid path")?.into(),
            router_index_path: options.router_index.to_str().ok_or("invalid path")?.into(),
            anchor_chunk_label: options.anchor_chunk_label.clone(),
            top_chunks: options.top_chunks,
            max_active_tokens: Tokens(options.max_active_tokens.unwrap_or(model.context)),
            ram_budget_bytes: Bytes(
                options
                    .ram_budget_gib
                    .checked_mul(GIB)
                    .ok_or("RAM budget overflow")?,
            ),
            paged_slab_enabled: true,
            slab_pages: Pages(options.slab_pages),
            far_v_u3: options.far_v_u3,
            preload_chunks: options.preload_chunks,
        };
        config.validate(model.config().kv_mode, model.sparse.config()?)?;
        Ok(Self {
            config,
            options,
            index: None,
            source: None,
        })
    }
    pub fn prepare(
        &mut self,
        device: &AppleSiliconDevice,
        manifest: &ModelManifest,
        fingerprint: impl FnOnce() -> [u8; 32],
    ) -> Result<()> {
        if let Some(dir) = &self.options.build_index {
            // The builder is gone before the GPU, cache and HTTP listener are created.
            MemoryBudget::plan(device, manifest, &build_reservations())?;
            let source = fingerprint();
            self.source = Some(source);
            build(&self.options, dir, source)?;
        }
        let file = File::open(&self.options.router_index)?;
        let meta = file.metadata()?;
        if !meta.is_file() || meta.len() > irx::IRX_BYTES_MAX {
            return Err("invalid router index size or file type".into());
        }
        self.index = Some((file, meta.len()));
        assert!(self.index.is_some());
        assert!(meta.len() <= irx::IRX_BYTES_MAX);
        Ok(())
    }
    pub fn reserve(
        &self,
        r: &mut Reservations,
        d: &AppleSiliconDevice,
        m: &Model,
        lanes: u8,
    ) -> Result<()> {
        let cfg = &self.config;
        let mode = m.config().kv_mode;
        let n = u64::from(lanes);
        let active = cfg.max_active_tokens;
        let (cards, host) = m
            .sparse
            .config()?
            .reservations(d, active, Tokens(0), lanes)?;
        let stride = 128 * mode.row_bytes();
        let direct = if cfg.preload_chunks {
            active.0 * stride
        } else {
            4
        };
        let extra = slab_reservation(d, cfg, mode)?.0
            + d.rounded(Bytes(direct))?.0
            + d.rounded(Bytes(active.0.min(1024) * stride * 5))?.0;
        r.kv_and_index_bytes.0 += n * extra + cards.0;
        let (_, irx) = self.index.as_ref().ok_or("router index not prepared")?;
        // Bound in-memory tables, posting workspaces and cold transfer copies.
        let bytes = host.0
            + irx * INDEX_WORKSPACE_FACTOR
            + n * (POOL_STAGING_RING_BYTES + active.0.min(1024) * stride * 5 + 16 * MIB);
        r.host_bytes.0 = cfg
            .ram_budget_bytes
            .0
            .checked_add(r.host_bytes.0 + bytes)
            .ok_or("host budget overflow")?;
        assert!(r.host_bytes >= cfg.ram_budget_bytes);
        assert!(r.kv_and_index_bytes.0 >= n * extra);
        Ok(())
    }
    pub fn open(self, app: &App) -> Result<Arc<CartridgePool>> {
        let source = self.source.unwrap_or_else(|| app.weights.fingerprint());
        let (mut file, len) = self.index.ok_or("router index not prepared")?;
        let mut bytes = vec![0; usize::try_from(len)?];
        file.read_exact(&mut bytes)?;
        if file.read(&mut [0])? != 0 {
            return Err("router index changed during admission".into());
        }
        let router = Router::load(&bytes)?;
        let store = ApfsStore(self.options.ikv_dir);
        Ok(CartridgePool::new(
            self.config,
            router,
            Arc::new(store),
            source,
            app.config.kv_mode,
            app.sparse,
        )?)
    }
}
fn build_reservations() -> Reservations {
    Reservations {
        host_bytes: Bytes(crate::load::HOST_BASE + INDEX_WORKSPACE_FACTOR * irx::IRX_BYTES_MAX),
        ..Default::default()
    }
}
fn build(opts: &Pool, dir: &std::path::Path, source: [u8; 32]) -> Result<()> {
    if opts.router_index.try_exists()? {
        return Err("index already exists".into());
    }
    let mut paths = Vec::<PathBuf>::new();
    for (n, entry) in std::fs::read_dir(&opts.ikv_dir)?
        .take(irx::CHUNKS_MAX + 1)
        .enumerate()
    {
        if n == irx::CHUNKS_MAX {
            return Err("too many directory entries for the index".into());
        }
        let path = entry?.path();
        if path.extension().is_some_and(|x| x == "ikv") {
            paths.push(path)
        }
    }
    paths.sort();
    let mut chunks = Vec::new();
    let mut notes = Vec::new();
    let mut files = Vec::new();
    for (i, path) in paths.iter().enumerate() {
        let file = path
            .file_name()
            .and_then(|p| p.to_str())
            .ok_or("invalid filename")?;
        let view = open_mmap(path).map_err(rt::Error::from)?;
        let (layout, digest) = ikv::Ikv::verify_with_digest(view.as_slice(), &source)?;
        chunks.push(Chunk {
            label: layout.header().label.clone(),
            file: file.into(),
            digest,
        });
        let p = dir.join(file).with_extension("md");
        let filename = p
            .file_name()
            .and_then(|p| p.to_str())
            .ok_or("invalid filename")?
            .into();
        notes.push(Note {
            filename,
            chunk: u32::try_from(i)?,
        });
        files.push(p);
    }
    let mut builder = IndexBuilder::new(chunks, notes)?;
    for (i, file) in files.into_iter().enumerate() {
        let body = Prompt {
            prompt: None,
            file: Some(file),
        }
        .read(None)?;
        builder.add(u32::try_from(i)?, &body)?;
    }
    let bytes = builder.finish("local")?;
    let dir = opts
        .router_index
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    temp.write_all(&bytes)?;
    temp.as_file().sync_all()?;
    temp.persist_noclobber(&opts.router_index)?;
    Ok(())
}

#[test]
fn index_build_and_serving_have_separate_memory_peaks() {
    use crate::cli::{Cli, CliSubcommand};
    use clap::Parser;
    let device = AppleSiliconDevice {
        id: DeviceId::generate(&SystemIds),
        name: "Apple M2".into(),
        unified_memory_bytes: Bytes(8 * GIB),
        recommended_working_set_bytes: Bytes(16 * GIB / 3),
        wired_limit_override_bytes: Bytes(0),
        max_threadgroup_memory_bytes: Bytes(32768),
        supports_metal4: false,
        page_size_bytes: 16384,
    };
    let args = [
        "mm",
        "serve-pool",
        "-m",
        "model",
        "-c",
        "256",
        "--kv4",
        "--sparse",
        "--max-active-tokens",
        "1024",
        "--slab-pages",
        "64",
        "--ram-budget-gib",
        "0",
        "--build-index",
        "notes",
        "--ikv-dir",
        "chunks",
        "--router-index",
        "router.idx",
    ];
    let CliSubcommand::ServePool { model, pool, .. } = Cli::parse_from(args).command else {
        panic!("unexpected subcommand")
    };
    let admit = |cfg: &Reservations| {
        MemoryBudget::admit(
            &device,
            Bytes(5_009_281_472),
            WeightFamily::Trellis,
            cfg,
            &SystemIds,
        )
    };
    let sparse = model.sparse.config().unwrap();
    let base = crate::load::reservations(&model, 1, sparse, &device, &None, true).unwrap();
    let mut setup = Setup::new(pool, &model).unwrap();
    assert!(admit(&build_reservations()).is_ok());
    for size in [4096, irx::IRX_BYTES_MAX] {
        setup.index = Some((tempfile::tempfile().unwrap(), size));
        let mut cfg = base;
        setup.reserve(&mut cfg, &device, &model, 1).unwrap();
        assert_eq!(admit(&cfg).is_ok(), size == 4096);
    }
}
