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
    io::{Read, Write},
    path::PathBuf,
    sync::Arc,
};
pub struct Setup {
    config: ChunkPoolConfig,
    options: Pool,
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
        Ok(Self { config, options })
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
        let irx = if self.options.build_index.is_some() {
            irx::IRX_BYTES_MAX
        } else {
            self.options.router_index.metadata()?.len()
        };
        if irx > irx::IRX_BYTES_MAX {
            return Err("index size exceeds limit".into());
        }
        // Bound in-memory tables, posting workspaces and cold transfer copies.
        let bytes = host.0
            + irx * 12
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
        let source = app.weights.fingerprint();
        if let Some(dir) = &self.options.build_index {
            build(&self.options, dir, source)?;
        }
        let p = &self.options.router_index;
        let len = p.metadata()?.len();
        if len > irx::IRX_BYTES_MAX {
            return Err("router index too large".into());
        }
        let mut bytes = Vec::with_capacity(usize::try_from(len)?);
        std::fs::File::open(p)?.take(len).read_to_end(&mut bytes)?;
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
        let layout = ikv::Ikv::verify(view.as_slice(), &source)?;
        chunks.push(Chunk {
            label: layout.header().label.clone(),
            file: file.into(),
            digest: ikv::digest(view.as_slice()),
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
