use crate::{
    kv_cache::{B, allocate, region},
    *,
};
use major_metal_core::{limits::*, ports::*, *};
use major_metal_format::{Error as FileError, ikv::*};
use std::{
    io::{Seek, Write},
    sync::Arc,
};

/// A mount pins one immutable verified instance, independent of the pathname.
pub struct SharedPrefixMount {
    pub id: PrefixId,
    pub cartridge_id: CartridgeId,
    pub prefix_tokens: Tokens,
    pub prefix_vram_bytes: Bytes,
    pub shared_lanes_count: u8,
    pub prefix: SharedPrefix,
}
impl SharedPrefixMount {
    pub fn open(
        model: &Weights,
        file: Arc<dyn MappedFile>,
        lanes: u8,
        config: KvCacheConfig,
    ) -> Result<Self> {
        config.validate()?;
        if !(1..=BATCH_LANES_MAX).contains(&lanes) || config.kv_disk_spill {
            return Err(Error::InvalidConfig);
        }
        let data = file.as_slice();
        let bytes = file.len_bytes();
        if bytes.0 != data.len() as u64 {
            return Err(Error::Corrupt);
        }
        let layout = Ikv::verify(data, &model.fingerprint())?;
        let h = layout.header();
        if h.kv_mode != config.kv_mode || h.n_tokens >= config.max_context_tokens {
            return Err(Error::InvalidConfig);
        }
        let [(_, f, flen), (_, s, slen), (_, c, clen), _] = layout.sections();
        let history = Arc::from(&data[c.range(Bytes(clen), bytes)?]);
        let buffer = match model.gpu.wrap_mmap_tensors(file.clone(), &[f.0, s.0, c.0]) {
            Ok(handle) => B {
                handle,
                offset_bytes: Bytes(0),
                extent_bytes: bytes,
            },
            Err(BackendError::Mapping) => {
                // Do not expose the copy handle: only immutable views survive this upload.
                let copy = allocate(model, bytes.0)?;
                model.gpu.write_shared(&copy.handle, Bytes(0), data)?;
                copy
            }
            Err(e) => return Err(e.into()),
        };
        let full = region(&buffer, f.0, flen)?;
        let swa = if slen > 0 {
            region(&buffer, s.0, slen)?
        } else {
            full.clone()
        };
        let prefix = SharedPrefix {
            full,
            swa,
            count: h.n_tokens.0,
            tail: h.swa_len.0,
            history,
            mode: h.kv_mode,
            owner: model.manifest.id,
        };
        assert!(prefix.count >= prefix.tail);
        assert_eq!(bytes, layout.file_size());
        Ok(Self {
            id: PrefixId::generate(&SystemIds),
            cartridge_id: h.id,
            prefix_tokens: h.n_tokens,
            prefix_vram_bytes: bytes,
            shared_lanes_count: lanes,
            prefix,
        })
    }
}
impl KvCache {
    /// Restore the three delayed convolution inputs relative to the stripped length.
    pub fn attach(&mut self, model: &Weights, p: &SharedPrefix) -> Result<()> {
        if self.owner != model.manifest.id {
            return Err(Error::Provenance);
        }
        if self.config.kv_disk_spill
            || !self.is_empty()
            || self.sparse.is_some()
            || p.mode != self.config.kv_mode
            || model.manifest.id != p.owner
            || p.count >= self.config.max_context_tokens.0
        {
            return Err(Error::InvalidConfig);
        }
        let frame = usize::try_from(CONV_FRAME_BYTES)?;
        if p.history.len() != 3 * frame {
            return Err(Error::Corrupt);
        }
        for (i, data) in p.history.chunks_exact(frame).enumerate() {
            let index = (p.count + 1 + u64::try_from(i)?) % 4;
            model
                .gpu
                .write_shared(&self.conv.handle, Bytes(index * CONV_FRAME_BYTES), data)?;
        }
        self.prefix = Some(p.clone());
        assert!(self.tokens.is_empty());
        assert_eq!(self.len(), p.count);
        Ok(())
    }
    /// Serialize a fully materialized suffix, including the actual chronological SWA tail.
    pub fn pack(
        &self,
        model: &Weights,
        strip: u32,
        label: &str,
        output: &mut (impl Write + Seek),
    ) -> Result<()> {
        if self.owner != model.manifest.id {
            return Err(Error::Provenance);
        }
        if self.config.kv_disk_spill || self.prefix.is_some() || u64::from(strip) >= self.len() {
            return Err(Error::Context);
        }
        let count = self.len() - u64::from(strip);
        let tail = count.min(KV_SWA_WINDOW_TOKENS);
        let layout = Ikv::new(
            self.config.kv_mode,
            Tokens(count),
            Tokens(tail),
            strip,
            label,
            model.fingerprint(),
        )?;
        let row = self.config.kv_mode.row_bytes() * 16;
        let tokens: Vec<u8> = self.tokens[usize::try_from(strip)?..]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        layout.write(output, |section, at, out| {
            if section == Section::Tokens {
                let r = Bytes(at)
                    .range(Bytes(out.len() as u64), Bytes(tokens.len() as u64))
                    .map_err(|_| FileError::Geometry)?;
                out.copy_from_slice(&tokens[r]);
                return Ok(());
            }
            let (src, start, period) = match section {
                Section::Full => (
                    &self.full,
                    u64::from(strip) * 8 * row,
                    self.full.extent_bytes.0,
                ),
                Section::Swa => (
                    &self.swa,
                    (self.len() - tail) * 40 * row,
                    self.swa.extent_bytes.0,
                ),
                Section::Convolution => {
                    (&self.conv, (self.len() + 1) * CONV_FRAME_BYTES, CONV_BYTES)
                }
                Section::Tokens => return Err(FileError::Type),
            };
            let offset = (start + at) % period;
            let split = usize::try_from((period - offset).min(out.len() as u64))?;
            let (first, second) = out.split_at_mut(split);
            model
                .gpu
                .read_shared(&src.handle, Bytes(offset), first)
                .map_err(|_| FileError::Io)?;
            if !second.is_empty() {
                model
                    .gpu
                    .read_shared(&src.handle, Bytes(0), second)
                    .map_err(|_| FileError::Io)?;
            }
            assert!(split <= out.len());
            assert!(offset < period);
            Ok(())
        })?;
        Ok(())
    }
}
