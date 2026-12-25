use crate::{limits::*, *};

/// Device ceilings in bytes. A zero wired override defers to Metal.
#[derive(Clone, Debug)]
pub struct AppleSiliconDevice {
    pub id: DeviceId,
    pub name: String,
    pub unified_memory_bytes: Bytes,
    pub recommended_working_set_bytes: Bytes,
    pub wired_limit_override_bytes: Bytes,
    pub max_threadgroup_memory_bytes: Bytes,
    pub supports_metal4: bool,
    pub page_size_bytes: u32,
}
/// Workload reservations. Independently allocated regions must be rounded separately.
#[derive(Debug, Default, Clone, Copy)]
pub struct Reservations {
    pub host_bytes: Bytes,
    pub params_bytes: Bytes,
    pub kv_and_index_bytes: Bytes,
    pub prefill_scratch_bytes: Bytes,
}
/// Admission outcome. A suggestion is given only if raising the cap can actually help.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetError {
    InvalidDevice,
    Overflow,
    PhysicalLimit,
    ExceedsWiredCap {
        required_bytes: Bytes,
        cap_bytes: Bytes,
        suggested_wired_limit_mb: Option<u64>,
    },
}
impl std::fmt::Display for BudgetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "memory admission failed: {self:?}")
    }
}
impl std::error::Error for BudgetError {}
/// Immutable snapshot. Recompute when reservations change, before allocating.
#[derive(Debug, Clone)]
pub struct MemoryBudget {
    pub id: BudgetId,
    pub device_id: DeviceId,
    pub effective_wired_cap_bytes: Bytes,
    pub weights_bytes: Bytes,
    pub params_bytes: Bytes,
    pub kv_and_index_bytes: Bytes,
    pub prefill_scratch_bytes: Bytes,
    pub headroom_bytes: Bytes,
    pub prefill_chunk_tokens: Tokens,
}
impl AppleSiliconDevice {
    /// Page-round one independently resident allocation.
    pub fn rounded(&self, bytes: Bytes) -> Result<Bytes, BudgetError> {
        let page = u64::from(self.page_size_bytes);
        if !matches!(page, 4096 | 16384) {
            return Err(BudgetError::InvalidDevice);
        }
        let n = bytes
            .0
            .checked_next_multiple_of(page)
            .ok_or(BudgetError::Overflow)?;
        assert!(n >= bytes.0);
        assert!(n - bytes.0 < page);
        Ok(Bytes(n))
    }
    fn caps(&self, host: Bytes) -> Result<(u64, u64), BudgetError> {
        let recommended = self.recommended_working_set_bytes.0;
        let wired = self.wired_limit_override_bytes.0;
        let physical = self.unified_memory_bytes.0;
        if self.name.trim().is_empty()
            || recommended == 0
            || physical == 0
            || self.max_threadgroup_memory_bytes.0 == 0
        {
            return Err(BudgetError::InvalidDevice);
        }
        let base = if wired == 0 { recommended } else { wired };
        let gpu = base
            .checked_sub(MEM_METAL_RUNTIME_RESERVE_BYTES)
            .ok_or(BudgetError::InvalidDevice)?;
        let remaining = physical
            .checked_sub(MEM_OS_RESERVE_BYTES_MIN + MEM_METAL_RUNTIME_RESERVE_BYTES)
            .and_then(|n| n.checked_sub(host.0))
            .ok_or(BudgetError::PhysicalLimit)?;
        assert!(gpu < base);
        assert!(remaining < physical);
        Ok((gpu.min(remaining), remaining))
    }
}
impl MemoryBudget {
    /// Compute both ceilings with exactly one charge per physical allocation.
    pub fn plan(
        device: &AppleSiliconDevice,
        manifest: &ModelManifest,
        cfg: &Reservations,
    ) -> Result<Self, BudgetError> {
        Self::admit(
            device,
            manifest.file_size_bytes,
            manifest.weight_family,
            cfg,
            &SystemIds,
        )
    }
    /// Admission usable before materializing model metadata or during lane growth.
    pub fn admit(
        d: &AppleSiliconDevice,
        file: Bytes,
        family: WeightFamily,
        cfg: &Reservations,
        source: &impl IdSource,
    ) -> Result<Self, BudgetError> {
        let (cap, physical) = d.caps(cfg.host_bytes)?;
        let weights = d.rounded(file)?;
        let params = d.rounded(cfg.params_bytes)?;
        let kv = d.rounded(cfg.kv_and_index_bytes)?;
        let scratch = d.rounded(cfg.prefill_scratch_bytes)?;
        let required = [weights, params, kv, scratch]
            .iter()
            .try_fold(0u64, |n, b| n.checked_add(b.0))
            .ok_or(BudgetError::Overflow)?;
        if required > cap {
            let suggestion = if required <= physical {
                Some(
                    required
                        .checked_add(MEM_METAL_RUNTIME_RESERVE_BYTES)
                        .ok_or(BudgetError::Overflow)?
                        .div_ceil(MIB),
                )
            } else {
                None
            };
            return Err(BudgetError::ExceedsWiredCap {
                required_bytes: Bytes(required),
                cap_bytes: Bytes(cap),
                suggested_wired_limit_mb: suggestion,
            });
        }
        let base = if cap <= 6 * GIB {
            32
        } else if cap <= 12 * GIB {
            64
        } else if cap <= 32 * GIB {
            256
        } else {
            512
        };
        let chunk = match family {
            WeightFamily::Trellis | WeightFamily::Fv51 => base,
            WeightFamily::BlockQuant => 2 * base,
        };
        assert!(required <= physical);
        assert!(required <= cap);
        Ok(Self {
            id: BudgetId::generate(source),
            device_id: d.id,
            effective_wired_cap_bytes: Bytes(cap),
            weights_bytes: weights,
            params_bytes: params,
            kv_and_index_bytes: kv,
            prefill_scratch_bytes: scratch,
            headroom_bytes: Bytes(cap - required),
            prefill_chunk_tokens: Tokens(chunk),
        })
    }
}
