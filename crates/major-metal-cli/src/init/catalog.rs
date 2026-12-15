//! Pinned GGUF files and peak memory estimates for ordinary HTTP serving.
use crate::{Result, load};
use major_metal_core::{limits::*, ports::SystemMemoryProbe, *};
use major_metal_metal::MemoryProbe;
use major_metal_runtime::KvCacheConfig;

pub(super) struct Model {
    pub name: &'static str,
    pub file: &'static str,
    pub source: &'static str,
    pub sha256: &'static str,
    pub size: Bytes,
    family: WeightFamily,
}

// Smallest first, so a larger model is suggested only if the server can admit it.
pub(super) const MODELS: [Model; 3] = [
    Model {
        name: "Majorana-1S (1.5 bpw)",
        file: "Majorana-1-1.5bpw.gguf",
        source: "SyzygyResearch/Majorana-1-GGUF/resolve/02b7b792000daff55d82dafaa359967c0b7a7050",
        sha256: "cebef535f7b0c284e60382f1a06ff428f14b07737a0039826460eb1f505dd4d9",
        size: Bytes(5_009_281_472),
        family: WeightFamily::Trellis,
    },
    Model {
        name: "Majorana-1 (1.716 bpw)",
        file: "Majorana-1.gguf",
        source: "SyzygyResearch/Majorana-1-GGUF/resolve/2571fe62b846fa58c0d61df7ea818ecced2479bf",
        sha256: "8dd84ba41d4c79b6f022b61d35b27aed83d567324eeb1d096718cc6a3fac878e",
        size: Bytes(5_708_831_072),
        family: WeightFamily::Trellis,
    },
    Model {
        name: "Inkling 2 Mini (Q4_K_M)",
        file: "Inkling-2-Mini-Q4_K_M.gguf",
        source: concat!(
            "lmstudio-community/Inkling-2-Mini-GGUF/resolve/",
            "23c938b028945d4b0fa9f71fb603b5cd1a683e71"
        ),
        sha256: "dac3702abcb5684cbcb1fbd148d94b2d531283be974630ac61964d194db483de",
        size: Bytes(17_478_094_048),
        family: WeightFamily::BlockQuant,
    },
];

pub(super) struct Estimate {
    required: Bytes,
    limit: Option<Bytes>,
}

impl Estimate {
    pub fn fits(&self) -> Option<bool> {
        self.limit.map(|limit| self.required <= limit)
    }
}

fn estimate(
    model: &Model,
    cfg: &Reservations,
    device: Option<&AppleSiliconDevice>,
) -> Result<Estimate> {
    if let Some(d) = device {
        let (required, limit) =
            match MemoryBudget::admit(d, model.size, model.family, cfg, &SystemIds) {
                Ok(plan) => {
                    let cap = plan.effective_wired_cap_bytes;
                    (Bytes(cap.0 - plan.headroom_bytes.0), cap)
                }
                Err(BudgetError::ExceedsWiredCap {
                    required_bytes,
                    cap_bytes,
                    ..
                }) => (required_bytes, cap_bytes),
                Err(e) => return Err(e.into()),
            };
        return Ok(Estimate {
            required,
            limit: Some(limit),
        });
    }
    // Headless hosts can still prepare a config. Never claim a fit without a Metal probe.
    let required = [
        model.size,
        cfg.params_bytes,
        cfg.kv_and_index_bytes,
        cfg.prefill_scratch_bytes,
    ]
    .iter()
    .try_fold(0u64, |n, b| n.checked_add(b.0))
    .ok_or(BudgetError::Overflow)?;
    Ok(Estimate {
        required: Bytes(required),
        limit: None,
    })
}

fn gib(bytes: Bytes) -> f64 {
    bytes.0 as f64 / GIB as f64
}

fn estimates(
    cache: KvCacheConfig,
    lanes: u8,
    device: Option<&AppleSiliconDevice>,
) -> Result<Vec<Estimate>> {
    let mut kv = cache.reservation()?;
    if let Some(d) = device {
        kv = d.rounded(kv)?;
    }
    let cfg = load::lane_reservations(kv, lanes, true)?;
    MODELS
        .iter()
        .map(|model| estimate(model, &cfg, device))
        .collect()
}

pub(super) fn menu(cache: KvCacheConfig, lanes: u8) -> Result<Vec<Estimate>> {
    let device = MemoryProbe.probe_device().ok();
    let estimates = estimates(cache, lanes, device.as_ref())?;
    assert_eq!(estimates.len(), MODELS.len());
    let best = estimates.iter().rposition(|e| e.fits() == Some(true));
    if let Some(d) = &device {
        let limit = estimates
            .first()
            .and_then(|e| e.limit)
            .ok_or("missing budget")?;
        println!(
            "\n{} · {:.1} GiB unified memory · {:.2} GiB GPU budget",
            d.name,
            gib(d.unified_memory_bytes),
            gib(limit)
        );
    } else {
        println!(
            "\nMetal memory limit unavailable. Check available unified memory before serving."
        );
    }
    println!("Estimated peak VRAM shares system memory and includes weights, KV and scratch.");
    println!(
        "\n   {:<25} {:>10} {:>12}   Guidance",
        "Model", "Download", "Est. VRAM"
    );
    for (i, (model, estimate)) in MODELS.iter().zip(&estimates).enumerate() {
        let guidance = match estimate.fits() {
            Some(true) if best == Some(i) => "Recommended",
            Some(true) => "Fits",
            Some(false) => "Over budget",
            None => "Fit unknown",
        };
        println!(
            "{}  {:<25} {:>7.2} GB {:>8.2} GiB   {guidance}",
            i + 1,
            model.name,
            model.size.0 as f64 / 1e9,
            gib(estimate.required)
        );
    }
    println!("4  Use a local GGUF or skip the download");
    println!("5  Change settings and recalculate");
    if best.is_none() && device.is_some() {
        println!("No model fits. Try fewer lanes, a shorter context or KV4.");
    }
    Ok(estimates)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn mac(ram: u64) -> AppleSiliconDevice {
        AppleSiliconDevice {
            id: DeviceId::generate(&SystemIds),
            name: "Test Mac".into(),
            unified_memory_bytes: Bytes(ram * GIB),
            recommended_working_set_bytes: Bytes(ram * GIB * 2 / 3),
            wired_limit_override_bytes: Bytes(0),
            max_threadgroup_memory_bytes: Bytes(32_768),
            page_size_bytes: 16_384,
            supports_metal4: false,
        }
    }

    fn cache() -> KvCacheConfig {
        KvCacheConfig {
            max_context_tokens: Tokens(4096),
            kv_mode: KvMode::WhtKv4,
            kv_disk_spill: false,
        }
    }

    #[test]
    fn machine_budget_controls_the_recommendation() {
        for (ram, largest) in [(8, 0), (16, 1), (32, 2)] {
            let plans = estimates(cache(), 1, Some(&mac(ram))).unwrap();
            assert_eq!(
                plans.iter().rposition(|e| e.fits() == Some(true)),
                Some(largest)
            );
            assert!(plans.windows(2).all(|w| w[0].required < w[1].required));
        }
        let plans = estimates(cache(), 1, None).unwrap();
        assert!(plans.iter().all(|e| e.fits().is_none()));
        assert!(plans.iter().zip(MODELS).all(|(e, m)| e.required > m.size));
    }

    #[test]
    fn fit_tracks_kv_lanes_and_the_exact_wired_limit() {
        let mut device = mac(16);
        let base = estimates(cache(), 1, Some(&device)).unwrap()[0].required.0;
        let limit = base + MEM_METAL_RUNTIME_RESERVE_BYTES;
        for (bytes, fits) in [(limit - 1, false), (limit, true), (limit + 1, true)] {
            device.wired_limit_override_bytes = Bytes(bytes);
            let plans = estimates(cache(), 1, Some(&device)).unwrap();
            assert_eq!(plans[0].fits(), Some(fits));
            assert_eq!(plans[0].required.0, base);
        }
        let longer = KvCacheConfig {
            max_context_tokens: Tokens(8192),
            ..cache()
        };
        let fp16 = KvCacheConfig {
            kv_mode: KvMode::Fp16,
            ..cache()
        };
        for (config, lanes) in [(longer, 1), (fp16, 1), (cache(), 2)] {
            let plans = estimates(config, lanes, Some(&device)).unwrap();
            assert_eq!(plans[0].fits(), Some(false));
        }
    }
}
