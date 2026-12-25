//! Pinned model files and peak memory estimates for ordinary HTTP serving.
use crate::{Result, load};
use major_metal_core::{limits::*, ports::SystemMemoryProbe, *};
use major_metal_metal::MemoryProbe;
use major_metal_runtime::KvCacheConfig;

pub(super) struct Asset {
    pub name: &'static str,
    pub sha256: &'static str,
    pub size: Bytes,
}

/// One download. Files are listed in the order that they are fetched, with weights last.
pub(super) struct Model {
    pub name: &'static str,
    /// Directory below the model directory. It is empty for a self-contained GGUF.
    pub directory: &'static str,
    pub files: &'static [Asset],
    pub source: &'static str,
    /// License summary that the user must accept. `None` means no restriction on use.
    pub terms: Option<&'static str>,
    family: WeightFamily,
}
impl Model {
    pub fn weights(&self) -> &'static Asset {
        &self.files[self.files.len() - 1]
    }
    fn download_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size.0).sum()
    }
}

const NEUTRINO_TERMS: &str = concat!(
    "\nNeutrino-2 has its own license, the Fermion Community License 1.1.\n",
    "- Free use covers personal non-commercial work, research and education.\n",
    "- It also covers organizations with under US$1 million in both yearly revenue and total\n",
    "  funding. Register commercial use first at https://fermionresearch.com/phonon/register\n",
    "- Other organizations need a commercial license. They may evaluate it for up to 30 days.\n",
    "- Products that use it must display \"Powered by Neutrino, Fermion Research\".\n",
    "Read the full license before you accept it:\n",
    "https://huggingface.co/FermionResearch/Neutrino-2/blob/",
    "8b242b071c7ff77d34a57c42deb4450d36ce7c27/LICENSE.md\n",
);

// Unrestricted models come first, smallest first, so a larger one is suggested only if the
// server can admit it. Models with license terms follow and are never suggested.
pub(super) const MODELS: [Model; 4] = [
    Model {
        name: "Majorana-1S (1.5 bpw)",
        directory: "",
        files: &[Asset {
            name: "Majorana-1-1.5bpw.gguf",
            sha256: "cebef535f7b0c284e60382f1a06ff428f14b07737a0039826460eb1f505dd4d9",
            size: Bytes(5_009_281_472),
        }],
        source: "SyzygyResearch/Majorana-1-GGUF/resolve/02b7b792000daff55d82dafaa359967c0b7a7050",
        terms: None,
        family: WeightFamily::Trellis,
    },
    Model {
        name: "Majorana-1 (1.716 bpw)",
        directory: "",
        files: &[Asset {
            name: "Majorana-1.gguf",
            sha256: "8dd84ba41d4c79b6f022b61d35b27aed83d567324eeb1d096718cc6a3fac878e",
            size: Bytes(5_708_831_072),
        }],
        source: "SyzygyResearch/Majorana-1-GGUF/resolve/2571fe62b846fa58c0d61df7ea818ecced2479bf",
        terms: None,
        family: WeightFamily::Trellis,
    },
    Model {
        name: "Inkling 2 Mini (Q4_K_M)",
        directory: "",
        files: &[Asset {
            name: "Inkling-2-Mini-Q4_K_M.gguf",
            sha256: "dac3702abcb5684cbcb1fbd148d94b2d531283be974630ac61964d194db483de",
            size: Bytes(17_478_094_048),
        }],
        source: concat!(
            "lmstudio-community/Inkling-2-Mini-GGUF/resolve/",
            "23c938b028945d4b0fa9f71fb603b5cd1a683e71"
        ),
        terms: None,
        family: WeightFamily::BlockQuant,
    },
    Model {
        name: "Neutrino-2 (1.49 bpw)",
        directory: "Neutrino-2",
        files: &[
            Asset {
                name: "tokenizer.json",
                sha256: "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
                size: Bytes(26_178_678),
            },
            Asset {
                name: "neutrino-2-mac.weights",
                sha256: "08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2",
                size: Bytes(4_841_920_896),
            },
        ],
        source: "FermionResearch/Neutrino-2/resolve/8b242b071c7ff77d34a57c42deb4450d36ce7c27",
        terms: Some(NEUTRINO_TERMS),
        family: WeightFamily::Fv51,
    },
];

/// Menu numbers that follow the downloads.
pub(super) const LOCAL_CHOICE: usize = MODELS.len() + 1;
pub(super) const SETTINGS_CHOICE: usize = LOCAL_CHOICE + 1;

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
    let size = model.weights().size;
    let mut cfg = *cfg;
    let converted = load::converted_bytes(model.family);
    if let Some(d) = device {
        cfg.params_bytes.0 += d.rounded(converted)?.0;
        let (required, limit) = match MemoryBudget::admit(d, size, model.family, &cfg, &SystemIds) {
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
        size,
        converted,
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

/// The largest model that fits and that anyone may use.
fn recommended(estimates: &[Estimate]) -> Option<usize> {
    let mut choices = estimates.iter().zip(&MODELS);
    choices.rposition(|(e, m)| m.terms.is_none() && e.fits() == Some(true))
}

pub(super) fn menu(cache: KvCacheConfig, lanes: u8) -> Result<Vec<Estimate>> {
    let device = MemoryProbe.probe_device().ok();
    let estimates = estimates(cache, lanes, device.as_ref())?;
    assert_eq!(estimates.len(), MODELS.len());
    let best = recommended(&estimates);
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
            Some(true) if model.terms.is_some() => "Fits, license terms apply",
            Some(true) => "Fits",
            Some(false) => "Over budget",
            None => "Fit unknown",
        };
        println!(
            "{}  {:<25} {:>7.2} GB {:>8.2} GiB   {guidance}",
            i + 1,
            model.name,
            model.download_bytes() as f64 / 1e9,
            gib(estimate.required)
        );
    }
    println!("{LOCAL_CHOICE}  Use a local model or skip the download");
    println!("{SETTINGS_CHOICE}  Change settings and recalculate");
    if estimates.iter().all(|e| e.fits() == Some(false)) {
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
            assert_eq!(recommended(&plans), Some(largest));
            let free = &plans[..3];
            assert!(free.windows(2).all(|w| w[0].required < w[1].required));
        }
        let plans = estimates(cache(), 1, None).unwrap();
        assert!(plans.iter().all(|e| e.fits().is_none()));
        assert!(
            plans
                .iter()
                .zip(MODELS)
                .all(|(e, m)| e.required > m.weights().size)
        );
    }

    #[test]
    fn restricted_models_are_last_and_never_recommended() {
        let restricted: Vec<_> = MODELS.iter().map(|m| m.terms.is_some()).collect();
        assert_eq!(restricted, [false, false, false, true]);
        let mut device = mac(8);
        let plans = estimates(cache(), 1, Some(&device)).unwrap();
        let neutrino = &plans[3];
        assert!(neutrino.required < plans[0].required);
        // Leave room for Neutrino-2 only.
        device.wired_limit_override_bytes =
            Bytes(neutrino.required.0 + MEM_METAL_RUNTIME_RESERVE_BYTES);
        let plans = estimates(cache(), 1, Some(&device)).unwrap();
        assert_eq!(plans[3].fits(), Some(true));
        assert_eq!(plans[0].fits(), Some(false));
        assert_eq!(recommended(&plans), None);
    }

    #[test]
    fn catalog_entries_are_pinned() {
        for model in &MODELS {
            let (_, revision) = model.source.rsplit_once("/resolve/").unwrap();
            assert_eq!(revision.len(), 40);
            assert_eq!(model.directory.is_empty(), model.files.len() == 1);
            for f in model.files {
                assert_eq!(f.sha256.len(), 64);
                assert!(f.size <= model.weights().size);
            }
            assert!(model.terms.is_none_or(|t| t.contains(revision)));
        }
        assert_eq!((LOCAL_CHOICE, SETTINGS_CHOICE), (5, 6));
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
