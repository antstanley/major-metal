use crate::{Object, Result};
use major_metal_core::ports::{BackendError, MetalCapabilityTier};
use objc2::{rc::autoreleasepool, runtime::NSObjectProtocol, sel};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::collections::HashMap;

pub(crate) struct PipelineInfo {
    pub state: Object<dyn MTLComputePipelineState>,
    pub static_tg_mem_bytes: u64,
    pub max_total_threads: usize,
}
pub(crate) type Pipelines = HashMap<&'static str, PipelineInfo>;
const SOURCE: &str = concat!(
    include_str!("../../../shaders/common_abi.h"),
    include_str!("../../../shaders/inkling_ops.metal"),
    include_str!("../../../shaders/kv_wht4.metal"),
    include_str!("../../../shaders/attn_decode.metal"),
    include_str!("../../../shaders/slab_lru.metal"),
    include_str!("../../../shaders/sparse_wht2.metal"),
    include_str!("../../../shaders/emeans_ivf.metal"),
    include_str!("../../../shaders/quant_q4k.metal"),
    include_str!("../../../shaders/fwht.metal"),
    include_str!("../../../shaders/trellis_decode.metal"),
    include_str!("../../../shaders/trellis_prefill.metal"),
    include_str!("../../../shaders/fv51.metal")
);
const KERNELS: &[&str] = &[
    "k_trellis_rot_in",
    "k_trellis_rot_out",
    "k_trellis_rot_in_grp",
    "k_trellis_rot_out_grp",
    "k_trellis_embed",
    "k_trellis_mm_moe_simt",
    "k_trellis_mm_hash_b1",
    "k_trellis_mm_moe_b1",
    "k_trellis_mm_head_b1",
    "k_trellis_mm_dec_grp",
    "k_q4k_embed",
    "k_q4k_mm_dec",
    "k_q4k_moe_dec",
    "k_q6k_head",
    "k_rms",
    "k_depth_mix",
    "k_loop_ctrl",
    "k_concat",
    "k_copy",
    "k_sum",
    "k_gate",
    "k_expand",
    "k_conv4_kv_clip",
    "k_situ_moe_route",
    "k_situ",
    "k_trellis_moe_comb_dec",
    "k_softcap",
    "k_trellis_head_dense",
    "k_trellis_head_gather",
    "k_attn_swa_dec",
    "k_attn_full_dec",
    "k_attn_prefill",
    "k_kv_wht4_pack",
    "k_argmax",
    "k_q4k_gemm_prefill",
    "k_trellis_wdec_fp16",
    "k_trellis_gemm_f16",
    "k_trellis_mm_moe_tiled",
    "k_slab_plan",
    "k_slab_gather_wht4",
    "k_attn_sparse_paged",
    "k_emeans_ivf",
    "k_sparse_score_pages",
    "k_sparse_split",
    "k_sparse_top",
    "k_sparse_background",
    "k_attn_sparse",
    "k_fv51_rot",
    "k_fv51_mm_b1",
    "k_fv51_mm_tiled",
    "k_fv51_moe",
    "k_fv51_embed",
    "k_fv51_gather",
];

fn compile(device: &ProtocolDevice, accelerate: bool) -> Result<Pipelines> {
    autoreleasepool(|_| {
        let options = MTLCompileOptions::new();
        let (language, preamble) = if accelerate {
            (MTLLanguageVersion::Version4_0, "#define MAJOR_METAL_V4 1\n")
        } else {
            (MTLLanguageVersion::Version3_1, "")
        };
        options.setLanguageVersion(language);
        if options.respondsToSelector(sel!(setMathMode:)) {
            options.setMathMode(MTLMathMode::Safe);
        } else {
            // macOS 14 lacks `MTLCompileOptions.setMathMode:`; fall back to
            // disabling fast math via `setFastMathEnabled(false)`.
            #[allow(deprecated)]
            options.setFastMathEnabled(false);
        }
        let code = NSString::from_str(&format!("{preamble}{SOURCE}"));
        let lib = device
            .newLibraryWithSource_options_error(&code, Some(&options))
            .map_err(|e| BackendError::Compilation(e.to_string()))?;
        let mut map = Pipelines::with_capacity(KERNELS.len());
        for &name in KERNELS {
            let function = lib
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| BackendError::Compilation(name.into()))?;
            let pipeline = device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| BackendError::Compilation(e.to_string()))?;
            if pipeline.threadExecutionWidth() != 32 {
                return Err(BackendError::Device);
            }
            let static_tg_mem_bytes = pipeline.staticThreadgroupMemoryLength() as u64;
            let max_total_threads = pipeline.maxTotalThreadsPerThreadgroup();
            assert!(max_total_threads > 0);
            map.insert(
                name,
                PipelineInfo {
                    state: pipeline,
                    static_tg_mem_bytes,
                    max_total_threads,
                },
            );
        }
        assert!(!map.is_empty());
        assert_eq!(map.len(), KERNELS.len());
        Ok(map)
    })
}
type ProtocolDevice = objc2::runtime::ProtocolObject<dyn MTLDevice>;
pub(crate) fn build(
    device: &ProtocolDevice,
    accelerate: bool,
) -> Result<(MetalCapabilityTier, Pipelines)> {
    // Try Metal 4 first when supported so M5+ devices do not compile the full shader library twice.
    if accelerate
        && std::env::var_os("MAJOR_METAL_TIER").is_none_or(|s| s != "metal3")
        && let Ok(optional) = compile(device, true)
    {
        return Ok((MetalCapabilityTier::Metal4TensorOps, optional));
    }
    let base = compile(device, false)?;
    Ok((MetalCapabilityTier::Metal3Simdgroup, base))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    #[test]
    #[ignore = "requires an OS with a Metal 4 compiler"]
    fn optional_library() {
        let gpu = MTLCreateSystemDefaultDevice().unwrap();
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version4_0);
        let src = NSString::from_str(&format!("#define MAJOR_METAL_V4 1\n{SOURCE}"));
        let result = gpu.newLibraryWithSource_options_error(&src, Some(&opts));
        if let Err(e) = result {
            panic!("Metal 4 compile failure: {e}")
        }
    }
    #[test]
    #[ignore = "requires an M5 or newer Apple GPU"]
    fn tensor_pipelines() {
        let gpu = MTLCreateSystemDefaultDevice().unwrap();
        assert!(gpu.supportsFamily(MTLGPUFamily::Apple10));
        assert_eq!(compile(&gpu, true).unwrap().len(), KERNELS.len());
    }
}
