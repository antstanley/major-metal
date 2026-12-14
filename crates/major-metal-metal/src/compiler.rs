use crate::{Object, Result};
use major_metal_core::ports::{BackendError, MetalCapabilityTier};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::collections::HashMap;

pub(crate) type Pipelines = HashMap<&'static str, Object<dyn MTLComputePipelineState>>;
const SOURCE: &str = concat!(
    include_str!("../../../shaders/common_abi.h"),
    include_str!("../../../shaders/inkling_ops.metal"),
    include_str!("../../../shaders/fwht.metal"),
    include_str!("../../../shaders/trellis_decode.metal")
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
    "k_argmax",
];

fn compile(device: &ProtocolDevice, accelerate: bool) -> Result<Pipelines> {
    let options = MTLCompileOptions::new();
    let (language, preamble) = if accelerate {
        (MTLLanguageVersion::Version4_0, "#define MAJOR_METAL_V4 1\n")
    } else {
        (MTLLanguageVersion::Version3_1, "")
    };
    options.setLanguageVersion(language);
    options.setMathMode(MTLMathMode::Safe);
    let code = NSString::from_str(&format!("{preamble}{SOURCE}"));
    let lib = device
        .newLibraryWithSource_options_error(&code, Some(&options))
        .map_err(|e| BackendError::Compilation(e.to_string()))?;
    let mut map = Pipelines::new();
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
        map.insert(name, pipeline);
    }
    assert!(!map.is_empty());
    assert_eq!(map.len(), KERNELS.len());
    Ok(map)
}
type ProtocolDevice = objc2::runtime::ProtocolObject<dyn MTLDevice>;
pub(crate) fn build(
    device: &ProtocolDevice,
    accelerate: bool,
) -> Result<(MetalCapabilityTier, Pipelines)> {
    let base = compile(device, false)?;
    if accelerate
        && std::env::var_os("MAJOR_METAL_TIER").is_none_or(|s| s != "metal3")
        && let Ok(optional) = compile(device, true)
    {
        return Ok((MetalCapabilityTier::Metal4TensorOps, optional));
    }
    Ok((MetalCapabilityTier::Metal3Simdgroup, base))
}
