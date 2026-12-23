#![allow(unsafe_code)]
use crate::abi::status::CapiError;
use rlmesh_spaces::SpaceSpec;

#[repr(transparent)]
pub struct RLMeshSpaceSpec(pub(crate) SpaceSpec);

pub(crate) fn spec_ref<'a>(spec: *const RLMeshSpaceSpec) -> Option<&'a SpaceSpec> {
    unsafe { spec.cast::<SpaceSpec>().as_ref() }
}

pub(crate) unsafe fn slice_arg<'a, T>(
    ptr: *const T,
    len: usize,
    what: &str,
) -> Result<&'a [T], CapiError> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(CapiError::invalid_arg(format!("null {what}")));
    }
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

crate::abi::free!(rlmesh_space_spec_free, RLMeshSpaceSpec);
