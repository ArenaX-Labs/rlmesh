#![allow(unsafe_code)]
use crate::abi::status::CapiError;
use crate::border::Handle;
use rlmesh_spaces::SpaceSpec;

#[repr(transparent)]
pub struct RLMeshSpaceSpec(pub(crate) SpaceSpec);

pub(crate) fn spec_ref(spec: &Handle<RLMeshSpaceSpec>) -> Option<&SpaceSpec> {
    spec.get().map(|spec| &spec.0)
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
