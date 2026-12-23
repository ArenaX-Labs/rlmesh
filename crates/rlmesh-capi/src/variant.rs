#![allow(unsafe_code)]
use crate::abi::status::{CapiError, RLMeshStatus, guard};
use crate::border::Handle;
use crate::ffi;
use crate::value::handle::RLMeshValue;
use rlmesh::{Variant, VariantOptions};
use std::ffi::c_char;

pub struct RLMeshVariantSink(pub(crate) Vec<Variant>);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_variant_sink_push(
    sink: *mut RLMeshVariantSink,
    id: *const c_char,
    params: Handle<RLMeshValue>,
    metadata: Handle<RLMeshValue>,
) -> RLMeshStatus {
    guard(|| {
        let sink = unsafe { sink.as_mut() }.ok_or_else(|| CapiError::invalid_arg("null sink"))?;
        let id = unsafe { ffi::text(id) }?.ok_or_else(|| CapiError::invalid_arg("null id"))?;
        let metadata = ffi::dict(metadata)?.unwrap_or_default();
        sink.0.push(Variant::new(
            id,
            ffi::dict(params)?.unwrap_or_default(),
            VariantOptions { metadata },
        ));
        Ok(())
    })
}
