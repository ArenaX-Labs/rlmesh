#![allow(unsafe_code)]
use crate::abi::status::{CapiError, RLMeshStatus, guard};
use crate::border::{Handle, Out};
use crate::space_handle::{RLMeshSpace, RLMeshStr, require_space, write_space};
use crate::spaces::{RLMeshSpaceSpec, slice_arg};
use rlmesh_spaces::spaces::{
    MultiBinaryBuilder, MultiDiscreteBuilder, TextBuilder, TupleSpaceBuilder,
};
use rlmesh_spaces::{SpaceKind, SpaceSpec};

fn spec_of(space: &Handle<RLMeshSpace>) -> Result<&SpaceSpec, CapiError> {
    let space = require_space(space)?;
    Ok(rlmesh::binding::space_spec_wire(space.spec()))
}
fn built(
    spec: Result<SpaceSpec, rlmesh_spaces::errors::SpaceError>,
    out: Out<*mut RLMeshSpace>,
) -> Result<(), CapiError> {
    let spec = spec.map_err(|e| CapiError::invalid_arg(e.to_string()))?;
    write_space(
        out,
        rlmesh::spaces::Space::new(rlmesh::binding::space_spec_from_wire(spec)),
    )
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_multi_binary_new(
    shape: *const i64,
    n: usize,
    out: Out<*mut RLMeshSpace>,
) -> RLMeshStatus {
    guard(|| {
        built(
            MultiBinaryBuilder::shape(unsafe { slice_arg(shape, n, "shape") }?.to_vec()).build(),
            out,
        )
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_multi_discrete_new(
    nvec: *const i64,
    n: usize,
    dtype: i32,
    out: Out<*mut RLMeshSpace>,
) -> RLMeshStatus {
    guard(|| {
        let dtype = crate::value::dtype::dtype_from_c(dtype)
            .ok_or_else(|| CapiError::invalid_arg("invalid dtype"))?;
        let dtype = rlmesh_spaces::DType::try_from(dtype as i32)
            .map_err(|_| CapiError::invalid_arg("invalid dtype"))?;
        built(
            MultiDiscreteBuilder::vector(unsafe { slice_arg(nvec, n, "nvec") }?.to_vec())
                .dtype(dtype)
                .build(),
            out,
        )
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_text_new(
    max_length: i64,
    min_length: i64,
    charset: *const std::ffi::c_char,
    out: Out<*mut RLMeshSpace>,
) -> RLMeshStatus {
    guard(|| {
        let mut b = TextBuilder::new(max_length).min_length(min_length);
        if let Some(s) = unsafe { crate::ffi::text(charset) }? {
            b = b.charset(s);
        }
        built(b.build(), out)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_tuple_new(
    children: *const Handle<RLMeshSpaceSpec>,
    n: usize,
    out: Out<*mut RLMeshSpace>,
) -> RLMeshStatus {
    guard(|| {
        let children = unsafe { slice_arg(children, n, "children") }?
            .iter()
            .map(|spec| Ok(spec.require("child")?.0.clone()))
            .collect::<Result<Vec<_>, CapiError>>()?;
        built(TupleSpaceBuilder::new().extend(children).build(), out)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_multi_discrete_nvec(
    space: Handle<RLMeshSpace>,
    out: Out<i64>,
    cap: usize,
    len: Out<usize>,
) -> RLMeshStatus {
    guard(|| {
        let spec = spec_of(&space)?;
        let Some(SpaceKind::MultiDiscrete(v)) = &spec.spec else {
            return Err(CapiError::type_error("not MultiDiscrete"));
        };
        len.check()?;
        out.copy_from(&v.nvec, cap, len)
            .map_err(|_| CapiError::invalid_arg("short nvec buffer"))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_text_limits(
    space: Handle<RLMeshSpace>,
    min: Out<i64>,
    max: Out<i64>,
    charset: Out<RLMeshStr>,
) -> RLMeshStatus {
    guard(|| {
        let spec = spec_of(&space)?;
        let Some(SpaceKind::Text(v)) = &spec.spec else {
            return Err(CapiError::type_error("not Text"));
        };
        min.write(v.min_length)?;
        max.write(v.max_length)?;
        charset.write(RLMeshStr::borrowed(&v.charset))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_tuple_len(
    space: Handle<RLMeshSpace>,
    out: Out<usize>,
) -> RLMeshStatus {
    guard(|| {
        let spec = spec_of(&space)?;
        let Some(SpaceKind::Tuple(v)) = &spec.spec else {
            return Err(CapiError::type_error("not Tuple"));
        };
        out.write(v.spaces.len())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_tuple_get(
    space: Handle<RLMeshSpace>,
    index: usize,
    out: Out<*mut RLMeshSpace>,
) -> RLMeshStatus {
    guard(|| {
        let spec = spec_of(&space)?;
        let Some(SpaceKind::Tuple(v)) = &spec.spec else {
            return Err(CapiError::type_error("not Tuple"));
        };
        let child = v
            .spaces
            .get(index)
            .ok_or_else(|| CapiError::invalid_arg("tuple index out of range"))?;
        write_space(
            out,
            rlmesh::spaces::Space::new(rlmesh::binding::space_spec_from_wire(child.clone())),
        )
    })
}
