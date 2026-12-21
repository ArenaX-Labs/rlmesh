#![allow(unsafe_code)]
pub mod authored;
pub(crate) mod runtime;
use crate::abi::{
    sizing,
    status::{CapiError, RLMeshStatus, guard, guard_ptr, guard_value},
};
use crate::codec::RLMeshBytes;
use crate::ffi;
use crate::space_handle::RLMeshStr;
use crate::spaces::slice_arg;
use crate::value::handle::{RLMeshValue, into_handle, value_ref, write_out};
use rlmesh::adapters::SpecMetadata;
use rlmesh::{Value, adapters as a};

use std::ffi::{c_char, c_void};
use std::sync::{Arc, Mutex};
pub(crate) struct RLMeshObsTransform(pub(crate) a::ObsTransform);
#[derive(Clone)]
pub struct RLMeshModelSpec(pub(crate) a::ModelSpec);
#[derive(Clone)]
pub struct RLMeshEnvTags(pub(crate) a::EnvTags);
impl RLMeshModelSpec {
    pub(crate) fn new(value: a::ModelSpec) -> Self {
        Self(value)
    }
}
impl RLMeshEnvTags {
    pub(crate) fn new(value: a::EnvTags) -> Self {
        Self(value)
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshAdvisory {
    pub struct_size: usize,
    pub severity: i32,
    pub _reserved: u32,
    pub message: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshTagOptions {
    pub struct_size: usize,
    pub validate: bool,
    pub _reserved0: u8,
    pub _reserved1: u16,
    pub _reserved2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshResolveOptions {
    pub struct_size: usize,
    pub trust_entrypoints: bool,
    pub check_inverse: bool,
    pub _reserved0: u16,
    pub _reserved1: u32,
}
pub(crate) unsafe fn required(p: *const c_char, name: &str) -> Result<String, CapiError> {
    unsafe { ffi::text(p) }?.ok_or_else(|| CapiError::type_error(format!("{name} is required")))
}
unsafe fn sized<T: sizing::SizedInput>(p: *const T, name: &str) -> Result<T, CapiError> {
    unsafe { sizing::read(p, name) }?.ok_or_else(|| CapiError::invalid_arg(format!("null {name}")))
}
pub(crate) unsafe fn strings(
    p: *const *const c_char,
    n: usize,
) -> Result<Option<Vec<String>>, CapiError> {
    let values = unsafe { slice_arg(p, n, "strings") }?;
    if p.is_null() {
        return Ok(None);
    }
    Ok(Some(
        values
            .iter()
            .map(|&p| unsafe { required(p, "string") })
            .collect::<Result<_, _>>()?,
    ))
}
fn enum_advisory_severity(v: i32) -> Result<a::AdvisorySeverity, CapiError> {
    match v {
        1 => Ok(a::AdvisorySeverity::Info),
        2 => Ok(a::AdvisorySeverity::Caution),
        _ => Err(CapiError::invalid_arg("invalid AdvisorySeverity")),
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_advisory_severity_str(v: i32) -> *const c_char {
    enum_advisory_severity(v).map_or(std::ptr::null(), |v| {
        crate::value::dtype::static_str(v.as_str())
    })
}
pub(crate) unsafe fn parse_advisory(p: *const RLMeshAdvisory) -> Result<a::Advisory, CapiError> {
    let v = unsafe { sized(p, "RLMeshAdvisory") }?;
    if v._reserved != 0 {
        return Err(CapiError::type_error(
            "RLMeshAdvisory reserved bytes must be zero",
        ));
    }
    Ok(a::Advisory {
        severity: enum_advisory_severity(v.severity)?,
        message: unsafe { required(v.message, "message") }?,
    })
}
unsafe fn parse_tag_options(p: *const RLMeshTagOptions) -> Result<a::TagOptions, CapiError> {
    let v = unsafe { sized(p, "RLMeshTagOptions") }?;
    if v._reserved0 != 0 || v._reserved1 != 0 || v._reserved2 != 0 {
        return Err(CapiError::type_error(
            "RLMeshTagOptions reserved bytes must be zero",
        ));
    }
    Ok(a::TagOptions {
        validate: v.validate,
    })
}
unsafe fn parse_resolve_options(
    p: *const RLMeshResolveOptions,
) -> Result<a::ResolveOptions, CapiError> {
    let v = unsafe { sized(p, "RLMeshResolveOptions") }?;
    if v._reserved0 != 0 || v._reserved1 != 0 {
        return Err(CapiError::type_error(
            "RLMeshResolveOptions reserved bytes must be zero",
        ));
    }
    Ok(a::ResolveOptions {
        trust_entrypoints: v.trust_entrypoints,
        check_inverse: v.check_inverse,
    })
}
pub(crate) fn view_advisory(arena: &mut Arena, f: &a::Advisory) -> RLMeshAdvisory {
    RLMeshAdvisory {
        struct_size: std::mem::size_of::<RLMeshAdvisory>(),
        severity: match f.severity {
            a::AdvisorySeverity::Info => 1,
            a::AdvisorySeverity::Caution => 2,
        },
        _reserved: 0,
        message: arena.text(&f.message),
    }
}

#[derive(Default)]
pub(crate) struct Arena(Vec<Box<dyn std::any::Any>>);
impl Arena {
    fn text(&mut self, text: &str) -> *const c_char {
        let mut bytes = text.as_bytes().to_vec();
        bytes.push(0);
        let ptr = bytes.as_ptr();
        self.0.push(Box::new(bytes));
        ptr.cast()
    }
}
macro_rules! value_api {
    ($ty:ident,$native:ident,$clone:ident,$free:ident,$eq:ident,$dict:ident,$json:ident,$meta:ident,$fromdict:ident,$fromjson:ident,$frommeta:ident) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $clone(p: *const $ty) -> *mut $ty {
            guard_ptr(|| {
                Ok(Box::into_raw(Box::new(
                    unsafe { p.as_ref() }
                        .ok_or_else(|| CapiError::invalid_arg("null handle"))?
                        .clone(),
                )))
            })
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $free(p: *mut $ty) {
            guard_value((), || {
                if !p.is_null() {
                    drop(unsafe { Box::from_raw(p) })
                }
            })
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $eq(p: *const $ty, q: *const $ty) -> bool {
            guard_value(false, || {
                match (unsafe { p.as_ref() }, unsafe { q.as_ref() }) {
                    (Some(p), Some(q)) => p.0 == q.0,
                    _ => false,
                }
            })
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dict(p: *const $ty, out: *mut *mut RLMeshValue) -> RLMeshStatus {
            guard(|| {
                unsafe {
                    // SAFETY: the FFI contract supplies live handles and writable output storage.
                    write_out(out, std::ptr::null_mut())
                }?;
                let value = unsafe { p.as_ref() }
                    .ok_or_else(|| CapiError::invalid_arg("null handle"))?
                    .0
                    .to_dict()?;
                unsafe {
                    // SAFETY: the FFI contract supplies live handles and writable output storage.
                    write_out(out, into_handle(Value::Dict(value)))
                }
            })
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $meta(p: *const $ty, out: *mut *mut RLMeshValue) -> RLMeshStatus {
            guard(|| {
                unsafe {
                    // SAFETY: the FFI contract supplies live handles and writable output storage.
                    write_out(out, std::ptr::null_mut())
                }?;
                let value = unsafe { p.as_ref() }
                    .ok_or_else(|| CapiError::invalid_arg("null handle"))?
                    .0
                    .to_metadata()?;
                unsafe {
                    // SAFETY: the FFI contract supplies live handles and writable output storage.
                    write_out(out, into_handle(Value::Dict(value)))
                }
            })
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $json(p: *const $ty, out: *mut RLMeshBytes) -> RLMeshStatus {
            guard(|| {
                ffi::bytes(
                    out,
                    unsafe { p.as_ref() }
                        .ok_or_else(|| CapiError::invalid_arg("null handle"))?
                        .0
                        .to_json()?,
                )
            })
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $fromdict(
            p: *const RLMeshValue,
            out: *mut *mut $ty,
        ) -> RLMeshStatus {
            guard(|| {
                unsafe {
                    // SAFETY: the FFI contract supplies live handles and writable output storage.
                    write_out(out, std::ptr::null_mut())
                }?;
                let value = a::$native::from_dict(
                    unsafe {
                        // SAFETY: the FFI contract supplies live handles and writable output storage.
                        value_ref(p)
                    }?
                    .as_dict()?,
                )?;
                unsafe {
                    // SAFETY: the FFI contract supplies live handles and writable output storage.
                    write_out(out, Box::into_raw(Box::new($ty::new(value))))
                }
            })
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $frommeta(
            p: *const RLMeshValue,
            out: *mut *mut $ty,
        ) -> RLMeshStatus {
            guard(|| {
                unsafe {
                    // SAFETY: the FFI contract supplies live handles and writable output storage.
                    write_out(out, std::ptr::null_mut())
                }?;
                if let Some(value) = a::$native::from_metadata(
                    unsafe {
                        // SAFETY: the FFI contract supplies live handles and writable output storage.
                        value_ref(p)
                    }?
                    .as_dict()?,
                )? {
                    unsafe {
                        // SAFETY: the FFI contract supplies live handles and writable output storage.
                        write_out(out, Box::into_raw(Box::new($ty::new(value))))
                    }?;
                }
                Ok(())
            })
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $fromjson(p: *const c_char, out: *mut *mut $ty) -> RLMeshStatus {
            guard(|| {
                unsafe {
                    // SAFETY: the FFI contract supplies live handles and writable output storage.
                    write_out(out, std::ptr::null_mut())
                }?;
                let value = a::$native::from_json(&unsafe { required(p, "json") }?)?;
                unsafe {
                    // SAFETY: the FFI contract supplies live handles and writable output storage.
                    write_out(out, Box::into_raw(Box::new($ty::new(value))))
                }
            })
        }
    };
}
value_api!(
    RLMeshModelSpec,
    ModelSpec,
    rlmesh_model_spec_clone,
    rlmesh_model_spec_free,
    rlmesh_model_spec_equals,
    rlmesh_model_spec_to_dict,
    rlmesh_model_spec_to_json,
    rlmesh_model_spec_to_metadata,
    rlmesh_model_spec_from_dict,
    rlmesh_model_spec_from_json,
    rlmesh_model_spec_from_metadata
);
value_api!(
    RLMeshEnvTags,
    EnvTags,
    rlmesh_env_tags_clone,
    rlmesh_env_tags_free,
    rlmesh_env_tags_equals,
    rlmesh_env_tags_to_dict,
    rlmesh_env_tags_to_json,
    rlmesh_env_tags_to_metadata,
    rlmesh_env_tags_from_dict,
    rlmesh_env_tags_from_json,
    rlmesh_env_tags_from_metadata
);
pub(crate) unsafe fn out_struct<T: Copy>(
    out: *mut T,
    mut value: T,
    name: &str,
) -> Result<(), CapiError> {
    if out.is_null() {
        return Err(CapiError::invalid_arg("null out"));
    }
    let size = unsafe { out.cast::<usize>().read_unaligned() };
    if size < std::mem::size_of::<T>() {
        return Err(CapiError::invalid_arg(format!(
            "{name}.struct_size is below its minimum"
        )));
    }
    unsafe {
        std::ptr::from_mut(&mut value)
            .cast::<usize>()
            .write_unaligned(size);
        out.write_unaligned(value)
    }
    Ok(())
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_advisory_equals(
    p: *const RLMeshAdvisory,
    q: *const RLMeshAdvisory,
    out: *mut bool,
) -> RLMeshStatus {
    guard(|| {
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, { parse_advisory(p) }? == { parse_advisory(q) }?)
        }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_advisory_repr(
    p: *const RLMeshAdvisory,
    out: *mut RLMeshBytes,
) -> RLMeshStatus {
    guard(|| ffi::bytes(out, format!("{:?}", unsafe { parse_advisory(p) }?)))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_ext_register_entrypoint(
    name: *const c_char,
    transform: *const RLMeshObsTransform,
) -> RLMeshStatus {
    guard(|| {
        let transform = unsafe { transform.as_ref() }
            .ok_or_else(|| CapiError::invalid_arg("null transform"))?;
        rlmesh::ext::register_entrypoint(
            &unsafe { required(name, "entrypoint") }?,
            transform.0.clone(),
        )?;
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_ext_unregister_entrypoint(
    name: *const c_char,
    expected: *const RLMeshObsTransform,
    out_removed: *mut bool,
) -> RLMeshStatus {
    guard(|| {
        unsafe { write_out(out_removed, false) }?;
        if name.is_null() {
            return Err(CapiError::invalid_arg("null entrypoint"));
        }
        let name = unsafe { required(name, "entrypoint") }?;
        let expected = unsafe { expected.as_ref() }.map(|transform| &transform.0);
        let removed = rlmesh::ext::unregister_entrypoint(&name, expected)?;
        unsafe { write_out(out_removed, removed) }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapters_tag(
    p: *mut crate::env_api::RLMeshEnv,
    tags: *const RLMeshEnvTags,
    o: *const RLMeshTagOptions,
) -> RLMeshStatus {
    guard(|| {
        let h = unsafe { p.as_mut() }.ok_or_else(|| CapiError::invalid_arg("null env"))?;
        let _claim = crate::env_api::Claim::new(&h.leased)?;
        let tags = unsafe { tags.as_ref() }.ok_or_else(|| CapiError::invalid_arg("null tags"))?;
        let options = if o.is_null() {
            a::TagOptions::default()
        } else {
            unsafe { parse_tag_options(o) }?
        };
        let tagged = a::tag(Arc::clone(&h.inner), &tags.0, options)
            .map_err(|e| CapiError::from(e.into_parts().1))?;
        h.inner = Arc::new(Mutex::new(Box::new(tagged)));
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapters_tag_vector(
    p: *mut crate::env_api::RLMeshVectorEnv,
    tags: *const RLMeshEnvTags,
    o: *const RLMeshTagOptions,
) -> RLMeshStatus {
    guard(|| {
        let h = unsafe { p.as_mut() }.ok_or_else(|| CapiError::invalid_arg("null env"))?;
        let _claim = crate::env_api::Claim::new(&h.leased)?;
        let tags = unsafe { tags.as_ref() }.ok_or_else(|| CapiError::invalid_arg("null tags"))?;
        let options = if o.is_null() {
            a::TagOptions::default()
        } else {
            unsafe { parse_tag_options(o) }?
        };
        let tagged = a::tag_vector(Arc::clone(&h.inner), &tags.0, options)
            .map_err(|e| CapiError::from(e.into_parts().1))?;
        h.inner = Arc::new(Mutex::new(Box::new(tagged)));
        Ok(())
    })
}
