#![allow(unsafe_code)]
pub mod authored;
pub(crate) mod runtime;
use crate::abi::{
    sizing,
    status::{CapiError, RLMeshStatus, guard, guard_ptr, guard_value},
};
use crate::border::{Handle, Out};
use crate::codec::RLMeshBytes;
use crate::ffi;
use crate::value::handle::{RLMeshValue, value_ref};
use rlmesh::adapters::SpecMetadata;
use rlmesh::{Value, adapters as a};

use std::ffi::{CStr, c_char, c_void};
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
/// `message` is the caller's storage for the advisory's text, lent to C.
pub(crate) fn view_advisory(f: &a::Advisory, message: &CStr) -> RLMeshAdvisory {
    RLMeshAdvisory {
        struct_size: std::mem::size_of::<RLMeshAdvisory>(),
        severity: match f.severity {
            a::AdvisorySeverity::Info => 1,
            a::AdvisorySeverity::Caution => 2,
        },
        _reserved: 0,
        message: message.as_ptr(),
    }
}

macro_rules! value_api {
    ($ty:ident,$native:ident,$clone:ident,$free:ident,$eq:ident,$dict:ident,$json:ident,$fromdict:ident,$fromjson:ident) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $clone(p: Handle<$ty>) -> *mut $ty {
            guard_ptr(|| Ok(Box::into_raw(Box::new(p.require("handle")?.clone()))))
        }
        crate::abi::free!($free, $ty);
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $eq(p: Handle<$ty>, q: Handle<$ty>) -> bool {
            guard_value(false, || match (p.get(), q.get()) {
                (Some(p), Some(q)) => p.0 == q.0,
                _ => false,
            })
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dict(p: Handle<$ty>, out: Out<*mut RLMeshValue>) -> RLMeshStatus {
            guard(|| {
                out.clear()?;
                let value = p.require("handle")?.0.to_dict()?;
                out.give(RLMeshValue::new(Value::Dict(value)))
            })
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $json(p: Handle<$ty>, out: Out<RLMeshBytes>) -> RLMeshStatus {
            guard(|| ffi::bytes(out, p.require("handle")?.0.to_json()?))
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $fromdict(
            p: Handle<RLMeshValue>,
            out: Out<*mut $ty>,
        ) -> RLMeshStatus {
            guard(|| {
                out.clear()?;
                let value = a::$native::from_dict(value_ref(&p)?.as_dict()?)?;
                out.give($ty::new(value))
            })
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $fromjson(p: *const c_char, out: Out<*mut $ty>) -> RLMeshStatus {
            guard(|| {
                out.clear()?;
                let value = a::$native::from_json(&unsafe { required(p, "json") }?)?;
                out.give($ty::new(value))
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
    rlmesh_model_spec_from_dict,
    rlmesh_model_spec_from_json
);
value_api!(
    RLMeshEnvTags,
    EnvTags,
    rlmesh_env_tags_clone,
    rlmesh_env_tags_free,
    rlmesh_env_tags_equals,
    rlmesh_env_tags_to_dict,
    rlmesh_env_tags_to_json,
    rlmesh_env_tags_from_dict,
    rlmesh_env_tags_from_json
);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_advisory_repr(
    p: *const RLMeshAdvisory,
    out: Out<RLMeshBytes>,
) -> RLMeshStatus {
    guard(|| ffi::bytes(out, format!("{:?}", unsafe { parse_advisory(p) }?)))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_ext_register_entrypoint(
    name: *const c_char,
    transform: Handle<RLMeshObsTransform>,
) -> RLMeshStatus {
    guard(|| {
        let transform = transform.require("transform")?;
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
    expected: Handle<RLMeshObsTransform>,
    out_removed: Out<bool>,
) -> RLMeshStatus {
    guard(|| {
        out_removed.write(false)?;
        if name.is_null() {
            return Err(CapiError::invalid_arg("null entrypoint"));
        }
        let name = unsafe { required(name, "entrypoint") }?;
        let expected = expected.get().map(|transform| &transform.0);
        let removed = rlmesh::ext::unregister_entrypoint(&name, expected)?;
        out_removed.write(removed)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapters_tag(
    p: *mut crate::env_api::RLMeshEnv,
    tags: Handle<RLMeshEnvTags>,
    o: *const RLMeshTagOptions,
) -> RLMeshStatus {
    guard(|| {
        let h = unsafe { p.as_mut() }.ok_or_else(|| CapiError::invalid_arg("null env"))?;
        let _claim = crate::env_api::Claim::new(&h.leased)?;
        let tags = tags.require("tags")?;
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
    tags: Handle<RLMeshEnvTags>,
    o: *const RLMeshTagOptions,
) -> RLMeshStatus {
    guard(|| {
        let h = unsafe { p.as_mut() }.ok_or_else(|| CapiError::invalid_arg("null env"))?;
        let _claim = crate::env_api::Claim::new(&h.leased)?;
        let tags = tags.require("tags")?;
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
