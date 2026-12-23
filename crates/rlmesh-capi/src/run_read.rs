#![allow(unsafe_code)]
use crate::abi::status::{CapiError, RLMeshStatus, guard, guard_value};
use crate::adapters as ad;
use crate::binding_api::{self, RLMeshBinding};
use crate::codec::RLMeshBytes;
use crate::ffi;
use crate::run_hooks::RLMeshRunContext;
use crate::value::handle::{RLMeshValue, into_handle, value_ref, write_out};
use rlmesh::{FrameSources, ReadItem, RenderFn, Value};
use std::ffi::c_char;
use std::sync::{Arc, Mutex};
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_binding_read(
    p: *mut RLMeshBinding,
    obs: *const RLMeshValue,
    role: *const c_char,
    out: *mut *mut RLMeshValue,
) -> RLMeshStatus {
    guard(|| {
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, std::ptr::null_mut())
        }?;
        let obs = unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            value_ref(obs)
        }?;
        let item = ReadItem::Role(unsafe { ad::required(role, "role") }?);
        let value = binding_api::read(p, obs, &item)?;
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, into_handle(value))
        }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_run_context_read(
    p: *const RLMeshRunContext,
    obs: *const RLMeshValue,
    role: *const c_char,
    out: *mut *mut RLMeshValue,
) -> RLMeshStatus {
    guard(|| {
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, std::ptr::null_mut())
        }?;
        let context = unsafe { p.as_ref() }
            .ok_or_else(|| CapiError::invalid_arg("null context"))?
            .clone();
        let value = context.0.read(
            unsafe {
                // SAFETY: the FFI contract supplies live handles and writable output storage.
                value_ref(obs)
            }?,
            &ReadItem::Role(unsafe { ad::required(role, "role") }?),
        )?;
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, into_handle(value))
        }
    })
}
pub struct RLMeshFrameSources {
    roles: Vec<String>,
    render_label: Option<String>,
    // Dropped before the context its render may borrow.
    render: Mutex<Option<RenderFn<'static>>>,
    _context: Option<Arc<dyn rlmesh::RunContext>>,
}
impl RLMeshFrameSources {
    fn render(&self) -> rlmesh::Result<Option<Value>> {
        let mut render = self
            .render
            .try_lock()
            .map_err(|_| rlmesh::Error::Runtime("frame render is already active".into()))?;
        render.as_mut().map(RenderFn::call).transpose()
    }
}
fn sources(p: *const RLMeshFrameSources) -> Result<&'static RLMeshFrameSources, CapiError> {
    unsafe { p.as_ref() }.ok_or_else(|| CapiError::invalid_arg("null frame sources"))
}
fn context_sources(context: Arc<dyn rlmesh::RunContext>) -> rlmesh::Result<RLMeshFrameSources> {
    let native = context.frame_sources()?;
    // SAFETY: frame_sources borrows the RunContext pointee of this Arc, whose
    // address is stable. The handle keeps that Arc and drops the render first.
    let native = unsafe { std::mem::transmute::<FrameSources<'_>, FrameSources<'static>>(native) };
    Ok(RLMeshFrameSources {
        roles: native.roles,
        render_label: native.render_label,
        render: Mutex::new(native.render),
        _context: Some(context),
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_run_context_frame_sources(
    p: *const RLMeshRunContext,
    out: *mut *mut RLMeshFrameSources,
) -> RLMeshStatus {
    guard(|| {
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, std::ptr::null_mut())
        }?;
        let context = unsafe { p.as_ref() }
            .ok_or_else(|| CapiError::invalid_arg("null context"))?
            .clone();
        let value = context_sources(Arc::clone(&context.0))?;
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, Box::into_raw(Box::new(value)))
        }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_binding_frame_sources(
    p: *mut RLMeshBinding,
    out: *mut *mut RLMeshFrameSources,
) -> RLMeshStatus {
    guard(|| {
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, std::ptr::null_mut())
        }?;
        let (roles, render_label, has) = binding_api::frame_sources(p)?;
        let render = if has {
            let owner = binding_api::render_source(p)?;
            Some(RenderFn::new(move || owner.call()))
        } else {
            None
        };
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(
                out,
                Box::into_raw(Box::new(RLMeshFrameSources {
                    roles,
                    render_label,
                    render: Mutex::new(render),
                    _context: None,
                })),
            )
        }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_frame_sources_free(p: *mut RLMeshFrameSources) {
    guard_value((), || {
        if !p.is_null() {
            drop(unsafe { Box::from_raw(p) })
        }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_frame_sources_roles_len(p: *const RLMeshFrameSources) -> usize {
    guard_value(0, || sources(p).map_or(0, |p| p.roles.len()))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_frame_sources_roles_get(
    p: *const RLMeshFrameSources,
    i: usize,
    out: *mut RLMeshBytes,
) -> RLMeshStatus {
    guard(|| {
        let inner = sources(p)?;
        ffi::bytes(
            out,
            inner
                .roles
                .get(i)
                .ok_or_else(|| CapiError::invalid_arg("role index out of range"))?
                .clone(),
        )
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_frame_sources_render_label(
    p: *const RLMeshFrameSources,
    out: *mut RLMeshBytes,
    has: *mut bool,
) -> RLMeshStatus {
    guard(|| {
        if out.is_null() || has.is_null() {
            return Err(CapiError::invalid_arg("null out"));
        }
        let inner = sources(p)?;
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(has, inner.render_label.is_some())
        }?;
        if let Some(label) = &inner.render_label {
            ffi::bytes(out, label.clone())?;
        }
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_frame_sources_render(
    p: *const RLMeshFrameSources,
    out: *mut *mut RLMeshValue,
    has: *mut bool,
) -> RLMeshStatus {
    guard(|| {
        if out.is_null() || has.is_null() {
            return Err(CapiError::invalid_arg("null out"));
        }
        let value = sources(p)?.render()?;
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(has, value.is_some())
        }?;
        if let Some(v) = value {
            unsafe {
                /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
                write_out(out, into_handle(v))
            }?;
        }
        Ok(())
    })
}
