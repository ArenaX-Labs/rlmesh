#![allow(unsafe_code)]
use crate::abi::status::{CapiError, RLMeshStatus, guard, guard_value};
use crate::adapters as ad;
use crate::binding_api::{self, RLMeshBinding};
use crate::border::{Handle, Out};
use crate::bytes::RLMeshBytes;
use crate::ffi;
use crate::run_hooks::RLMeshRunContext;
use crate::value::handle::{RLMeshValue, value_ref};
use rlmesh::{FrameSources, ReadItem, RenderFn, Value};
use std::ffi::c_char;
use std::sync::{Arc, Mutex};
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_binding_read(
    p: Handle<RLMeshBinding>,
    obs: Handle<RLMeshValue>,
    role: *const c_char,
    out: Out<*mut RLMeshValue>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let obs = value_ref(&obs)?;
        let item = ReadItem::Role(unsafe { ad::required(role, "role") }?);
        let value = binding_api::read(&p, obs, &item)?;
        out.give(RLMeshValue::new(value))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_run_context_read(
    p: Handle<RLMeshRunContext>,
    obs: Handle<RLMeshValue>,
    role: *const c_char,
    out: Out<*mut RLMeshValue>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let context = p.require("context")?.clone();
        let value = context.0.read(
            value_ref(&obs)?,
            &ReadItem::Role(unsafe { ad::required(role, "role") }?),
        )?;
        out.give(RLMeshValue::new(value))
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
fn sources(p: &Handle<RLMeshFrameSources>) -> Result<&RLMeshFrameSources, CapiError> {
    p.require("frame sources")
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
    p: Handle<RLMeshRunContext>,
    out: Out<*mut RLMeshFrameSources>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let context = p.require("context")?.clone();
        let value = context_sources(Arc::clone(&context.0))?;
        out.give(value)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_binding_frame_sources(
    p: Handle<RLMeshBinding>,
    out: Out<*mut RLMeshFrameSources>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let (roles, render_label, has) = binding_api::frame_sources(&p)?;
        let render = if has {
            let owner = binding_api::render_source(&p)?;
            Some(RenderFn::new(move || owner.call()))
        } else {
            None
        };
        out.give(RLMeshFrameSources {
            roles,
            render_label,
            render: Mutex::new(render),
            _context: None,
        })
    })
}
crate::abi::free!(rlmesh_frame_sources_free, RLMeshFrameSources);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_frame_sources_roles_len(p: Handle<RLMeshFrameSources>) -> usize {
    guard_value(0, || sources(&p).map_or(0, |p| p.roles.len()))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_frame_sources_roles_get(
    p: Handle<RLMeshFrameSources>,
    i: usize,
    out: Out<RLMeshBytes>,
) -> RLMeshStatus {
    guard(|| {
        let inner = sources(&p)?;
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
    p: Handle<RLMeshFrameSources>,
    out: Out<RLMeshBytes>,
    has: Out<bool>,
) -> RLMeshStatus {
    guard(|| ffi::optional_bytes(has, out, sources(&p)?.render_label.as_deref()))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_frame_sources_render(
    p: Handle<RLMeshFrameSources>,
    out: Out<*mut RLMeshValue>,
    has: Out<bool>,
) -> RLMeshStatus {
    guard(|| {
        out.check()?;
        has.check()?;
        let value = sources(&p)?.render()?;
        has.write(value.is_some())?;
        if let Some(v) = value {
            out.give(RLMeshValue::new(v))?;
        }
        Ok(())
    })
}
