#![allow(unsafe_code)]
use crate::abi::{
    sizing,
    status::{CapiError, RLMeshStatus, guard},
};
use crate::border::{Handle, Out};
use crate::codec::RLMeshBytes;
use crate::contract::RLMeshEnvContract;
use crate::env_api::{BorrowedEnv, BorrowedVectorEnv, Claim, RLMeshEnv, RLMeshVectorEnv};
use crate::env_factory::{FactoryBorrow, Scope, borrow_factory};
use crate::ffi;
use crate::run_api::{RLMeshEnvTarget, RLMeshModelTarget};
use crate::value::handle::RLMeshValue;
use std::sync::{
    Arc, Mutex, Weak,
    atomic::{AtomicBool, Ordering},
};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshBindOptions {
    pub struct_size: usize,
    pub replan_every: u32,
    pub has_replan_every: bool,
    pub close_env: bool,
    pub post_quantum_integrity: bool,
    pub _reserved: [u8; 1],
    pub hooks: Handle<crate::run_hooks::RLMeshRunHooks>,
    pub suites: *const *const std::ffi::c_char,
    pub suites_len: usize,
}
// Stable allocations hold the local envs a Binding<'static> borrows. Only
// the binding touches them; it drops first, then the gates stop and drain
// detached callbacks before the state is released.
enum Backing {
    None,
    Server(Arc<crate::env_server::Served>),
    Env {
        ptr: *mut BorrowedEnv,
        _claim: Claim,
    },
    Vector {
        ptr: *mut BorrowedVectorEnv,
        _claim: Claim,
    },
    Factory(*mut FactoryBorrow),
}
// These pointers own Send allocations, driven only under the binding's lock.
unsafe impl Send for Backing {}
impl Backing {
    unsafe fn new(t: RLMeshEnvTarget) -> Result<Self, CapiError> {
        Ok(match t.kind {
            5 => {
                let env = unsafe { Handle::of(t.handle.cast::<RLMeshEnv>()) };
                let h = env.require("env")?;
                let claim = Claim::new(&h.leased)?;
                Self::Env {
                    ptr: Box::into_raw(Box::new(BorrowedEnv {
                        inner: Arc::clone(&h.inner),
                        stopped: Arc::new(AtomicBool::new(false)),
                    })),
                    _claim: claim,
                }
            }
            6 => {
                let env = unsafe { Handle::of(t.handle.cast::<RLMeshVectorEnv>()) };
                let h = env.require("vector env")?;
                let claim = Claim::new(&h.leased)?;
                Self::Vector {
                    ptr: Box::into_raw(Box::new(BorrowedVectorEnv {
                        inner: Arc::clone(&h.inner),
                        stopped: Arc::new(AtomicBool::new(false)),
                    })),
                    _claim: claim,
                }
            }
            2 => Self::Server(crate::env_server::require(&unsafe {
                Handle::of(t.handle.cast())
            })?),
            7 => Self::Factory(Box::into_raw(Box::new(borrow_factory(&unsafe {
                Handle::of(t.handle.cast())
            })?))),
            _ => Self::None,
        })
    }
    fn scope(&self) -> Option<Scope> {
        if let Self::Factory(p) = self {
            Some(unsafe { FactoryBorrow::scope_static(*p) })
        } else {
            None
        }
    }
    unsafe fn target(&self, t: RLMeshEnvTarget) -> Result<rlmesh::EnvTarget<'static>, CapiError> {
        match self {
            Self::Env { ptr: p, .. } => Ok(unsafe { &mut **p }.into()),
            Self::Vector { ptr: p, .. } => Ok(rlmesh::EnvTarget::vector(unsafe { &mut **p })),
            Self::Factory(p) => Ok(unsafe { FactoryBorrow::target_static(*p) }),
            // SAFETY: the binding drops before this backing, which holds the server.
            Self::Server(s) => Ok(unsafe { &*Arc::as_ptr(s) }.server().into()),
            Self::None => match t.kind {
                1 => Ok(unsafe { ffi::text(t.address) }?
                    .ok_or_else(|| CapiError::invalid_arg("null address"))?
                    .into()),
                _ => Err(CapiError::invalid_arg("invalid or unsupported env target")),
            },
        }
    }
}
impl Drop for Backing {
    fn drop(&mut self) {
        match self {
            Self::None | Self::Server(_) => {}
            Self::Env { ptr: p, .. } => {
                let e = unsafe { Box::from_raw(*p) };
                e.stopped.store(true, Ordering::Release);
                e.finish(false);
            }
            Self::Vector { ptr: p, .. } => {
                let e = unsafe { Box::from_raw(*p) };
                e.stopped.store(true, Ordering::Release);
                e.finish(false);
            }
            Self::Factory(p) => drop(unsafe { Box::from_raw(*p) }),
        }
    }
}
struct HooksBox(*mut crate::run_hooks::BoundHooks);
// SAFETY: BoundHooks is Send; only the binding (under its lock) touches it.
unsafe impl Send for HooksBox {}
impl Drop for HooksBox {
    fn drop(&mut self) {
        drop(unsafe { Box::from_raw(self.0) });
    }
}
struct State {
    binding: Option<rlmesh::Binding<'static>>,
    backing: Backing,
    _hooks: Option<HooksBox>,
    _model: Option<Box<crate::model_api::RLMeshModel>>,
}
impl Drop for State {
    fn drop(&mut self) {
        let _scope = self.backing.scope();
        drop(self.binding.take());
    }
}
/// A call holds the binding while it runs, so freeing the handle in a callback of that call is
/// safe: the call releases it on its way out.
pub struct RLMeshBinding(Arc<Bound>);
struct Bound {
    state: Arc<Mutex<State>>,
    done: AtomicBool,
}
fn require(p: &Handle<RLMeshBinding>) -> Result<Arc<Bound>, CapiError> {
    Ok(Arc::clone(&p.require("binding")?.0))
}
fn with<R>(
    p: &Handle<RLMeshBinding>,
    f: impl FnOnce(&mut rlmesh::Binding<'static>) -> Result<R, CapiError>,
) -> Result<R, CapiError> {
    let h = require(p)?;
    with_state(&h.state, |b| {
        let result = f(b);
        h.done.store(b.done(), Ordering::Release);
        result
    })
}
fn with_state<R, E: From<rlmesh::Error>>(
    state: &Mutex<State>,
    f: impl FnOnce(&mut rlmesh::Binding<'static>) -> Result<R, E>,
) -> Result<R, E> {
    let mut state = state
        .try_lock()
        .map_err(|_| rlmesh::Error::Runtime("a binding operation is already active".into()))?;
    let _scope = state.backing.scope();
    f(state
        .binding
        .as_mut()
        .expect("a live C binding owns its facade"))
}
pub(crate) struct BindingRender(Weak<Mutex<State>>);
impl BindingRender {
    pub(crate) fn call(&self) -> rlmesh::Result<rlmesh::Value> {
        let state = self
            .0
            .upgrade()
            .ok_or_else(|| rlmesh::Error::Runtime("the binding has been freed".into()))?;
        with_state(&state, rlmesh::Binding::render)
    }
}
pub(crate) fn render_source(p: &Handle<RLMeshBinding>) -> Result<BindingRender, CapiError> {
    let h = require(p)?;
    Ok(BindingRender(Arc::downgrade(&h.state)))
}
pub(crate) fn read(
    p: &Handle<RLMeshBinding>,
    observation: &rlmesh::Value,
    item: &rlmesh::ReadItem,
) -> Result<rlmesh::Value, CapiError> {
    with(p, |b| Ok(b.read(observation, item.clone())?))
}
pub(crate) fn frame_sources(
    p: &Handle<RLMeshBinding>,
) -> Result<(Vec<String>, Option<String>, bool), CapiError> {
    with(p, |b| {
        let sources = b.frame_sources()?;
        Ok((
            sources.roles,
            sources.render_label,
            sources.render.is_some(),
        ))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_bind(
    m: RLMeshModelTarget,
    e: RLMeshEnvTarget,
    o: *const RLMeshBindOptions,
    out: Out<*mut RLMeshBinding>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let mut options = rlmesh::BindOptions::default();
        let mut hooks = None;
        if let Some(o) = unsafe { sizing::read(o, "RLMeshBindOptions") }? {
            if o._reserved != [0; 1] {
                return Err(CapiError::type_error("reserved bind bytes must be zero"));
            }
            options.close_env = o.close_env;
            options.replan_every = ffi::given(o.has_replan_every, o.replan_every);
            options.suites = unsafe { ffi::suites(o.suites, o.suites_len) }?;
            options.post_quantum_integrity = o.post_quantum_integrity;
            if let Some(held) = crate::run_hooks::hold(&o.hooks) {
                let bound = HooksBox(Box::into_raw(Box::new(crate::run_hooks::BoundHooks(held))));
                // SAFETY: the box outlives the binding (State drops it after).
                options.hooks = Some(unsafe { &mut *bound.0 });
                hooks = Some(bound);
            }
        }
        let model = unsafe { crate::run_api::model(m) }?;
        // SAFETY: the box does not move, and State drops it after the binding.
        let target = unsafe { crate::run_api::target(&model) };
        let backing = unsafe { Backing::new(e) }?;
        let _scope = backing.scope();
        let binding = rlmesh::bind(target, unsafe { backing.target(e) }?, options)?;
        let bound = Bound {
            done: AtomicBool::new(binding.done()),
            state: Arc::new(Mutex::new(State {
                binding: Some(binding),
                backing,
                _hooks: hooks,
                _model: model,
            })),
        };
        out.give(RLMeshBinding(Arc::new(bound)))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_binding_reset(
    p: Handle<RLMeshBinding>,
    seed: *const i64,
    options: Handle<RLMeshValue>,
    obs: Out<*mut RLMeshValue>,
    info: Out<*mut RLMeshValue>,
) -> RLMeshStatus {
    guard(|| {
        obs.clear()?;
        info.clear()?;
        let options = ffi::dict(options)?;
        let (v, i) = with(&p, |b| {
            Ok(b.reset(unsafe { seed.as_ref() }.copied(), options.as_ref())?)
        })?;
        obs.give(RLMeshValue::new(v))?;
        info.give(RLMeshValue::new(rlmesh::Value::Dict(i)))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_binding_step(
    p: Handle<RLMeshBinding>,
    action: Handle<RLMeshValue>,
    obs: Out<*mut RLMeshValue>,
    reward: Out<f64>,
    terminated: Out<bool>,
    truncated: Out<bool>,
    info: Out<*mut RLMeshValue>,
) -> RLMeshStatus {
    guard(|| {
        obs.clear()?;
        info.clear()?;
        if reward.is_null() || terminated.is_null() || truncated.is_null() {
            return Err(CapiError::invalid_arg("null step output"));
        }
        let action = action.get().map(|action| action.value().clone());
        let (v, r, t, u, i) = with(&p, |b| Ok(b.step(action)?))?;
        obs.give(RLMeshValue::new(v))?;
        reward.write(r)?;
        terminated.write(t)?;
        truncated.write(u)?;
        info.give(RLMeshValue::new(rlmesh::Value::Dict(i)))
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_binding_done(p: Handle<RLMeshBinding>, out: Out<bool>) -> RLMeshStatus {
    guard(|| out.write(p.require("binding")?.0.done.load(Ordering::Acquire)))
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_binding_contract(
    p: Handle<RLMeshBinding>,
    out: Out<*mut RLMeshEnvContract>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let c = with(&p, |b| Ok(b.contract().clone()))?;
        out.give(RLMeshEnvContract::new(
            rlmesh::binding::env_contract_to_wire(&c)?,
        ))
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_binding_num_envs(p: Handle<RLMeshBinding>, out: Out<u64>) -> RLMeshStatus {
    guard(|| {
        let n = with(&p, |b| Ok(b.num_envs()))?;
        out.write(n)
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_binding_render_mode(
    p: Handle<RLMeshBinding>,
    out: Out<RLMeshBytes>,
) -> RLMeshStatus {
    guard(|| {
        out.check()?;
        let mode = with(&p, |b| Ok(b.render_mode().to_string()))?;
        ffi::bytes(out, mode)
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_binding_render(
    p: Handle<RLMeshBinding>,
    out: Out<*mut RLMeshValue>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let frame = with(&p, |b| Ok(b.render()?))?;
        out.give(RLMeshValue::new(frame))
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_binding_close(p: Handle<RLMeshBinding>) -> RLMeshStatus {
    guard(|| with(&p, |b| Ok(b.close()?)))
}
crate::abi::free!(rlmesh_binding_free, RLMeshBinding);
