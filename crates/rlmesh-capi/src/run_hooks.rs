#![allow(unsafe_code)]
use crate::abi::{
    sizing,
    status::{CapiError, RLMeshStatus, guard, guard_ptr, guard_value},
};
use crate::contract::RLMeshEnvContract;
use crate::ffi;
use crate::run_results::{RLMeshEpisodeResult, RLMeshRunResult};
use crate::value::handle::{RLMeshValue, value_ref, write_out};
use rlmesh::{Flow, RunContext, RunHooks, StepEvent, Value};
use std::ffi::{c_char, c_void};
use std::sync::{Arc, Mutex, MutexGuard};
#[derive(Clone)]
pub struct RLMeshRunContext(pub(crate) Arc<dyn RunContext>);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_run_context_clone(
    p: *const RLMeshRunContext,
) -> *mut RLMeshRunContext {
    guard_ptr(|| {
        Ok(Box::into_raw(Box::new(
            unsafe { p.as_ref() }
                .ok_or_else(|| CapiError::invalid_arg("null context"))?
                .clone(),
        )))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_run_context_free(p: *mut RLMeshRunContext) {
    guard_value((), || {
        if !p.is_null() {
            drop(unsafe { Box::from_raw(p) });
        }
    });
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_run_context_contract(
    p: *const RLMeshRunContext,
    out: *mut *mut RLMeshEnvContract,
) -> RLMeshStatus {
    guard(|| {
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, std::ptr::null_mut())
        }?;
        let context = unsafe { p.as_ref() }
            .ok_or_else(|| CapiError::invalid_arg("null context"))?
            .clone();
        let c = context.0.contract()?;
        if let Some(c) = c {
            unsafe {
                /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
                write_out(
                    out,
                    Box::into_raw(Box::new(RLMeshEnvContract::new(
                        rlmesh::binding::env_contract_to_wire(&c)?,
                    ))),
                )
            }?;
        }
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_run_context_num_envs(
    p: *const RLMeshRunContext,
    out: *mut u64,
) -> RLMeshStatus {
    guard(|| {
        if out.is_null() {
            return Err(CapiError::invalid_arg("null out"));
        }
        let context = unsafe { p.as_ref() }
            .ok_or_else(|| CapiError::invalid_arg("null context"))?
            .clone();
        let num_envs = context.0.num_envs()?;
        // SAFETY: the FFI caller supplies valid writable output storage.
        unsafe { write_out(out, num_envs) }
    })
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshStepEvent {
    pub struct_size: usize,
    pub episode: i64,
    pub has_seed: bool,
    pub seed: i64,
    pub step: i64,
    pub observation: *const RLMeshValue,
    pub action: *const RLMeshValue,
    pub reward: f64,
    pub terminated: bool,
    pub truncated: bool,
    pub info: *const RLMeshValue,
    pub predict_ms: f64,
    pub step_ms: f64,
    pub context: *const RLMeshRunContext,
    pub final_observation: *const RLMeshValue,
}
unsafe fn event(p: *const RLMeshStepEvent) -> Result<StepEvent, CapiError> {
    let e = unsafe { sizing::read(p, "RLMeshStepEvent") }?
        .ok_or_else(|| CapiError::invalid_arg("null event"))?;
    Ok(StepEvent {
        episode: e.episode,
        seed: e.has_seed.then_some(e.seed),
        step: e.step,
        observation: unsafe {
            // SAFETY: the FFI contract supplies live handles and writable output storage.
            value_ref(e.observation)
        }?
        .clone(),
        action: unsafe {
            // SAFETY: the FFI contract supplies live handles and writable output storage.
            value_ref(e.action)
        }?
        .clone(),
        reward: e.reward,
        terminated: e.terminated,
        truncated: e.truncated,
        info: unsafe {
            // SAFETY: the FFI contract supplies live handles and writable output storage.
            value_ref(e.info)
        }?
        .as_dict()?
        .clone(),
        predict_ms: e.predict_ms,
        step_ms: e.step_ms,
        final_observation: if e.final_observation.is_null() {
            None
        } else {
            Some(
                unsafe {
                    // SAFETY: the FFI contract supplies live handles and writable output storage.
                    value_ref(e.final_observation)
                }?
                .clone(),
            )
        },
        read: {
            let context = unsafe { e.context.as_ref() }.cloned();
            let observation = unsafe {
                // SAFETY: the FFI contract supplies live handles and writable output storage.
                value_ref(e.observation)
            }?
            .clone();
            Arc::new(move |item| {
                context
                    .as_ref()
                    .ok_or_else(|| rlmesh::Error::Runtime("event has no read context".into()))?
                    .0
                    .read(&observation, item)
            })
        },
    })
}
/// What a hook asks of its run.
pub struct RLMeshFlow(Flow);
macro_rules! ask {
    ($name:ident, $flow:ident) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            flow: *mut RLMeshFlow,
            reason: *const c_char,
        ) -> RLMeshStatus {
            guard(|| {
                let flow =
                    unsafe { flow.as_mut() }.ok_or_else(|| CapiError::invalid_arg("null flow"))?;
                flow.0 = Flow::$flow(unsafe { ffi::text(reason) }?);
                Ok(())
            })
        }
    };
}
ask!(rlmesh_flow_end_episode, EndEpisode);
ask!(rlmesh_flow_stop, Stop);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshRunHooksVtable {
    pub struct_size: usize,
    pub on_run_start:
        Option<unsafe extern "C" fn(*mut c_void, *const RLMeshRunContext, *mut RLMeshFlow) -> i32>,
    pub on_episode_start:
        Option<unsafe extern "C" fn(*mut c_void, i64, *const i64, *mut RLMeshFlow) -> i32>,
    pub on_step:
        Option<unsafe extern "C" fn(*mut c_void, *const RLMeshStepEvent, *mut RLMeshFlow) -> i32>,
    pub on_episode_end: Option<
        unsafe extern "C" fn(*mut c_void, *const RLMeshEpisodeResult, *mut RLMeshFlow) -> i32,
    >,
    pub on_run_end: Option<unsafe extern "C" fn(*mut c_void, *const RLMeshRunResult) -> i32>,
    pub free_user_data: Option<unsafe extern "C" fn(*mut c_void)>,
}
/// A run, a binding and each call hold the hooks, so freeing the handle in one of them is safe.
pub struct RLMeshRunHooks(Arc<Mutex<Hooks>>);
pub(crate) struct Hooks {
    v: RLMeshRunHooksVtable,
    user: usize,
    context: Option<RLMeshRunContext>,
    native: Option<Box<dyn RunHooks>>,
    /// What `on_run_start` or `on_episode_end` asked, until the run takes it.
    asked: Flow,
}
impl Drop for Hooks {
    fn drop(&mut self) {
        if let Some(f) = self.v.free_user_data {
            unsafe { f(self.user as *mut c_void) }
        }
    }
}
fn callback(s: i32) -> rlmesh::Result<()> {
    if s == 0 {
        Ok(())
    } else {
        Err(ffi::callback_error("hook", s))
    }
}
fn asking(call: impl FnOnce(*mut RLMeshFlow) -> i32) -> rlmesh::Result<Flow> {
    let mut flow = RLMeshFlow(Flow::Continue);
    let _callback_frame = crate::abi::status::CallbackFrame::enter();
    callback(call(&mut flow))?;
    Ok(flow.0)
}
fn stopping(hook: &str, call: impl FnOnce(*mut RLMeshFlow) -> i32) -> rlmesh::Result<Flow> {
    match asking(call)? {
        Flow::EndEpisode(_) => Err(rlmesh::Error::Runtime(format!(
            "{hook} cannot end an episode: end one from on_episode_start or on_step, or stop \
             the run"
        ))),
        flow => Ok(flow),
    }
}
impl RunHooks for Hooks {
    fn on_run_start(&mut self, context: Arc<dyn RunContext>) -> rlmesh::Result<()> {
        if let Some(h) = &mut self.native {
            return h.on_run_start(context);
        }
        self.context = Some(RLMeshRunContext(context));
        if let Some(f) = self.v.on_run_start {
            let context = self.context.as_ref().expect("context was just installed");
            self.asked = stopping("on_run_start", |flow| unsafe {
                f(self.user as *mut c_void, context, flow)
            })?;
        }
        Ok(())
    }
    fn on_episode_start(&mut self, e: i64, s: Option<i64>) -> rlmesh::Result<Flow> {
        if let Some(h) = &mut self.native {
            return h.on_episode_start(e, s);
        }
        let Some(f) = self.v.on_episode_start else {
            return Ok(Flow::Continue);
        };
        let seed = s.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
        asking(|flow| unsafe { f(self.user as *mut c_void, e, seed, flow) })
    }
    fn on_step(&mut self, e: &StepEvent) -> rlmesh::Result<Flow> {
        if let Some(h) = &mut self.native {
            return h.on_step(e);
        }
        let Some(f) = self.v.on_step else {
            return Ok(Flow::Continue);
        };
        let obs = RLMeshValue::new(e.observation.clone());
        let action = RLMeshValue::new(e.action.clone());
        let info = RLMeshValue::new(Value::Dict(e.info.clone()));
        let final_observation = e.final_observation.clone().map(RLMeshValue::new);
        let lent = RLMeshStepEvent {
            struct_size: std::mem::size_of::<RLMeshStepEvent>(),
            episode: e.episode,
            has_seed: e.seed.is_some(),
            seed: e.seed.unwrap_or_default(),
            step: e.step,
            observation: &obs,
            action: &action,
            reward: e.reward,
            terminated: e.terminated,
            truncated: e.truncated,
            info: &info,
            predict_ms: e.predict_ms,
            step_ms: e.step_ms,
            context: self
                .context
                .as_ref()
                .map_or(std::ptr::null(), std::ptr::from_ref),
            final_observation: final_observation
                .as_ref()
                .map_or(std::ptr::null(), std::ptr::from_ref),
        };
        asking(|flow| unsafe { f(self.user as *mut c_void, &lent, flow) })
    }
    fn on_episode_end(&mut self, e: &rlmesh::EpisodeResult) -> rlmesh::Result<()> {
        if let Some(h) = &mut self.native {
            return h.on_episode_end(e);
        }
        if let Some(f) = self.v.on_episode_end {
            let end_reason = e.end_reason.as_deref().map(ffi::lent_text);
            let lent = RLMeshEpisodeResult::from_core(e, end_reason.as_deref());
            self.asked = stopping("on_episode_end", |flow| unsafe {
                f(self.user as *mut c_void, &lent, flow)
            })?;
        }
        Ok(())
    }
    fn on_run_end(&mut self, r: &rlmesh::RunResult) -> rlmesh::Result<()> {
        if let Some(h) = &mut self.native {
            return h.on_run_end(r);
        }
        if let Some(f) = self.v.on_run_end {
            let _callback_frame = crate::abi::status::CallbackFrame::enter();
            callback(unsafe { f(self.user as *mut c_void, &RLMeshRunResult::new(r.clone())) })?;
        }
        Ok(())
    }
    fn take_flow(&mut self) -> Flow {
        match &mut self.native {
            Some(h) => h.take_flow(),
            None => std::mem::take(&mut self.asked),
        }
    }
}
pub(crate) struct BoundHooks(pub(crate) Arc<Mutex<Hooks>>);
impl BoundHooks {
    fn call<R>(&mut self, f: impl FnOnce(&mut Hooks) -> rlmesh::Result<R>) -> rlmesh::Result<R> {
        f(&mut *lock(&self.0)?)
    }
}
impl RunHooks for BoundHooks {
    fn on_run_start(&mut self, context: Arc<dyn RunContext>) -> rlmesh::Result<()> {
        self.call(|h| h.on_run_start(context))
    }
    fn on_episode_start(&mut self, episode: i64, seed: Option<i64>) -> rlmesh::Result<Flow> {
        self.call(|h| h.on_episode_start(episode, seed))
    }
    fn on_step(&mut self, event: &StepEvent) -> rlmesh::Result<Flow> {
        self.call(|h| h.on_step(event))
    }
    fn on_episode_end(&mut self, result: &rlmesh::EpisodeResult) -> rlmesh::Result<()> {
        self.call(|h| h.on_episode_end(result))
    }
    fn on_run_end(&mut self, result: &rlmesh::RunResult) -> rlmesh::Result<()> {
        self.call(|h| h.on_run_end(result))
    }
    fn take_flow(&mut self) -> Flow {
        self.call(|h| Ok(h.take_flow())).unwrap_or_default()
    }
}
pub(crate) unsafe fn hold(p: *const RLMeshRunHooks) -> Option<Arc<Mutex<Hooks>>> {
    unsafe { p.as_ref() }.map(|h| Arc::clone(&h.0))
}
pub(crate) fn lock(hooks: &Mutex<Hooks>) -> rlmesh::Result<MutexGuard<'_, Hooks>> {
    hooks
        .try_lock()
        .map_err(|_| rlmesh::Error::Runtime("run hooks are already active".into()))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_run_hooks_new(
    v: *const RLMeshRunHooksVtable,
    user: *mut c_void,
    out: *mut *mut RLMeshRunHooks,
) -> RLMeshStatus {
    guard(|| {
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, std::ptr::null_mut())
        }?;
        let v = unsafe { sizing::read(v, "RLMeshRunHooksVtable") }?
            .ok_or_else(|| CapiError::invalid_arg("null vtable"))?;
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(
                out,
                Box::into_raw(Box::new(RLMeshRunHooks(Arc::new(Mutex::new(Hooks {
                    v,
                    user: user as usize,
                    context: None,
                    native: None,
                    asked: Flow::Continue,
                }))))),
            )
        }
    })
}
pub(crate) fn native(hooks: Box<dyn RunHooks>) -> RLMeshRunHooks {
    RLMeshRunHooks(Arc::new(Mutex::new(Hooks {
        v: RLMeshRunHooksVtable {
            struct_size: std::mem::size_of::<RLMeshRunHooksVtable>(),
            on_run_start: None,
            on_episode_start: None,
            on_step: None,
            on_episode_end: None,
            on_run_end: None,
            free_user_data: None,
        },
        user: 0,
        context: None,
        native: Some(hooks),
        asked: Flow::Continue,
    })))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_run_hooks_free(p: *mut RLMeshRunHooks) {
    guard_value((), || {
        if !p.is_null() {
            drop(unsafe { Box::from_raw(p) });
        }
    });
}
fn require(p: *const RLMeshRunHooks) -> Result<Arc<Mutex<Hooks>>, CapiError> {
    unsafe { hold(p) }.ok_or_else(|| CapiError::invalid_arg("null hooks"))
}
/// Runs one hook for a caller that drives them itself, leaving what it asks in `out`.
unsafe fn drive(
    p: *mut RLMeshRunHooks,
    out: *mut RLMeshFlow,
    call: impl FnOnce(&mut Hooks) -> Result<Flow, CapiError>,
) -> RLMeshStatus {
    guard(|| {
        let hooks = require(p)?;
        let asked = call(&mut *lock(&hooks)?)?;
        if let Some(out) = unsafe { out.as_mut() } {
            out.0 = asked;
        }
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_run_hooks_on_run_start(
    p: *mut RLMeshRunHooks,
    c: *const RLMeshRunContext,
    out: *mut RLMeshFlow,
) -> RLMeshStatus {
    unsafe {
        drive(p, out, |hooks| {
            let context = c
                .as_ref()
                .ok_or_else(|| CapiError::invalid_arg("null context"))?;
            hooks.on_run_start(Arc::clone(&context.0))?;
            Ok(hooks.take_flow())
        })
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_run_hooks_on_episode_start(
    p: *mut RLMeshRunHooks,
    e: i64,
    s: *const i64,
    out: *mut RLMeshFlow,
) -> RLMeshStatus {
    unsafe {
        drive(p, out, |hooks| {
            Ok(hooks.on_episode_start(e, s.as_ref().copied())?)
        })
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_run_hooks_on_step(
    p: *mut RLMeshRunHooks,
    e: *const RLMeshStepEvent,
    out: *mut RLMeshFlow,
) -> RLMeshStatus {
    unsafe {
        drive(p, out, |hooks| {
            let core = event(e)?;
            hooks.context = (*e).context.as_ref().cloned();
            Ok(hooks.on_step(&core)?)
        })
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_run_hooks_on_episode_end(
    p: *mut RLMeshRunHooks,
    e: *const RLMeshEpisodeResult,
    out: *mut RLMeshFlow,
) -> RLMeshStatus {
    unsafe {
        drive(p, out, |hooks| {
            hooks.on_episode_end(&RLMeshEpisodeResult::read(e)?)?;
            Ok(hooks.take_flow())
        })
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_run_hooks_on_run_end(
    p: *mut RLMeshRunHooks,
    r: *const RLMeshRunResult,
) -> RLMeshStatus {
    guard(|| {
        let hooks = require(p)?;
        lock(&hooks)?
            .on_run_end(unsafe {
                // SAFETY: the FFI contract supplies live handles and writable output storage.
                crate::run_results::require(r)
            }?)
            .map_err(Into::into)
    })
}
