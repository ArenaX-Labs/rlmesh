#![allow(unsafe_code)]
use crate::abi::{
    sizing,
    status::{CapiError, RLMeshStatus, guard},
};
use crate::border::{Handle, Out};
use crate::cancel::RLMeshExtCancelToken;
use crate::env_api::{BorrowedEnv, BorrowedVectorEnv, Claim, RLMeshEnv, RLMeshVectorEnv};
use crate::env_factory::{RLMeshEnvFactory, borrow_factory};
use crate::env_server::RLMeshEnvServer;
use crate::ffi;
use crate::model_api::{RLMeshModel, require};
use crate::run_hooks::{self, RLMeshRunHooks};
use crate::run_results::{self, RLMeshRunResult};
use std::ffi::{c_char, c_void};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshModelTarget {
    pub kind: i32,
    pub handle: *const c_void,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshEnvTarget {
    pub kind: i32,
    pub handle: *const c_void,
    pub address: *const c_char,
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_model_target(p: Handle<RLMeshModel>) -> RLMeshModelTarget {
    RLMeshModelTarget {
        kind: 1,
        handle: p.as_ptr().cast(),
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_address_target(p: *const c_char) -> RLMeshEnvTarget {
    RLMeshEnvTarget {
        kind: 1,
        handle: std::ptr::null(),
        address: p,
    }
}
macro_rules! target {
    ($f:ident,$ty:ty,$kind:expr) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $f(p: Handle<$ty>) -> RLMeshEnvTarget {
            RLMeshEnvTarget {
                kind: $kind,
                handle: p.as_ptr().cast(),
                address: std::ptr::null(),
            }
        }
    };
}
target!(rlmesh_env_server_target, RLMeshEnvServer, 2);
target!(rlmesh_env_target, RLMeshEnv, 5);
target!(rlmesh_vector_env_target, RLMeshVectorEnv, 6);
target!(rlmesh_env_factory_target, RLMeshEnvFactory, 7);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshRunOptions {
    pub struct_size: usize,
    pub seeds: *const i64,
    pub seeds_len: usize,
    pub hooks: Handle<RLMeshRunHooks>,
    pub cancel: Handle<RLMeshExtCancelToken>,
    pub episodes: u64,
    pub max_episode_steps: u64,
    pub max_episode_seconds: f64,
    pub trial_index_base: u64,
    pub has_episodes: bool,
    pub has_max_episode_steps: bool,
    pub has_max_episode_seconds: bool,
    pub close_env: bool,
    pub has_trust_entrypoints: bool,
    pub trust_entrypoints: bool,
    pub post_quantum_integrity: bool,
    pub _reserved: [u8; 1],
    pub instruction: *const c_char,
    pub clock: *const crate::clock::RLMeshClock,
    pub suites: *const *const c_char,
    pub suites_len: usize,
}
type HeldHooks = Arc<Mutex<run_hooks::Hooks>>;
unsafe fn options(
    p: *const RLMeshRunOptions,
) -> Result<(rlmesh::RunOptions<'static>, Option<HeldHooks>), CapiError> {
    let mut r = rlmesh::RunOptions::default();
    let mut hooks = None;
    if let Some(o) = unsafe { sizing::read(p, "RLMeshRunOptions") }? {
        if o._reserved != [0; 1] {
            return Err(CapiError::type_error(
                "reserved run option bytes must be zero",
            ));
        }
        r.episodes = ffi::given(o.has_episodes, o.episodes);
        r.seeds = if o.seeds.is_null() {
            if o.seeds_len != 0 {
                return Err(CapiError::invalid_arg("null seeds with nonzero length"));
            }
            None
        } else {
            Some(unsafe { crate::spaces::slice_arg(o.seeds, o.seeds_len, "seeds") }?.to_vec())
        };
        r.max_episode_steps = ffi::given(o.has_max_episode_steps, o.max_episode_steps);
        r.max_episode = ffi::given(o.has_max_episode_seconds, o.max_episode_seconds)
            .map(rlmesh::binding::max_episode_from_secs)
            .transpose()?;
        r.close_env = o.close_env;
        r.trust_entrypoints = o.has_trust_entrypoints.then_some(o.trust_entrypoints);
        r.clock = unsafe { crate::clock::read(o.clock) }?.map(Into::into);
        r.suites = unsafe { ffi::suites(o.suites, o.suites_len) }?;
        r.post_quantum_integrity = o.post_quantum_integrity;
        r.instruction = unsafe { ffi::text(o.instruction) }?;
        r.trial_index_base = o.trial_index_base;
        r.cancel = o.cancel.get().map(|c| c.0.clone());
        hooks = run_hooks::hold(&o.hooks);
    }
    Ok((r, hooks))
}
/// Held for as long as the run or binding lives; `None` is random.
pub(crate) unsafe fn model(t: RLMeshModelTarget) -> Result<Option<Box<RLMeshModel>>, CapiError> {
    match t.kind {
        1 => Ok(Some(Box::new(
            require(&unsafe { Handle::of(t.handle.cast()) })?.clone(),
        ))),
        3 => Ok(None),
        _ => Err(CapiError::invalid_arg(
            "invalid or unsupported model target",
        )),
    }
}
/// # Safety
/// `model` outlives the target.
pub(crate) unsafe fn target<'a>(model: &Option<Box<RLMeshModel>>) -> rlmesh::ModelTarget<'a> {
    match model {
        Some(model) => unsafe { &*std::ptr::from_ref(&**model) }.target(),
        None => rlmesh::RANDOM_SAMPLE.into(),
    }
}
pub(crate) unsafe fn with_env<R>(
    t: RLMeshEnvTarget,
    f: impl FnOnce(rlmesh::EnvTarget<'_>) -> Result<R, CapiError>,
) -> Result<R, CapiError> {
    match t.kind {
        1 => f(unsafe { ffi::text(t.address) }?
            .ok_or_else(|| CapiError::invalid_arg("null address"))?
            .into()),
        2 => f(
            crate::env_server::require(&unsafe { Handle::of(t.handle.cast()) })?
                .server()
                .into(),
        ),
        5 => {
            let env = unsafe { Handle::of(t.handle.cast::<RLMeshEnv>()) };
            let h = env.require("env")?;
            let _claim = Claim::new(&h.leased)?;
            let mut env = BorrowedEnv {
                inner: Arc::clone(&h.inner),
                stopped: Arc::new(AtomicBool::new(false)),
            };
            let result = f((&mut env).into());
            env.stopped.store(true, Ordering::Release);
            env.finish(false);
            result
        }
        6 => {
            let env = unsafe { Handle::of(t.handle.cast::<RLMeshVectorEnv>()) };
            let h = env.require("vector env")?;
            let _claim = Claim::new(&h.leased)?;
            let mut env = BorrowedVectorEnv {
                inner: Arc::clone(&h.inner),
                stopped: Arc::new(AtomicBool::new(false)),
            };
            let result = f(rlmesh::EnvTarget::vector(&mut env));
            env.stopped.store(true, Ordering::Release);
            env.finish(false);
            result
        }
        7 => {
            let mut factory = borrow_factory(&unsafe { Handle::of(t.handle.cast()) })?;
            let _scope = factory.scope();
            f(factory.target())
        }
        _ => Err(CapiError::invalid_arg("invalid or unsupported env target")),
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_run(
    model_target: RLMeshModelTarget,
    env: RLMeshEnvTarget,
    p: *const RLMeshRunOptions,
    out: Out<*mut RLMeshRunResult>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let held = unsafe { model(model_target) }?;
        let (opts, hooks) = unsafe { options(p) }?;
        let token = opts.cancel.clone().unwrap_or_default();
        let mut hooks = hooks.as_deref().map(run_hooks::lock).transpose()?;
        let options = rlmesh::RunOptions {
            hooks: hooks.as_deref_mut().map(|h| h as &mut dyn rlmesh::RunHooks),
            cancel: Some(token.clone()),
            ..opts
        };
        let result = rlmesh::binding::interruptible(&token, || unsafe {
            with_env(env, |e| Ok(rlmesh::run(target(&held), e, options)?))
        })?;
        run_results::output(out, result)
    })
}
