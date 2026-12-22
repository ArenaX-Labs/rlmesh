#![allow(unsafe_code)]
use crate::abi::{
    sizing,
    status::{CapiError, RLMeshStatus, guard, guard_value},
};
use crate::ffi;
use crate::space_handle::RLMeshSpace;
use crate::value::handle::{RLMeshValue, write_out};
use rlmesh::spaces::Space;
use rlmesh::{Env, Error, InfoDict, Metadata, Value, VectorEnv, VectorSeed};
use std::ffi::{c_char, c_void};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

type Reset = unsafe extern "C" fn(
    *mut c_void,
    *const i64,
    *const RLMeshValue,
    *mut *mut RLMeshValue,
    *mut *mut RLMeshValue,
) -> i32;
type Step = unsafe extern "C" fn(
    *mut c_void,
    *const RLMeshValue,
    *mut *mut RLMeshValue,
    *mut f64,
    *mut bool,
    *mut bool,
    *mut *mut RLMeshValue,
) -> i32;
type VectorReset = unsafe extern "C" fn(
    *mut c_void,
    *const i64,
    usize,
    *const RLMeshValue,
    *mut *mut RLMeshValue,
    *mut *mut RLMeshValue,
) -> i32;
type VectorStep = unsafe extern "C" fn(
    *mut c_void,
    *const RLMeshValue,
    *mut *mut RLMeshValue,
    *mut f64,
    *mut bool,
    *mut bool,
    *mut *mut RLMeshValue,
) -> i32;
type Plan = unsafe extern "C" fn(*mut c_void, *const *const RLMeshValue, usize) -> i32;
type Render = unsafe extern "C" fn(*mut c_void, *mut *mut RLMeshValue) -> i32;
type Close = unsafe extern "C" fn(*mut c_void) -> i32;
type Free = unsafe extern "C" fn(*mut c_void);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshEnvVtable {
    pub struct_size: usize,
    pub reset: Option<Reset>,
    pub step: Option<Step>,
    pub plan: Option<Plan>,
    pub render: Option<Render>,
    pub close: Option<Close>,
    pub free_user_data: Option<Free>,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshVectorEnvVtable {
    pub struct_size: usize,
    pub reset: Option<VectorReset>,
    pub step: Option<VectorStep>,
    pub render: Option<Render>,
    pub close: Option<Close>,
    pub free_user_data: Option<Free>,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshEnvAttributes {
    pub struct_size: usize,
    pub observation_space: *const RLMeshSpace,
    pub action_space: *const RLMeshSpace,
    pub render_mode: *const c_char,
    pub metadata: *const RLMeshValue,
    pub id: *const c_char,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshVectorEnvAttributes {
    pub struct_size: usize,
    pub num_envs: u64,
    pub single_observation_space: *const RLMeshSpace,
    pub single_action_space: *const RLMeshSpace,
    pub render_mode: *const c_char,
    pub metadata: *const RLMeshValue,
    pub id: *const c_char,
}
#[derive(Clone)]
struct Attributes {
    obs: Space,
    act: Space,
    render_mode: Option<String>,
    metadata: Option<Metadata>,
    id: Option<String>,
}
unsafe fn attributes(
    obs: *const RLMeshSpace,
    act: *const RLMeshSpace,
    render_mode: *const c_char,
    metadata: *const RLMeshValue,
    id: *const c_char,
) -> Result<Attributes, CapiError> {
    let obs = unsafe { obs.as_ref() }
        .ok_or_else(|| CapiError::type_error("env must have 'observation_space'"))?
        .0
        .clone();
    let act = unsafe { act.as_ref() }
        .ok_or_else(|| CapiError::type_error("env must have 'action_space'"))?
        .0
        .clone();
    Ok(Attributes {
        obs,
        act,
        render_mode: unsafe { ffi::text(render_mode) }?,
        metadata: ffi::dict(metadata)?,
        id: unsafe { ffi::text(id) }?,
    })
}
struct UserData {
    ptr: *mut c_void,
    free: Option<Free>,
}
// SAFETY: constructors require that callback state may move between threads;
// a handle's mutex and exclusive lease serialize every callback.
unsafe impl Send for UserData {}
impl Drop for UserData {
    fn drop(&mut self) {
        if let Some(f) = self.free {
            unsafe { f(self.ptr) };
        }
    }
}
pub(crate) struct CEnv {
    vt: RLMeshEnvVtable,
    ud: UserData,
    attrs: Attributes,
    closed: bool,
}
pub(crate) struct CVectorEnv {
    vt: RLMeshVectorEnvVtable,
    ud: UserData,
    attrs: Attributes,
    num_envs: u64,
    closed: bool,
}
pub struct RLMeshEnv {
    pub(crate) inner: Arc<Mutex<Box<dyn Env + Send>>>,
    pub(crate) leased: Arc<AtomicBool>,
}
pub struct RLMeshVectorEnv {
    pub(crate) inner: Arc<Mutex<Box<dyn VectorEnv + Send>>>,
    pub(crate) leased: Arc<AtomicBool>,
}
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
fn open(closed: bool) -> rlmesh::Result<()> {
    if closed {
        Err(Error::Runtime("env is closed".into()))
    } else {
        Ok(())
    }
}
fn callback(status: i32) -> rlmesh::Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(ffi::callback_error("env", status))
    }
}
fn read_outputs(
    status: i32,
    obs: *mut RLMeshValue,
    info: *mut RLMeshValue,
) -> rlmesh::Result<(Value, InfoDict)> {
    // Reclaim both handles before inspecting callback status.
    let (obs, info) = unsafe { (ffi::take(obs), ffi::take(info)) };
    callback(status)?;
    let obs = obs.ok_or_else(|| Error::Type("env callback returned no observation".into()))?;
    Ok((obs, ffi::info(info)?))
}
fn render(ud: &UserData, slot: Option<Render>, closed: bool) -> rlmesh::Result<Option<Value>> {
    open(closed)?;
    let Some(f) = slot else {
        return Ok(None);
    };
    let mut out = std::ptr::null_mut();
    let _callback_frame = crate::abi::status::CallbackFrame::enter();
    let status = unsafe { f(ud.ptr, &mut out) };
    let value = unsafe { ffi::take(out) };
    callback(status)?;
    Ok(value)
}
fn close(ud: &UserData, slot: Option<Close>, closed: &mut bool) -> rlmesh::Result<()> {
    if std::mem::replace(closed, true) {
        return Ok(());
    }
    if let Some(f) = slot {
        let _callback_frame = crate::abi::status::CallbackFrame::enter();
        callback(unsafe { f(ud.ptr) })?;
    }
    Ok(())
}
macro_rules! attrs {
    () => {
        fn render_mode(&self) -> Option<String> {
            self.attrs.render_mode.clone()
        }
        fn metadata(&self) -> Option<Metadata> {
            self.attrs.metadata.clone()
        }
        fn id(&self) -> Option<String> {
            self.attrs.id.clone()
        }
        fn render(&mut self) -> rlmesh::Result<Option<Value>> {
            render(&self.ud, self.vt.render, self.closed)
        }
        fn close(&mut self) -> rlmesh::Result<()> {
            close(&self.ud, self.vt.close, &mut self.closed)
        }
    };
}
impl Env for CEnv {
    fn observation_space(&self) -> Space {
        self.attrs.obs.clone()
    }
    fn action_space(&self) -> Space {
        self.attrs.act.clone()
    }
    fn reset(
        &mut self,
        seed: Option<i64>,
        options: Option<&InfoDict>,
    ) -> rlmesh::Result<(Value, InfoDict)> {
        open(self.closed)?;
        let options = options.map(|o| RLMeshValue::new(Value::Dict(o.clone())));
        let (mut obs, mut info) = (std::ptr::null_mut(), std::ptr::null_mut());
        let _callback_frame = crate::abi::status::CallbackFrame::enter();
        let status = unsafe {
            self.vt.reset.expect("validated reset")(
                self.ud.ptr,
                seed.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
                options
                    .as_ref()
                    .map_or(std::ptr::null(), std::ptr::from_ref),
                &mut obs,
                &mut info,
            )
        };
        read_outputs(status, obs, info)
    }
    fn step(
        &mut self,
        action: Option<Value>,
    ) -> rlmesh::Result<(Value, f64, bool, bool, InfoDict)> {
        open(self.closed)?;
        let action = action.map(RLMeshValue::new);
        let (mut obs, mut info) = (std::ptr::null_mut(), std::ptr::null_mut());
        let (mut reward, mut terminated, mut truncated) = (0.0, false, false);
        let _callback_frame = crate::abi::status::CallbackFrame::enter();
        let status = unsafe {
            self.vt.step.expect("validated step")(
                self.ud.ptr,
                action.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
                &mut obs,
                &mut reward,
                &mut terminated,
                &mut truncated,
                &mut info,
            )
        };
        let (obs, info) = read_outputs(status, obs, info)?;
        Ok((obs, reward, terminated, truncated, info))
    }
    fn plan(&mut self, actions: &[Value]) -> rlmesh::Result<()> {
        open(self.closed)?;
        let Some(f) = self.vt.plan else {
            return Ok(());
        };
        let actions: Vec<_> = actions.iter().cloned().map(RLMeshValue::new).collect();
        let actions: Vec<_> = actions.iter().map(std::ptr::from_ref).collect();
        let _callback_frame = crate::abi::status::CallbackFrame::enter();
        callback(unsafe { f(self.ud.ptr, actions.as_ptr(), actions.len()) })
    }
    attrs!();
}
impl VectorEnv for CVectorEnv {
    fn num_envs(&self) -> u64 {
        self.num_envs
    }
    fn single_observation_space(&self) -> Space {
        self.attrs.obs.clone()
    }
    fn single_action_space(&self) -> Space {
        self.attrs.act.clone()
    }
    fn reset(
        &mut self,
        seed: Option<VectorSeed>,
        options: Option<&InfoDict>,
    ) -> rlmesh::Result<(Value, InfoDict)> {
        open(self.closed)?;
        let seed = seed.map(|s| match s {
            VectorSeed::One(n) => vec![n],
            VectorSeed::Each(ns) => ns,
        });
        let options = options.map(|o| RLMeshValue::new(Value::Dict(o.clone())));
        let (mut obs, mut info) = (std::ptr::null_mut(), std::ptr::null_mut());
        let _callback_frame = crate::abi::status::CallbackFrame::enter();
        let status = unsafe {
            self.vt.reset.expect("validated reset")(
                self.ud.ptr,
                seed.as_ref().map_or(std::ptr::null(), |v| v.as_ptr()),
                seed.as_ref().map_or(0, Vec::len),
                options
                    .as_ref()
                    .map_or(std::ptr::null(), std::ptr::from_ref),
                &mut obs,
                &mut info,
            )
        };
        read_outputs(status, obs, info)
    }
    fn step(
        &mut self,
        actions: Value,
    ) -> rlmesh::Result<(Value, Vec<f64>, Vec<bool>, Vec<bool>, InfoDict)> {
        open(self.closed)?;
        let n = usize::try_from(self.num_envs)
            .map_err(|_| Error::invalid_argument("num_envs is too large"))?;
        let mut rewards = vec![0.0; n];
        let mut terminated = vec![false; n];
        let mut truncated = vec![false; n];
        let actions = RLMeshValue::new(actions);
        let (mut obs, mut info) = (std::ptr::null_mut(), std::ptr::null_mut());
        let _callback_frame = crate::abi::status::CallbackFrame::enter();
        let status = unsafe {
            self.vt.step.expect("validated step")(
                self.ud.ptr,
                &actions,
                &mut obs,
                rewards.as_mut_ptr(),
                terminated.as_mut_ptr(),
                truncated.as_mut_ptr(),
                &mut info,
            )
        };
        let (obs, info) = read_outputs(status, obs, info)?;
        Ok((obs, rewards, terminated, truncated, info))
    }
    attrs!();
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_env_new(
    vt: *const RLMeshEnvVtable,
    user_data: *mut c_void,
    attrs: *const RLMeshEnvAttributes,
    out: *mut *mut RLMeshEnv,
) -> RLMeshStatus {
    guard(|| {
        if out.is_null() {
            return Err(CapiError::invalid_arg("null out"));
        }
        let vt = unsafe { sizing::read(vt, "RLMeshEnvVtable") }?
            .ok_or_else(|| CapiError::type_error("env vtable is required"))?;
        if vt.reset.is_none() || vt.step.is_none() {
            return Err(CapiError::type_error("env must define reset and step"));
        }
        let a = unsafe { sizing::read(attrs, "RLMeshEnvAttributes") }?
            .ok_or_else(|| CapiError::type_error("env must have 'observation_space'"))?;
        let attrs = unsafe {
            attributes(
                a.observation_space,
                a.action_space,
                a.render_mode,
                a.metadata,
                a.id,
            )
        }?;
        crate::abi::ignore_sigpipe();
        let value = RLMeshEnv {
            inner: Arc::new(Mutex::new(Box::new(CEnv {
                vt,
                ud: UserData {
                    ptr: user_data,
                    free: vt.free_user_data,
                },
                attrs,
                closed: false,
            }))),
            leased: Arc::new(AtomicBool::new(false)),
        };
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, Box::into_raw(Box::new(value)))
        }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_vector_env_new(
    vt: *const RLMeshVectorEnvVtable,
    user_data: *mut c_void,
    attrs: *const RLMeshVectorEnvAttributes,
    out: *mut *mut RLMeshVectorEnv,
) -> RLMeshStatus {
    guard(|| {
        if out.is_null() {
            return Err(CapiError::invalid_arg("null out"));
        }
        let vt = unsafe { sizing::read(vt, "RLMeshVectorEnvVtable") }?
            .ok_or_else(|| CapiError::type_error("vector env vtable is required"))?;
        if vt.reset.is_none() || vt.step.is_none() {
            return Err(CapiError::type_error(
                "vector env must define reset and step",
            ));
        }
        let a = unsafe { sizing::read(attrs, "RLMeshVectorEnvAttributes") }?
            .ok_or_else(|| CapiError::type_error("vector env must have single spaces"))?;
        let attrs = unsafe {
            attributes(
                a.single_observation_space,
                a.single_action_space,
                a.render_mode,
                a.metadata,
                a.id,
            )
        }?;
        crate::abi::ignore_sigpipe();
        let value = RLMeshVectorEnv {
            inner: Arc::new(Mutex::new(Box::new(CVectorEnv {
                vt,
                ud: UserData {
                    ptr: user_data,
                    free: vt.free_user_data,
                },
                attrs,
                num_envs: a.num_envs,
                closed: false,
            }))),
            leased: Arc::new(AtomicBool::new(false)),
        };
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, Box::into_raw(Box::new(value)))
        }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_env_close(env: *mut RLMeshEnv) -> RLMeshStatus {
    guard(|| {
        let e = unsafe { env.as_ref() }.ok_or_else(|| CapiError::invalid_arg("null env"))?;
        let _lease = Claim::new(&e.leased)?;
        let inner = Arc::clone(&e.inner);
        let closed = lock(&inner).close();
        closed?;
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_vector_env_close(env: *mut RLMeshVectorEnv) -> RLMeshStatus {
    guard(|| {
        let e = unsafe { env.as_ref() }.ok_or_else(|| CapiError::invalid_arg("null vector env"))?;
        let _lease = Claim::new(&e.leased)?;
        let inner = Arc::clone(&e.inner);
        let closed = lock(&inner).close();
        closed?;
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_env_free(env: *mut RLMeshEnv) {
    guard_value((), || {
        if !env.is_null() {
            drop(unsafe { Box::from_raw(env) });
        }
    });
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_vector_env_free(env: *mut RLMeshVectorEnv) {
    guard_value((), || {
        if !env.is_null() {
            drop(unsafe { Box::from_raw(env) });
        }
    });
}
pub(crate) struct Claim(Arc<AtomicBool>);
impl Claim {
    pub(crate) fn new(leased: &Arc<AtomicBool>) -> Result<Self, CapiError> {
        if leased
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(CapiError::from(Error::Runtime(
                "env is already serving or being driven".into(),
            )));
        }
        Ok(Self(Arc::clone(leased)))
    }
}
impl Drop for Claim {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[derive(Clone)]
pub(crate) struct BorrowedEnv {
    pub(crate) inner: Arc<Mutex<Box<dyn Env + Send>>>,
    pub(crate) stopped: Arc<AtomicBool>,
}
#[derive(Clone)]
pub(crate) struct BorrowedVectorEnv {
    pub(crate) inner: Arc<Mutex<Box<dyn VectorEnv + Send>>>,
    pub(crate) stopped: Arc<AtomicBool>,
}
impl BorrowedEnv {
    pub(crate) fn finish(&self, close_env: bool) {
        let mut env = lock(&self.inner);
        if close_env {
            let _ = env.close();
        }
    }
}
impl BorrowedVectorEnv {
    pub(crate) fn finish(&self, close_env: bool) {
        let mut env = lock(&self.inner);
        if close_env {
            let _ = env.close();
        }
    }
}
macro_rules! borrowed_attrs {
    () => {
        fn render_mode(&self) -> Option<String> {
            lock(&self.inner).render_mode()
        }
        fn metadata(&self) -> Option<Metadata> {
            lock(&self.inner).metadata()
        }
        fn id(&self) -> Option<String> {
            lock(&self.inner).id()
        }
        fn render(&mut self) -> rlmesh::Result<Option<Value>> {
            let mut e = lock(&self.inner);
            open(self.stopped.load(Ordering::Acquire))?;
            e.render()
        }
        fn close(&mut self) -> rlmesh::Result<()> {
            let mut e = lock(&self.inner);
            open(self.stopped.load(Ordering::Acquire))?;
            e.close()
        }
    };
}
impl Env for BorrowedEnv {
    fn observation_space(&self) -> Space {
        lock(&self.inner).observation_space()
    }
    fn action_space(&self) -> Space {
        lock(&self.inner).action_space()
    }
    fn reset(&mut self, s: Option<i64>, o: Option<&InfoDict>) -> rlmesh::Result<(Value, InfoDict)> {
        let mut e = lock(&self.inner);
        open(self.stopped.load(Ordering::Acquire))?;
        e.reset(s, o)
    }
    fn step(&mut self, a: Option<Value>) -> rlmesh::Result<(Value, f64, bool, bool, InfoDict)> {
        let mut e = lock(&self.inner);
        open(self.stopped.load(Ordering::Acquire))?;
        e.step(a)
    }
    fn plan(&mut self, actions: &[Value]) -> rlmesh::Result<()> {
        let mut e = lock(&self.inner);
        open(self.stopped.load(Ordering::Acquire))?;
        e.plan(actions)
    }
    borrowed_attrs!();
}
impl VectorEnv for BorrowedVectorEnv {
    fn num_envs(&self) -> u64 {
        lock(&self.inner).num_envs()
    }
    fn single_observation_space(&self) -> Space {
        lock(&self.inner).single_observation_space()
    }
    fn single_action_space(&self) -> Space {
        lock(&self.inner).single_action_space()
    }
    fn reset(
        &mut self,
        s: Option<VectorSeed>,
        o: Option<&InfoDict>,
    ) -> rlmesh::Result<(Value, InfoDict)> {
        let mut e = lock(&self.inner);
        open(self.stopped.load(Ordering::Acquire))?;
        e.reset(s, o)
    }
    fn step(
        &mut self,
        a: Value,
    ) -> rlmesh::Result<(Value, Vec<f64>, Vec<bool>, Vec<bool>, InfoDict)> {
        let mut e = lock(&self.inner);
        open(self.stopped.load(Ordering::Acquire))?;
        e.step(a)
    }
    borrowed_attrs!();
}

#[cfg(test)]
mod tests;
