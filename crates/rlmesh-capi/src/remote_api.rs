#![allow(unsafe_code)]
use crate::abi::{
    sizing,
    status::{CapiError, RLMeshStatus, guard, guard_value},
};
use crate::border::{Handle, Out};
use crate::cancel::RLMeshExtCancelToken;
use crate::codec::RLMeshBytes;
use crate::contract::RLMeshEnvContract;
use crate::ffi;
use crate::space_handle::RLMeshSpace;
use crate::value::handle::{RLMeshValue, value_ref};
use rlmesh::{RemoteEnv, RemoteEnvOptions, RemoteVectorEnv};
use std::ffi::c_char;
use std::sync::{Arc, Mutex};
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshRemoteEnvOptions {
    pub struct_size: usize,
    pub address: *const c_char,
    pub has_connect_timeout_seconds: bool,
    pub connect_timeout_seconds: f64,
    pub has_request_timeout_seconds: bool,
    pub request_timeout_seconds: f64,
    pub suites: *const *const c_char,
    pub suites_len: usize,
    pub post_quantum_integrity: bool,
    pub _reserved: [u8; std::mem::size_of::<usize>() - 1],
}
unsafe fn env_options(p: *const RLMeshRemoteEnvOptions) -> Result<RemoteEnvOptions, CapiError> {
    let Some(o) = unsafe { sizing::read(p, "RLMeshRemoteEnvOptions") }? else {
        return Ok(RemoteEnvOptions::default());
    };
    if o._reserved.iter().any(|&byte| byte != 0) {
        return Err(CapiError::type_error(
            "reserved remote env bytes must be zero",
        ));
    }
    Ok(RemoteEnvOptions {
        address: unsafe { ffi::text(o.address) }?,
        connect_timeout: rlmesh::binding::env::client_timeout_from_secs(
            ffi::given(o.has_connect_timeout_seconds, o.connect_timeout_seconds),
            "connect_timeout_seconds",
        )?,
        request_timeout: rlmesh::binding::env::client_timeout_from_secs(
            ffi::given(o.has_request_timeout_seconds, o.request_timeout_seconds),
            "request_timeout_seconds",
        )?,
        suites: unsafe { ffi::suites(o.suites, o.suites_len) }?,
        post_quantum_integrity: o.post_quantum_integrity,
    })
}
struct Common {
    address: String,
    contract: RLMeshEnvContract,
    metadata: RLMeshValue,
    observation: RLMeshSpace,
    action: RLMeshSpace,
    num_envs: u64,
    cancel: rlmesh::ext::CancelToken,
}
fn common(
    address: &str,
    c: &rlmesh::EnvContract,
    metadata: &rlmesh::Metadata,
    observation: &rlmesh::spaces::Space,
    action: &rlmesh::spaces::Space,
    cancel: rlmesh::ext::CancelToken,
) -> Result<Common, CapiError> {
    Ok(Common {
        address: address.into(),
        contract: RLMeshEnvContract::new(rlmesh::binding::env_contract_to_wire(c)?),
        metadata: RLMeshValue::new(rlmesh::Value::Dict(metadata.clone())),
        observation: RLMeshSpace(observation.clone()),
        action: RLMeshSpace(action.clone()),
        num_envs: c.num_envs(),
        cancel,
    })
}
pub struct RLMeshRemoteEnv {
    common: Common,
    client: Arc<Mutex<Option<RemoteEnv>>>,
}
pub struct RLMeshRemoteVectorEnv {
    common: Common,
    client: Arc<Mutex<Option<RemoteVectorEnv>>>,
}
// A short operation and a run use the same exclusive borrow. Immutable
// accessors live outside it.
pub(crate) struct Lease<T> {
    pub(crate) client: Option<Box<T>>,
    owner: Arc<Mutex<Option<T>>>,
}
impl<T> Lease<T> {
    fn new(owner: &Arc<Mutex<Option<T>>>) -> Result<Self, CapiError> {
        let client = owner
            .try_lock()
            .map_err(|_| busy())?
            .take()
            .ok_or_else(busy)?;
        Ok(Self {
            client: Some(Box::new(client)),
            owner: Arc::clone(owner),
        })
    }
    pub(crate) fn get(&mut self) -> &mut T {
        self.client.as_deref_mut().expect("live lease owns client")
    }
}
impl<T> Drop for Lease<T> {
    fn drop(&mut self) {
        *self.owner.lock().unwrap_or_else(|e| e.into_inner()) = self.client.take().map(|p| *p);
    }
}
fn busy() -> CapiError {
    rlmesh::Error::Runtime("remote client I/O is already active".into()).into()
}
pub(crate) fn borrow_env(p: &Handle<RLMeshRemoteEnv>) -> Result<Lease<RemoteEnv>, CapiError> {
    Lease::new(&p.require("remote env")?.client)
}
pub(crate) fn borrow_vector(
    p: &Handle<RLMeshRemoteVectorEnv>,
) -> Result<Lease<RemoteVectorEnv>, CapiError> {
    Lease::new(&p.require("remote vector env")?.client)
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_remote_env_new(
    o: *const RLMeshRemoteEnvOptions,
    out: Out<*mut RLMeshRemoteEnv>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        crate::abi::ignore_sigpipe();
        let c = RemoteEnv::new(unsafe { env_options(o) }?)?;
        env_output(c, out)
    })
}
fn env_output(c: RemoteEnv, out: Out<*mut RLMeshRemoteEnv>) -> Result<(), CapiError> {
    let meta = common(
        c.address(),
        c.env_contract(),
        c.metadata(),
        c.observation_space(),
        c.action_space(),
        c.cancel_handle(),
    )?;
    out.give(RLMeshRemoteEnv {
        common: meta,
        client: Arc::new(Mutex::new(Some(c))),
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_remote_vector_env_new(
    o: *const RLMeshRemoteEnvOptions,
    out: Out<*mut RLMeshRemoteVectorEnv>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        crate::abi::ignore_sigpipe();
        let c = RemoteVectorEnv::new(unsafe { env_options(o) }?)?;
        vector_output(c, out)
    })
}
fn vector_output(
    c: RemoteVectorEnv,
    out: Out<*mut RLMeshRemoteVectorEnv>,
) -> Result<(), CapiError> {
    let meta = common(
        c.address(),
        c.env_contract(),
        c.metadata(),
        c.single_observation_space(),
        c.single_action_space(),
        c.cancel_handle(),
    )?;
    out.give(RLMeshRemoteVectorEnv {
        common: meta,
        client: Arc::new(Mutex::new(Some(c))),
    })
}
crate::abi::free!(rlmesh_remote_env_free, RLMeshRemoteEnv);
crate::abi::free!(rlmesh_remote_vector_env_free, RLMeshRemoteVectorEnv);
macro_rules! common_text {
    ($f:ident,$ty:ty,$field:ident) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $f(p: Handle<$ty>, out: Out<RLMeshBytes>) -> RLMeshStatus {
            guard(|| ffi::bytes(out, p.require("remote env")?.common.$field.clone()))
        }
    };
}
macro_rules! common_ptr {
    ($f:ident,$ty:ty,$ret:ty,$field:ident) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $f(p: Handle<$ty>) -> *const $ret {
            guard_value(std::ptr::null(), || {
                p.get()
                    .map_or(std::ptr::null(), |h| std::ptr::from_ref(&h.common.$field))
            })
        }
    };
}
common_text!(rlmesh_remote_env_address, RLMeshRemoteEnv, address);
common_ptr!(
    rlmesh_remote_env_env_contract,
    RLMeshRemoteEnv,
    RLMeshEnvContract,
    contract
);
common_ptr!(
    rlmesh_remote_env_metadata,
    RLMeshRemoteEnv,
    RLMeshValue,
    metadata
);
common_ptr!(
    rlmesh_remote_env_observation_space,
    RLMeshRemoteEnv,
    RLMeshSpace,
    observation
);
common_ptr!(
    rlmesh_remote_env_action_space,
    RLMeshRemoteEnv,
    RLMeshSpace,
    action
);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_remote_env_cancel_handle(
    p: Handle<RLMeshRemoteEnv>,
    out: Out<*mut RLMeshExtCancelToken>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let h = p.require("remote env")?;
        out.give(RLMeshExtCancelToken(h.common.cancel.clone()))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_remote_env_render(
    p: Handle<RLMeshRemoteEnv>,
    index: u64,
    out: Out<*mut RLMeshValue>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let r = borrow_env(&p)?.get().render(Some(index))?;
        if let Some(v) = r {
            out.give(RLMeshValue::new(v))?;
        }
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_remote_env_close(p: Handle<RLMeshRemoteEnv>) -> RLMeshStatus {
    guard(|| borrow_env(&p)?.get().close().map_err(Into::into))
}
common_text!(
    rlmesh_remote_vector_env_address,
    RLMeshRemoteVectorEnv,
    address
);
common_ptr!(
    rlmesh_remote_vector_env_env_contract,
    RLMeshRemoteVectorEnv,
    RLMeshEnvContract,
    contract
);
common_ptr!(
    rlmesh_remote_vector_env_metadata,
    RLMeshRemoteVectorEnv,
    RLMeshValue,
    metadata
);
common_ptr!(
    rlmesh_remote_vector_env_observation_space,
    RLMeshRemoteVectorEnv,
    RLMeshSpace,
    observation
);
common_ptr!(
    rlmesh_remote_vector_env_action_space,
    RLMeshRemoteVectorEnv,
    RLMeshSpace,
    action
);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_remote_vector_env_cancel_handle(
    p: Handle<RLMeshRemoteVectorEnv>,
    out: Out<*mut RLMeshExtCancelToken>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let h = p.require("remote env")?;
        out.give(RLMeshExtCancelToken(h.common.cancel.clone()))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_remote_vector_env_render(
    p: Handle<RLMeshRemoteVectorEnv>,
    index: u64,
    out: Out<*mut RLMeshValue>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let r = borrow_vector(&p)?.get().render(Some(index))?;
        if let Some(v) = r {
            out.give(RLMeshValue::new(v))?;
        }
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_remote_vector_env_close(
    p: Handle<RLMeshRemoteVectorEnv>,
) -> RLMeshStatus {
    guard(|| borrow_vector(&p)?.get().close().map_err(Into::into))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_remote_vector_env_num_envs(
    p: Handle<RLMeshRemoteVectorEnv>,
) -> u64 {
    guard_value(0, || p.get().map_or(0, |h| h.common.num_envs))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_remote_env_reset(
    p: Handle<RLMeshRemoteEnv>,
    seed: *const i64,
    options: Handle<RLMeshValue>,
    obs: Out<*mut RLMeshValue>,
    info: Out<*mut RLMeshValue>,
) -> RLMeshStatus {
    guard(|| {
        obs.clear()?;
        info.clear()?;
        let options = ffi::dict(options)?;
        let (v, i) = rlmesh::binding::calls::remote_env_reset(
            borrow_env(&p)?.get(),
            unsafe { seed.as_ref() }.copied(),
            options.as_ref(),
            None,
        )?;
        obs.give(RLMeshValue::new(v))?;
        info.give(RLMeshValue::new(rlmesh::Value::Dict(i)))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_remote_env_step(
    p: Handle<RLMeshRemoteEnv>,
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
        let (v, r, t, u, i) = rlmesh::binding::calls::remote_env_step(
            borrow_env(&p)?.get(),
            value_ref(&action)?.clone(),
            None,
        )?;
        obs.give(RLMeshValue::new(v))?;
        reward.write(r)?;
        terminated.write(t)?;
        truncated.write(u)?;
        info.give(RLMeshValue::new(rlmesh::Value::Dict(i)))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_remote_vector_env_reset(
    p: Handle<RLMeshRemoteVectorEnv>,
    seeds: *const i64,
    len: usize,
    options: Handle<RLMeshValue>,
    obs: Out<*mut RLMeshValue>,
    info: Out<*mut RLMeshValue>,
) -> RLMeshStatus {
    guard(|| {
        obs.clear()?;
        info.clear()?;
        let seed = if seeds.is_null() {
            if len != 0 {
                return Err(CapiError::invalid_arg("null seeds with nonzero length"));
            }
            None
        } else {
            let seeds = unsafe { crate::spaces::slice_arg(seeds, len, "seeds") }?;
            Some(if len == 1 {
                rlmesh::VectorSeed::One(seeds[0])
            } else {
                rlmesh::VectorSeed::Each(seeds.to_vec())
            })
        };
        let options = ffi::dict(options)?;
        let (v, i) = rlmesh::binding::calls::remote_vector_env_reset(
            borrow_vector(&p)?.get(),
            seed,
            options.as_ref(),
            None,
        )?;
        obs.give(RLMeshValue::new(v))?;
        info.give(RLMeshValue::new(rlmesh::Value::Dict(i)))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_remote_vector_env_step(
    p: Handle<RLMeshRemoteVectorEnv>,
    actions: Handle<RLMeshValue>,
    obs: Out<*mut RLMeshValue>,
    rewards: Out<f64>,
    terminated: Out<bool>,
    truncated: Out<bool>,
    cap: usize,
    len: Out<usize>,
    info: Out<*mut RLMeshValue>,
) -> RLMeshStatus {
    guard(|| {
        let h = p.require("remote vector env")?;
        let n = usize::try_from(h.common.num_envs)
            .map_err(|_| CapiError::invalid_arg("num_envs exceeds size_t"))?;
        if cap < n
            || rewards.is_null()
            || terminated.is_null()
            || truncated.is_null()
            || len.is_null()
            || obs.is_null()
            || info.is_null()
        {
            return Err(CapiError::invalid_arg("step buffers must cover num_envs"));
        }
        obs.clear()?;
        info.clear()?;
        let (v, r, t, u, i) = rlmesh::binding::calls::remote_vector_env_step(
            borrow_vector(&p)?.get(),
            value_ref(&actions)?.clone(),
            None,
        )?;
        if r.len() != n || t.len() != n || u.len() != n {
            return Err(rlmesh::Error::Protocol("vector reply has wrong lane count".into()).into());
        }
        rewards.copy_from(&r, cap, len)?;
        terminated.copy_from(&t, cap, len)?;
        truncated.copy_from(&u, cap, len)?;
        obs.give(RLMeshValue::new(v))?;
        info.give(RLMeshValue::new(rlmesh::Value::Dict(i)))
    })
}
