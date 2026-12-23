#![allow(unsafe_code)]
use crate::abi::{
    sizing,
    status::{CapiError, RLMeshStatus, guard, guard_value},
};
use crate::border::{Handle, Out};
use crate::codec::RLMeshBytes;
use crate::cancel::RLMeshExtCancelToken;
use crate::contract::RLMeshEnvContract;
use crate::ffi;
use crate::space_handle::RLMeshSpace;
use crate::value::handle::{RLMeshValue, value_ref};
use rlmesh::binding::calls;
use rlmesh::{RemoteEnv, RemoteEnvOptions, RemoteVectorEnv};
use std::ffi::c_char;
use std::sync::{Arc, Mutex, TryLockError};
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
/// What the accessors read, outside the lock an operation holds.
struct Common {
    address: String,
    contract: RLMeshEnvContract,
    metadata: RLMeshValue,
    observation: RLMeshSpace,
    action: RLMeshSpace,
    num_envs: u64,
    cancel: rlmesh::ext::CancelToken,
}
pub struct Remote<T> {
    common: Common,
    client: Arc<Mutex<T>>,
}
pub type RLMeshRemoteEnv = Remote<RemoteEnv>;
pub type RLMeshRemoteVectorEnv = Remote<RemoteVectorEnv>;
impl<T> Remote<T> {
    /// The call holds the client, so another thread may free the handle meanwhile.
    fn call<R>(&self, f: impl FnOnce(&mut T) -> rlmesh::Result<R>) -> Result<R, CapiError> {
        let client = Arc::clone(&self.client);
        let mut client = match client.try_lock() {
            Ok(client) => client,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => {
                return Err(
                    rlmesh::Error::Runtime("remote client I/O is already active".into()).into(),
                );
            }
        };
        Ok(f(&mut client)?)
    }
}
macro_rules! remote {
    (
        $ty:ident, $client:ident, $what:literal, $observation:ident, $action:ident,
        $new:ident, $free:ident, $address:ident, $contract:ident, $metadata:ident,
        $observation_space:ident, $action_space:ident, $cancel:ident, $render:ident, $close:ident
    ) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $new(
            o: *const RLMeshRemoteEnvOptions,
            out: Out<*mut $ty>,
        ) -> RLMeshStatus {
            guard(|| {
                out.clear()?;
                crate::abi::ignore_sigpipe();
                let client = $client::new(unsafe { env_options(o) }?)?;
                let contract = client.env_contract();
                let common = Common {
                    address: client.address().into(),
                    contract: RLMeshEnvContract::new(rlmesh::binding::env_contract_to_wire(
                        contract,
                    )?),
                    metadata: RLMeshValue::new(rlmesh::Value::Dict(client.metadata().clone())),
                    observation: RLMeshSpace(client.$observation().clone()),
                    action: RLMeshSpace(client.$action().clone()),
                    num_envs: contract.num_envs(),
                    cancel: client.cancel_handle(),
                };
                out.give(Remote {
                    common,
                    client: Arc::new(Mutex::new(client)),
                })
            })
        }
        crate::abi::free!($free, $ty);
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $address(p: Handle<$ty>, out: Out<RLMeshBytes>) -> RLMeshStatus {
            guard(|| ffi::bytes(out, p.require("remote env")?.common.address.clone()))
        }
        remote!(lent $contract, $ty, RLMeshEnvContract, contract);
        remote!(lent $metadata, $ty, RLMeshValue, metadata);
        remote!(lent $observation_space, $ty, RLMeshSpace, observation);
        remote!(lent $action_space, $ty, RLMeshSpace, action);
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $cancel(
            p: Handle<$ty>,
            out: Out<*mut RLMeshExtCancelToken>,
        ) -> RLMeshStatus {
            guard(|| {
                out.clear()?;
                let h = p.require("remote env")?;
                out.give(RLMeshExtCancelToken(h.common.cancel.clone()))
            })
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $render(
            p: Handle<$ty>,
            index: u64,
            out: Out<*mut RLMeshValue>,
        ) -> RLMeshStatus {
            guard(|| {
                out.clear()?;
                if let Some(v) = p.require($what)?.call(|c| c.render(Some(index)))? {
                    out.give(RLMeshValue::new(v))?;
                }
                Ok(())
            })
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $close(p: Handle<$ty>) -> RLMeshStatus {
            guard(|| p.require($what)?.call(|c| c.close()))
        }
    };
    (lent $f:ident, $ty:ident, $ret:ident, $field:ident) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $f(p: Handle<$ty>) -> *const $ret {
            guard_value(std::ptr::null(), || {
                p.get()
                    .map_or(std::ptr::null(), |h| std::ptr::from_ref(&h.common.$field))
            })
        }
    };
}
remote!(
    RLMeshRemoteEnv,
    RemoteEnv,
    "remote env",
    observation_space,
    action_space,
    rlmesh_remote_env_new,
    rlmesh_remote_env_free,
    rlmesh_remote_env_address,
    rlmesh_remote_env_env_contract,
    rlmesh_remote_env_metadata,
    rlmesh_remote_env_observation_space,
    rlmesh_remote_env_action_space,
    rlmesh_remote_env_cancel_handle,
    rlmesh_remote_env_render,
    rlmesh_remote_env_close
);
remote!(
    RLMeshRemoteVectorEnv,
    RemoteVectorEnv,
    "remote vector env",
    single_observation_space,
    single_action_space,
    rlmesh_remote_vector_env_new,
    rlmesh_remote_vector_env_free,
    rlmesh_remote_vector_env_address,
    rlmesh_remote_vector_env_env_contract,
    rlmesh_remote_vector_env_metadata,
    rlmesh_remote_vector_env_observation_space,
    rlmesh_remote_vector_env_action_space,
    rlmesh_remote_vector_env_cancel_handle,
    rlmesh_remote_vector_env_render,
    rlmesh_remote_vector_env_close
);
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
        let (v, i) = p.require("remote env")?.call(|c| {
            let seed = unsafe { seed.as_ref() }.copied();
            calls::remote_env_reset(c, seed, options.as_ref(), None)
        })?;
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
        let env = p.require("remote env")?;
        let action = value_ref(&action)?.clone();
        let (v, r, t, u, i) = env.call(|c| calls::remote_env_step(c, action, None))?;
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
        let (v, i) = p
            .require("remote vector env")?
            .call(|c| calls::remote_vector_env_reset(c, seed, options.as_ref(), None))?;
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
        let actions = value_ref(&actions)?.clone();
        let (v, r, t, u, i) = h.call(|c| calls::remote_vector_env_step(c, actions, None))?;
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
