#![allow(unsafe_code)]

use crate::abi::status::{CapiError, RLMeshStatus, guard, guard_ptr, guard_value};
use crate::border::{Handle, Out};
use crate::bytes::RLMeshBytes;
use crate::ffi;
use crate::spaces::RLMeshSpaceSpec;
use crate::value::handle::RLMeshValue;
use rlmesh::{EnvContract, Value};
use std::sync::Arc;

#[derive(Clone)]
pub struct RLMeshEnvContract(Arc<Contract>);
struct Contract {
    wire: rlmesh_spaces::EnvContract,
    facade: rlmesh::Result<EnvContract>,
    metadata: Option<RLMeshValue>,
}
impl RLMeshEnvContract {
    pub(crate) fn new(wire: rlmesh_spaces::EnvContract) -> Self {
        let facade = rlmesh::binding::env_contract_from_wire(&wire);
        let metadata = wire
            .metadata
            .clone()
            .map(|m| RLMeshValue::new(Value::Dict(rlmesh::binding::metadata_from_wire(m))));
        Self(Arc::new(Contract {
            wire,
            facade,
            metadata,
        }))
    }
    pub(crate) fn wire(&self) -> &rlmesh_spaces::EnvContract {
        &self.0.wire
    }
    fn facade(&self) -> Result<&EnvContract, CapiError> {
        self.0
            .facade
            .as_ref()
            .map_err(|e| CapiError::from(e.clone()))
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_env_contract_autoreset_mode(contract: Handle<RLMeshEnvContract>) -> i32 {
    guard_value(0, || {
        contract.get().map_or(0, |c| c.0.wire.autoreset_mode.into())
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_autoreset_mode_str(mode: i32) -> *const std::ffi::c_char {
    use rlmesh_spaces::AutoresetMode;
    if mode == 0 {
        return std::ptr::null();
    }
    match AutoresetMode::try_from(mode) {
        Ok(AutoresetMode::NextStep) => c"NextStep".as_ptr(),
        Ok(AutoresetMode::SameStep) => c"SameStep".as_ptr(),
        Ok(AutoresetMode::Disabled) => c"Disabled".as_ptr(),
        Err(_) => std::ptr::null(),
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_env_contract_clone(
    contract: Handle<RLMeshEnvContract>,
) -> *mut RLMeshEnvContract {
    guard_ptr(|| {
        Ok(Box::into_raw(Box::new(
            contract.require("contract")?.clone(),
        )))
    })
}
crate::abi::free!(rlmesh_env_contract_free, RLMeshEnvContract);
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_env_contract_id(
    contract: Handle<RLMeshEnvContract>,
    out: Out<RLMeshBytes>,
) -> RLMeshStatus {
    guard(|| ffi::bytes(out, contract.require("contract")?.facade()?.id().to_owned()))
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_env_contract_observation_space(
    contract: Handle<RLMeshEnvContract>,
) -> *const RLMeshSpaceSpec {
    guard_value(std::ptr::null(), || {
        contract
            .get()
            .and_then(|c| c.0.wire.observation_space.as_ref())
            .map_or(std::ptr::null(), |s| std::ptr::from_ref(s).cast())
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_env_contract_action_space(
    contract: Handle<RLMeshEnvContract>,
) -> *const RLMeshSpaceSpec {
    guard_value(std::ptr::null(), || {
        contract
            .get()
            .and_then(|c| c.0.wire.action_space.as_ref())
            .map_or(std::ptr::null(), |s| std::ptr::from_ref(s).cast())
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_env_contract_num_envs(contract: Handle<RLMeshEnvContract>) -> u64 {
    guard_value(0, || {
        contract.get().map_or(0, |c| u64::from(c.0.wire.num_envs))
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_env_contract_render_mode(
    contract: Handle<RLMeshEnvContract>,
    out_has: Out<bool>,
    out: Out<RLMeshBytes>,
) -> RLMeshStatus {
    guard(|| {
        out_has.check()?;
        out.check()?;
        let mode = contract.require("contract")?.facade()?.render_mode();
        out_has.write(mode.is_some())?;
        ffi::bytes(out, mode.unwrap_or_default().to_owned())
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_env_contract_metadata(
    contract: Handle<RLMeshEnvContract>,
) -> *const RLMeshValue {
    guard_value(std::ptr::null(), || {
        contract
            .get()
            .and_then(|c| c.0.metadata.as_ref())
            .map_or(std::ptr::null(), std::ptr::from_ref)
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_env_contract_to_dict(
    contract: Handle<RLMeshEnvContract>,
    out: Out<*mut RLMeshValue>,
) -> RLMeshStatus {
    guard(|| {
        out.check()?;
        out.give(RLMeshValue::new(Value::Dict(
            contract.require("contract")?.facade()?.to_dict(),
        )))
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_env_contract_repr(
    contract: Handle<RLMeshEnvContract>,
    out: Out<RLMeshBytes>,
) -> RLMeshStatus {
    guard(|| ffi::bytes(out, contract.require("contract")?.facade()?.to_string()))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_trial_index(
    options: Handle<RLMeshValue>,
    lane: *const usize,
    out_has: Out<bool>,
    out: Out<i64>,
) -> RLMeshStatus {
    guard(|| {
        out_has.check()?;
        out.check()?;
        let options = options.get().map(|o| o.value().as_dict()).transpose()?;
        let index = rlmesh::trial_index(options, unsafe { lane.as_ref() }.copied())?;
        out_has.write(index.is_some())?;
        out.write(index.unwrap_or_default())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::border::tests::{lend, out_to};
    use crate::value::handle::*;
    use RLMeshStatus as S;
    use rlmesh_spaces::spaces::DiscreteBuilder;
    use rlmesh_spaces::{EnvContract as WireContract, MetaValue};
    use std::ptr::{null, null_mut};
    fn contract() -> RLMeshEnvContract {
        let space = DiscreteBuilder::new(4).build().unwrap();
        RLMeshEnvContract::new(WireContract {
            id: "C-v1".into(),
            observation_space: Some(space.clone()),
            action_space: Some(space),
            render_mode: "rgb_array".into(),
            num_envs: 2,
            metadata: Some([("blob".into(), MetaValue::Bytes(vec![0, 1, 2]))].into()),
            ..Default::default()
        })
    }
    #[test]
    fn contract_reads_use_facade_and_clones_retain_borrowed_children() {
        let c = contract();
        let cloned = rlmesh_env_contract_clone(lend(&c));
        let obs = rlmesh_env_contract_observation_space(lend(&c));
        let metadata = rlmesh_env_contract_metadata(lend(&c));
        assert_eq!(rlmesh_value_kind(lend(metadata)), RLMeshValueKind::Dict);
        let mut dict = null_mut();
        assert_eq!(
            rlmesh_env_contract_to_dict(lend(&c), out_to(&mut dict)),
            S::Ok
        );
        assert_eq!(
            value_ref(&lend(dict)).ok().unwrap(),
            &Value::Dict(c.facade().ok().unwrap().to_dict())
        );
        let mut out = RLMeshBytes::from_vec(vec![]);
        let mut has = false;
        assert_eq!(
            rlmesh_env_contract_render_mode(lend(&c), out_to(&mut has), out_to(&mut out)),
            S::Ok
        );
        assert!(has);
        assert_eq!(
            unsafe { std::mem::replace(&mut out, RLMeshBytes::from_vec(vec![])).into_vec() },
            b"rgb_array"
        );
        drop(c);
        assert_eq!(rlmesh_env_contract_num_envs(lend(cloned)), 2);
        assert_eq!(obs, rlmesh_env_contract_observation_space(lend(cloned)));
        assert_eq!(metadata, rlmesh_env_contract_metadata(lend(cloned)));
        assert_eq!(
            rlmesh_env_contract_id(lend(cloned), out_to(&mut out)),
            S::Ok
        );
        assert_eq!(
            unsafe { std::mem::replace(&mut out, RLMeshBytes::from_vec(vec![])).into_vec() },
            b"C-v1"
        );
        assert_eq!(
            rlmesh_env_contract_repr(lend(cloned), out_to(&mut out)),
            S::Ok
        );
        assert!(
            unsafe { std::mem::replace(&mut out, RLMeshBytes::from_vec(vec![])).into_vec() }
                .starts_with(b"EnvContract(")
        );
        unsafe {
            rlmesh_env_contract_free(cloned);
            rlmesh_value_free(dict);
        }
        assert_eq!(rlmesh_env_contract_num_envs(lend(null())), 0);
    }
    #[test]
    fn optional_contract_fields_and_missing_wire_spaces() {
        let mut c = contract();
        let mut wire = c.0.wire.clone();
        wire.metadata = None;
        wire.render_mode.clear();
        c = RLMeshEnvContract::new(wire);
        assert!(rlmesh_env_contract_metadata(lend(&c)).is_null());
        let mut out = RLMeshBytes::from_vec(vec![]);
        let mut has = true;
        assert_eq!(
            rlmesh_env_contract_render_mode(lend(&c), out_to(&mut has), out_to(&mut out)),
            S::Ok
        );
        assert!(!has);
        assert_eq!(out.len, 0);
        unsafe {
            crate::bytes::rlmesh_bytes_free(out);
        }
        let c = RLMeshEnvContract::new(WireContract::default());
        let mut dict = null_mut();
        assert_eq!(
            rlmesh_env_contract_to_dict(lend(&c), out_to(&mut dict)),
            S::Protocol
        );
        assert!(dict.is_null());
        assert_eq!(
            rlmesh_env_contract_id(lend(null()), out_to(null_mut())),
            S::InvalidArgument
        );
    }
    #[test]
    fn trial_index_uses_typed_metadata_and_python_validation() {
        let mut has = true;
        let mut out = 99;
        assert_eq!(
            unsafe { rlmesh_trial_index(lend(null()), null(), out_to(&mut has), out_to(&mut out)) },
            S::Ok
        );
        assert!(!has);
        let map = |v| into_handle(Value::Dict([("trial_index", v)].into_iter().collect()));
        for (v, expected) in [
            (Value::Int(-3), Some(-3)),
            (Value::Float(4.0), Some(4)),
            (Value::Bool(true), None),
            (Value::Text("1".into()), None),
            (Value::Float(1.5), None),
        ] {
            let o = map(v);
            assert_eq!(
                unsafe { rlmesh_trial_index(lend(o), null(), out_to(&mut has), out_to(&mut out)) },
                S::Ok
            );
            assert_eq!(has, expected.is_some());
            if let Some(n) = expected {
                assert_eq!(out, n);
            }
            unsafe {
                rlmesh_value_free(o);
            }
        }
        let o = map(Value::List(vec![Value::Int(7), Value::Int(8)]));
        let lane = 1;
        assert_eq!(
            unsafe { rlmesh_trial_index(lend(o), &lane, out_to(&mut has), out_to(&mut out)) },
            S::Ok
        );
        assert!(has);
        assert_eq!(out, 8);
        assert_eq!(
            unsafe { rlmesh_trial_index(lend(o), null(), out_to(&mut has), out_to(&mut out)) },
            S::InvalidArgument
        );
        assert_eq!(
            unsafe { rlmesh_trial_index(lend(o), &2, out_to(&mut has), out_to(&mut out)) },
            S::InvalidArgument
        );
        assert_eq!(
            unsafe { rlmesh_trial_index(lend(o), &lane, out_to(null_mut()), out_to(&mut out)) },
            S::InvalidArgument
        );
        unsafe {
            rlmesh_value_free(o);
        }
        let o = into_handle(Value::Bool(false));
        assert_eq!(
            unsafe { rlmesh_trial_index(lend(o), null(), out_to(&mut has), out_to(&mut out)) },
            S::Type
        );
        unsafe {
            rlmesh_value_free(o);
        }
    }
}
