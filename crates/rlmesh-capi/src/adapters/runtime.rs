#![allow(unsafe_code)]
use super::*;
use a::AdapterBase;
use std::sync::atomic::{AtomicBool, Ordering};
type TransformFn =
    unsafe extern "C" fn(*mut c_void, *const RLMeshValue, *mut *mut RLMeshValue) -> i32;
type Free = unsafe extern "C" fn(*mut c_void);
struct Owner {
    user: usize,
    free: Option<Free>,
    owned: AtomicBool,
}
impl Drop for Owner {
    fn drop(&mut self) {
        if self.owned.load(Ordering::Acquire)
            && let Some(f) = self.free
        {
            unsafe { f(self.user as *mut c_void) }
        }
    }
}
fn value_call(f: TransformFn, user: usize, input: Value) -> rlmesh::Result<Value> {
    let input = RLMeshValue::new(input);
    let mut out = std::ptr::null_mut();
    let _callback_frame = crate::abi::status::CallbackFrame::enter();
    let status = unsafe { f(user as *mut c_void, &input, &mut out) };
    let value = unsafe { ffi::take(out) };
    if status != 0 {
        return Err(ffi::callback_error("context", status));
    }
    value.ok_or_else(|| rlmesh::Error::Type("callback returned no Value".into()))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_obs_transform_new(
    f: Option<TransformFn>,
    user: *mut c_void,
    free: Option<Free>,
    out: Out<*mut RLMeshObsTransform>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let f = f.ok_or_else(|| CapiError::type_error("transform function is required"))?;
        let owner = Arc::new(Owner {
            user: user as usize,
            free,
            owned: AtomicBool::new(false),
        });
        let captured = Arc::clone(&owner);
        let value =
            a::ObsTransform::from(move |input: &Value| value_call(f, captured.user, input.clone()));
        out.give(RLMeshObsTransform(value))?;
        owner.owned.store(true, Ordering::Release);
        Ok(())
    })
}
crate::abi::free!(rlmesh_obs_transform_free, RLMeshObsTransform);
pub struct RLMeshAdapter {
    inner: a::Adapter,
    notes: Vec<a::Advisory>,
    messages: Vec<std::ffi::CString>,
}
impl RLMeshAdapter {
    fn new(inner: a::Adapter) -> Self {
        let notes = inner.advisories();
        let messages = notes.iter().map(|n| ffi::lent_text(&n.message)).collect();
        Self {
            inner,
            notes,
            messages,
        }
    }
    // A custom transform that calls its own adapter gets an error, not a deadlock.
    fn call<R>(
        &self,
        f: impl FnOnce(&mut a::Adapter) -> rlmesh::Result<R>,
    ) -> Result<R, CapiError> {
        thread_local! {static ACTIVE:std::cell::RefCell<Vec<usize>>=const{std::cell::RefCell::new(Vec::new())};}
        let id = std::ptr::from_ref(self) as usize;
        if ACTIVE.with(|a| a.borrow().contains(&id)) {
            return Err(rlmesh::Error::Runtime("adapter callback is already active".into()).into());
        }
        struct Entry;
        impl Drop for Entry {
            fn drop(&mut self) {
                ACTIVE.with(|a| a.borrow_mut().pop());
            }
        }
        ACTIVE.with(|a| a.borrow_mut().push(id));
        let _entry = Entry;
        Ok(f(&mut self.inner.clone())?)
    }
}
fn require(p: &Handle<RLMeshAdapter>) -> Result<&RLMeshAdapter, CapiError> {
    p.require("adapter")
}
crate::abi::free!(rlmesh_adapter_free, RLMeshAdapter);
unsafe fn resolve_options(p: *const RLMeshResolveOptions) -> Result<a::ResolveOptions, CapiError> {
    if p.is_null() {
        Ok(Default::default())
    } else {
        unsafe { parse_resolve_options(p) }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapters_resolve(
    tags: Handle<RLMeshEnvTags>,
    obs: Handle<crate::spaces::RLMeshSpaceSpec>,
    act: Handle<crate::spaces::RLMeshSpaceSpec>,
    spec: Handle<RLMeshModelSpec>,
    options: *const RLMeshResolveOptions,
    out: Out<*mut RLMeshAdapter>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let tags = tags.require("tags")?;
        let spec = spec.require("spec")?;
        let obs = crate::space_handle::require_spec(&obs)?;
        let act = crate::space_handle::require_spec(&act)?;
        let adapter = a::resolve(&tags.0, &obs, &act, &spec.0, unsafe {
            resolve_options(options)
        }?)?;
        out.give(RLMeshAdapter::new(adapter))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapters_resolve_from_contract(
    contract: Handle<crate::contract::RLMeshEnvContract>,
    spec: Handle<RLMeshModelSpec>,
    options: *const RLMeshResolveOptions,
    out: Out<*mut RLMeshAdapter>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let spec = spec.require("spec")?;
        let contract = contract.require("contract")?.wire();
        let contract = rlmesh::binding::env_contract_from_wire(contract)?;
        let adapter =
            a::resolve_from_contract(&contract, &spec.0, unsafe { resolve_options(options) }?)?;
        out.give(RLMeshAdapter::new(adapter))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapter_transform_obs(
    p: Handle<RLMeshAdapter>,
    v: Handle<RLMeshValue>,
    out: Out<*mut RLMeshValue>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let value = value_ref(&v)?.clone();
        let value = require(&p)?.call(|a| a.transform_obs(value))?;
        out.give(RLMeshValue::new(value))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapter_transform_action(
    p: Handle<RLMeshAdapter>,
    v: Handle<RLMeshValue>,
    out: Out<*mut RLMeshValue>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let value = value_ref(&v)?.clone();
        let value = require(&p)?.call(|a| a.transform_action(value))?;
        out.give(RLMeshValue::new(value))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapter_observe(
    p: Handle<RLMeshAdapter>,
    v: Handle<RLMeshValue>,
) -> RLMeshStatus {
    guard(|| {
        let value = value_ref(&v)?.clone();
        require(&p)?.call(|a| a.observe(value))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapter_reset(p: Handle<RLMeshAdapter>) -> RLMeshStatus {
    guard(|| require(&p)?.call(AdapterBase::reset))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapter_explain(
    p: Handle<RLMeshAdapter>,
    out: Out<RLMeshBytes>,
) -> RLMeshStatus {
    guard(|| ffi::bytes(out, require(&p)?.call(|a| a.explain())?))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapter_advisories_len(p: Handle<RLMeshAdapter>) -> usize {
    guard_value(0, || p.get().map_or(0, |a| a.notes.len()))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapter_advisories_get(
    p: Handle<RLMeshAdapter>,
    i: usize,
    out: Out<RLMeshAdvisory>,
) -> RLMeshStatus {
    guard(|| {
        let state = require(&p)?;
        let n = state
            .notes
            .get(i)
            .ok_or_else(|| CapiError::invalid_arg("advisory index out of range"))?;
        let v = view_advisory(n, &state.messages[i]);
        out.write_sized(v, "RLMeshAdvisory")
    })
}
