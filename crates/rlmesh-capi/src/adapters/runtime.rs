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
    out: *mut *mut RLMeshObsTransform,
) -> RLMeshStatus {
    guard(|| {
        unsafe {
            // SAFETY: the FFI contract supplies live handles and writable output storage.
            write_out(out, std::ptr::null_mut())
        }?;
        let f = f.ok_or_else(|| CapiError::type_error("transform function is required"))?;
        let owner = Arc::new(Owner {
            user: user as usize,
            free,
            owned: AtomicBool::new(false),
        });
        let captured = Arc::clone(&owner);
        let value =
            a::ObsTransform::from(move |input: &Value| value_call(f, captured.user, input.clone()));
        unsafe {
            // SAFETY: the FFI contract supplies live handles and writable output storage.
            write_out(out, Box::into_raw(Box::new(RLMeshObsTransform(value))))
        }?;
        owner.owned.store(true, Ordering::Release);
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_obs_transform_free(p: *mut RLMeshObsTransform) {
    guard_value((), || {
        if !p.is_null() {
            drop(unsafe { Box::from_raw(p) })
        }
    })
}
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
unsafe fn require<'a>(p: *const RLMeshAdapter) -> Result<&'a RLMeshAdapter, CapiError> {
    unsafe { p.as_ref() }.ok_or_else(|| CapiError::invalid_arg("null adapter"))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapter_free(p: *mut RLMeshAdapter) {
    guard_value((), || {
        if !p.is_null() {
            drop(unsafe { Box::from_raw(p) })
        }
    })
}
unsafe fn resolve_options(p: *const RLMeshResolveOptions) -> Result<a::ResolveOptions, CapiError> {
    if p.is_null() {
        Ok(Default::default())
    } else {
        unsafe { parse_resolve_options(p) }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapters_resolve(
    tags: *const RLMeshEnvTags,
    obs: *const crate::spaces::RLMeshSpaceSpec,
    act: *const crate::spaces::RLMeshSpaceSpec,
    spec: *const RLMeshModelSpec,
    options: *const RLMeshResolveOptions,
    out: *mut *mut RLMeshAdapter,
) -> RLMeshStatus {
    guard(|| {
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, std::ptr::null_mut())
        }?;
        let tags = unsafe { tags.as_ref() }.ok_or_else(|| CapiError::invalid_arg("null tags"))?;
        let spec = unsafe { spec.as_ref() }.ok_or_else(|| CapiError::invalid_arg("null spec"))?;
        let obs = unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            crate::space_handle::require_spec(obs)
        }?;
        let act = unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            crate::space_handle::require_spec(act)
        }?;
        let adapter = a::resolve(&tags.0, &obs, &act, &spec.0, unsafe {
            resolve_options(options)
        }?)?;
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, Box::into_raw(Box::new(RLMeshAdapter::new(adapter))))
        }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapters_resolve_from_contract(
    contract: *const crate::contract::RLMeshEnvContract,
    spec: *const RLMeshModelSpec,
    options: *const RLMeshResolveOptions,
    out: *mut *mut RLMeshAdapter,
) -> RLMeshStatus {
    guard(|| {
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, std::ptr::null_mut())
        }?;
        let spec = unsafe { spec.as_ref() }.ok_or_else(|| CapiError::invalid_arg("null spec"))?;
        let wire = unsafe { crate::contract::RLMeshEnvContract::as_ref(contract) }
            .ok_or_else(|| CapiError::invalid_arg("null contract"))?;
        let contract = rlmesh::binding::env_contract_from_wire(wire)?;
        let adapter =
            a::resolve_from_contract(&contract, &spec.0, unsafe { resolve_options(options) }?)?;
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, Box::into_raw(Box::new(RLMeshAdapter::new(adapter))))
        }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapter_transform_obs(
    p: *mut RLMeshAdapter,
    v: *const RLMeshValue,
    out: *mut *mut RLMeshValue,
) -> RLMeshStatus {
    guard(|| {
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, std::ptr::null_mut())
        }?;
        let value = unsafe { value_ref(v) }?.clone();
        let value = unsafe { require(p) }?.call(|a| a.transform_obs(value))?;
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, into_handle(value))
        }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapter_transform_action(
    p: *mut RLMeshAdapter,
    v: *const RLMeshValue,
    out: *mut *mut RLMeshValue,
) -> RLMeshStatus {
    guard(|| {
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, std::ptr::null_mut())
        }?;
        let value = unsafe { value_ref(v) }?.clone();
        let value = unsafe { require(p) }?.call(|a| a.transform_action(value))?;
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, into_handle(value))
        }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapter_observe(
    p: *mut RLMeshAdapter,
    v: *const RLMeshValue,
) -> RLMeshStatus {
    guard(|| {
        let value = unsafe { value_ref(v) }?.clone();
        unsafe { require(p) }?.call(|a| a.observe(value))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapter_reset(p: *mut RLMeshAdapter) -> RLMeshStatus {
    guard(|| unsafe { require(p) }?.call(AdapterBase::reset))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapter_explain(
    p: *const RLMeshAdapter,
    out: *mut RLMeshBytes,
) -> RLMeshStatus {
    guard(|| ffi::bytes(out, unsafe { require(p) }?.call(|a| a.explain())?))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapter_advisories_len(p: *const RLMeshAdapter) -> usize {
    guard_value(0, || unsafe { p.as_ref() }.map_or(0, |a| a.notes.len()))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_adapter_advisories_get(
    p: *const RLMeshAdapter,
    i: usize,
    out: *mut RLMeshAdvisory,
) -> RLMeshStatus {
    guard(|| {
        let state = unsafe { require(p) }?;
        let n = state
            .notes
            .get(i)
            .ok_or_else(|| CapiError::invalid_arg("advisory index out of range"))?;
        let mut arena = Arena::default();
        let mut v = view_advisory(&mut arena, n);
        v.message = state.messages[i].as_ptr();
        unsafe { out_struct(out, v, "RLMeshAdvisory") }
    })
}
