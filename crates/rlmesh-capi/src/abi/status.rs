#![allow(unsafe_code)]

use std::any::Any;
use std::cell::RefCell;
use std::ffi::{CString, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};

use rlmesh::{ErrorClass, ErrorCode, ModelErrorCode};

/// Integer values are stable (ABI).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RLMeshStatus {
    Ok = 0,
    InvalidArgument = 1,
    Environment = 3,
    Model = 4,
    Connection = 5,
    Timeout = 6,
    Panic = 7,
    Cancelled = 8,
    Protocol = 9,
    Type = 10,
    Runtime = 11,
    Os = 12,
    Internal = 99,
}

/// The exact class of the last error: `INVALID` (0) for none, then the 13
/// classes in the order of the cross-language error table.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RLMeshErrorClass {
    Invalid = 0,
    RLMeshException = 1,
    ProtocolException = 2,
    EnvironmentException = 3,
    RecoverableEnvironmentException = 4,
    ModelException = 5,
    ValueError = 6,
    AdapterResolutionError = 7,
    TypeError = 8,
    RuntimeError = 9,
    OSError = 10,
    ConnectionError = 11,
    TimeoutError = 12,
    KeyboardInterrupt = 13,
}

impl RLMeshErrorClass {
    pub(crate) fn from_c(value: i32) -> Option<Self> {
        Some(match value {
            1 => Self::RLMeshException,
            2 => Self::ProtocolException,
            3 => Self::EnvironmentException,
            4 => Self::RecoverableEnvironmentException,
            5 => Self::ModelException,
            6 => Self::ValueError,
            7 => Self::AdapterResolutionError,
            8 => Self::TypeError,
            9 => Self::RuntimeError,
            10 => Self::OSError,
            11 => Self::ConnectionError,
            12 => Self::TimeoutError,
            13 => Self::KeyboardInterrupt,
            _ => return None,
        })
    }

    fn from_rust(class: ErrorClass) -> Self {
        match class {
            ErrorClass::RLMeshException => Self::RLMeshException,
            ErrorClass::ProtocolException => Self::ProtocolException,
            ErrorClass::EnvironmentException => Self::EnvironmentException,
            ErrorClass::RecoverableEnvironmentException => Self::RecoverableEnvironmentException,
            ErrorClass::ModelException => Self::ModelException,
            ErrorClass::ValueError => Self::ValueError,
            ErrorClass::AdapterResolutionError => Self::AdapterResolutionError,
            ErrorClass::TypeError => Self::TypeError,
            ErrorClass::RuntimeError => Self::RuntimeError,
            ErrorClass::OSError => Self::OSError,
            ErrorClass::ConnectionError => Self::ConnectionError,
            ErrorClass::TimeoutError => Self::TimeoutError,
            ErrorClass::KeyboardInterrupt => Self::KeyboardInterrupt,
            _ => Self::RLMeshException,
        }
    }

    fn to_rust(value: c_int) -> Option<ErrorClass> {
        let index = usize::try_from(value).ok()?.checked_sub(1)?;
        ErrorClass::ALL.get(index).copied()
    }

    fn for_status(status: RLMeshStatus) -> Self {
        match status {
            RLMeshStatus::Ok => Self::Invalid,
            RLMeshStatus::InvalidArgument => Self::ValueError,
            RLMeshStatus::Type => Self::TypeError,
            RLMeshStatus::Environment => Self::EnvironmentException,
            RLMeshStatus::Model => Self::ModelException,
            RLMeshStatus::Connection => Self::ConnectionError,
            RLMeshStatus::Timeout => Self::TimeoutError,
            RLMeshStatus::Panic | RLMeshStatus::Internal => Self::RLMeshException,
            RLMeshStatus::Cancelled => Self::KeyboardInterrupt,
            RLMeshStatus::Protocol => Self::ProtocolException,
            RLMeshStatus::Runtime => Self::RuntimeError,
            RLMeshStatus::Os => Self::OSError,
        }
    }
}

fn status_for_class(class: ErrorClass) -> RLMeshStatus {
    match class {
        ErrorClass::ProtocolException => RLMeshStatus::Protocol,
        ErrorClass::EnvironmentException | ErrorClass::RecoverableEnvironmentException => {
            RLMeshStatus::Environment
        }
        ErrorClass::ModelException => RLMeshStatus::Model,
        ErrorClass::ValueError | ErrorClass::AdapterResolutionError => {
            RLMeshStatus::InvalidArgument
        }
        ErrorClass::TypeError => RLMeshStatus::Type,
        ErrorClass::RuntimeError => RLMeshStatus::Runtime,
        ErrorClass::OSError => RLMeshStatus::Os,
        ErrorClass::ConnectionError => RLMeshStatus::Connection,
        ErrorClass::TimeoutError => RLMeshStatus::Timeout,
        ErrorClass::KeyboardInterrupt => RLMeshStatus::Cancelled,
        _ => RLMeshStatus::Internal,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CapiCode {
    Env(ErrorCode),
    Model(ModelErrorCode),
}

impl CapiCode {
    fn wire(self) -> i32 {
        match self {
            Self::Env(code) => env_code_wire(code),
            Self::Model(code) => model_code_wire(code),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Env(code) => code.as_str(),
            Self::Model(code) => code.as_str(),
        }
    }
}

fn env_code_wire(code: ErrorCode) -> i32 {
    match code {
        ErrorCode::Unspecified => 0,
        ErrorCode::Timeout => 1,
        ErrorCode::InvalidAction => 2,
        ErrorCode::NotReady => 3,
        ErrorCode::Busy => 4,
        ErrorCode::Unsupported => 5,
        ErrorCode::Crashed => 11,
        ErrorCode::Cancelled => 12,
        ErrorCode::Closed => 13,
        _ => 10,
    }
}

fn model_code_wire(code: ModelErrorCode) -> i32 {
    match code {
        ModelErrorCode::Unspecified => 0,
        ModelErrorCode::InvalidRequest => 2,
        ModelErrorCode::NotConfigured => 3,
        ModelErrorCode::Busy => 4,
        ModelErrorCode::Unsupported => 5,
        ModelErrorCode::Cancelled => 12,
        ModelErrorCode::Closed => 13,
        _ => 10,
    }
}

fn env_code_from_wire(value: c_int) -> Option<ErrorCode> {
    Some(match value {
        0 => ErrorCode::Unspecified,
        1 => ErrorCode::Timeout,
        2 => ErrorCode::InvalidAction,
        3 => ErrorCode::NotReady,
        4 => ErrorCode::Busy,
        5 => ErrorCode::Unsupported,
        10 => ErrorCode::Internal,
        11 => ErrorCode::Crashed,
        12 => ErrorCode::Cancelled,
        13 => ErrorCode::Closed,
        _ => return None,
    })
}

fn model_code_from_wire(value: c_int) -> Option<ModelErrorCode> {
    Some(match value {
        0 => ModelErrorCode::Unspecified,
        2 => ModelErrorCode::InvalidRequest,
        3 => ModelErrorCode::NotConfigured,
        4 => ModelErrorCode::Busy,
        5 => ModelErrorCode::Unsupported,
        10 => ModelErrorCode::Internal,
        12 => ModelErrorCode::Cancelled,
        13 => ModelErrorCode::Closed,
        _ => return None,
    })
}

// The pointer is owned by the slot. Its deleter may run on any thread.
struct OpaquePayload {
    pointer: *mut c_void,
    free: Option<unsafe extern "C" fn(*mut c_void)>,
    tag: usize,
}
// SAFETY: the host promises that payload destruction is thread-safe.
unsafe impl Send for OpaquePayload {}
impl Drop for OpaquePayload {
    fn drop(&mut self) {
        if let Some(free) = self.free {
            unsafe { free(self.pointer) };
        }
    }
}
type HostPayload = Arc<Mutex<Option<OpaquePayload>>>;
thread_local! {
    static CALLBACK_PAYLOAD: RefCell<Option<HostPayload>> = const { RefCell::new(None) };
}
thread_local! {
    static CALLBACK_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
/// In a callback, a call that succeeds after one that failed shows the failure was handled, so
/// the callback's own error must not take its text.
fn forget_handled_error() {
    if CALLBACK_DEPTH.with(std::cell::Cell::get) > 0 {
        let handled = LAST_ERROR.with(|slot| slot.borrow_mut().take());
        drop(handled);
    }
}
pub(crate) struct CallbackFrame {
    message: Option<(String, bool)>,
    class: Option<RLMeshErrorClass>,
    payload: Option<HostPayload>,
}
impl CallbackFrame {
    pub(crate) fn enter() -> Self {
        let frame = Self {
            message: CALLBACK_MESSAGE.with(|s| s.borrow_mut().take()),
            class: CALLBACK_CLASS.with(|s| s.take()),
            payload: CALLBACK_PAYLOAD.with(|s| s.borrow_mut().take()),
        };
        CALLBACK_DEPTH.with(|depth| depth.set(depth.get() + 1));
        // A new callback must not observe an earlier request's last error.
        let previous = LAST_ERROR.with(|slot| slot.borrow_mut().take());
        drop(previous);
        frame
    }
}
impl Drop for CallbackFrame {
    fn drop(&mut self) {
        CALLBACK_DEPTH.with(|depth| depth.set(depth.get() - 1));
        CALLBACK_MESSAGE.with(|s| *s.borrow_mut() = self.message.take());
        CALLBACK_CLASS.with(|s| s.set(self.class.take()));
        // Drop the replaced payload outside the TLS borrow so its deleter may reenter.
        let previous = CALLBACK_PAYLOAD.with(|s| s.replace(self.payload.take()));
        drop(previous);
    }
}
// A callback runs on a tokio worker thread, not the export caller's, so errors travel by value to the outermost export,
// which writes the last-error slot on the caller's thread.
thread_local! {
    static CALLBACK_MESSAGE: RefCell<Option<(String, bool)>> = const { RefCell::new(None) };
}
pub(crate) fn callback_message() -> String {
    CALLBACK_MESSAGE.with(|s| s.borrow().as_ref().map(|v| v.0.clone()).unwrap_or_default())
}
/// The text of the library call that failed with `status` in this callback, if it is the one the
/// callback returns.
pub(crate) fn failed_call_text(status: i32) -> Option<String> {
    LAST_ERROR.with(|slot| {
        let slot = slot.borrow();
        let last = slot.as_ref().filter(|last| last.status as i32 == status)?;
        Some(last.text.to_string_lossy().into_owned())
    })
}
pub(crate) fn callback_recoverable() -> bool {
    CALLBACK_MESSAGE.with(|s| s.borrow().as_ref().is_some_and(|v| v.1))
}
pub(crate) fn attach_callback_payload(error: rlmesh::Error) -> rlmesh::Error {
    let payload = CALLBACK_PAYLOAD.with(|slot| slot.borrow_mut().take());
    match payload {
        Some(p) => rlmesh::binding::AttachedError::attach(error, p),
        None => error,
    }
}
/// Record an owned opaque payload for the current callback failure.
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_ext_callback_set_error_payload(
    pointer: *mut c_void,
    free: Option<unsafe extern "C" fn(*mut c_void)>,
) {
    rlmesh_ext_callback_set_tagged_error_payload(pointer, free, std::ptr::null());
}
/// Attach an opaque type/domain tag; the library never dereferences it.
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_ext_callback_set_tagged_error_payload(
    pointer: *mut c_void,
    free: Option<unsafe extern "C" fn(*mut c_void)>,
    tag: *const c_void,
) {
    let previous = CALLBACK_PAYLOAD.with(|slot| {
        slot.replace(Some(Arc::new(Mutex::new(Some(OpaquePayload {
            pointer,
            free,
            tag: tag as usize,
        })))))
    });
    drop(previous);
}
/// Transfer the failing caller's last host exception. A second take is NULL.
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_ext_last_error_take_payload() -> *mut c_void {
    let Some(mut owned) = take_last_payload() else {
        return std::ptr::null_mut();
    };
    owned.free = None;
    owned.pointer
}
fn take_last_payload() -> Option<OpaquePayload> {
    let payload = LAST_ERROR.with(|slot| slot.borrow_mut().as_mut()?.payload.take())?;
    payload.lock().unwrap_or_else(|p| p.into_inner()).take()
}
/// Transfer a payload together with its owner's deleter and opaque tag.
/// Invalid output arguments do not consume the payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_ext_last_error_take_payload_owned(
    out: *mut *mut c_void,
    free: *mut Option<unsafe extern "C" fn(*mut c_void)>,
    tag: *mut *const c_void,
) -> RLMeshStatus {
    guard(|| {
        if out.is_null() || free.is_null() || tag.is_null() {
            let mut error = CapiError::invalid_arg("payload, deleter and tag outputs are required");
            // Recording this argument error must retain the original payload.
            error.payload = LAST_ERROR
                .with(|slot| slot.borrow().as_ref().and_then(|last| last.payload.clone()));
            return Err(error);
        }
        // SAFETY: the caller supplies three distinct writable output slots.
        unsafe {
            out.write(std::ptr::null_mut());
            free.write(None);
            tag.write(std::ptr::null());
        }
        if let Some(mut owned) = take_last_payload() {
            // SAFETY: these output slots were validated above; transfer only
            // the deleter, so dropping the envelope cannot free the payload.
            unsafe {
                out.write(owned.pointer);
                free.write(owned.free.take());
                tag.write(owned.tag as *const c_void);
            }
        }
        Ok(())
    })
}

pub(crate) struct CapiError {
    payload: Option<HostPayload>,
    pub status: RLMeshStatus,
    pub class: RLMeshErrorClass,
    pub code: Option<CapiCode>,
    pub message: String,
    pub recoverable: bool,
}

impl CapiError {
    pub(crate) fn new(status: RLMeshStatus, message: impl Into<String>) -> Self {
        Self {
            status,
            payload: None,
            class: RLMeshErrorClass::for_status(status),
            code: None,
            message: message.into(),
            recoverable: false,
        }
    }
    pub(crate) fn invalid_arg(message: impl Into<String>) -> Self {
        Self::new(RLMeshStatus::InvalidArgument, message)
    }
    pub(crate) fn type_error(message: impl Into<String>) -> Self {
        Self::new(RLMeshStatus::Type, message)
    }
}

impl From<rlmesh::Error> for CapiError {
    fn from(err: rlmesh::Error) -> Self {
        let class = err.class();
        let (bare, payload) = match &err {
            rlmesh::Error::Attached(attached) => {
                (attached.error(), attached.payload::<HostPayload>().cloned())
            }
            error => (error, None),
        };
        let code = match bare {
            rlmesh::Error::Environment(error) => Some(CapiCode::Env(error.code)),
            rlmesh::Error::Model(error) => Some(CapiCode::Model(error.code)),
            _ => None,
        };
        Self {
            payload,
            status: status_for_class(class),
            class: RLMeshErrorClass::from_rust(class),
            code,
            recoverable: err.is_recoverable(),
            message: err.to_string(),
        }
    }
}

struct LastError {
    payload: Option<HostPayload>,
    message: CString,
    text: CString,
    recoverable: bool,
    status: RLMeshStatus,
    class: RLMeshErrorClass,
    code: Option<CapiCode>,
    code_text: Option<CString>,
}

thread_local! {
    static LAST_ERROR: RefCell<Option<LastError>> = const { RefCell::new(None) };
}

fn store(err: &CapiError) {
    let without_nul = |text: &str| CString::new(text.replace('\0', "")).unwrap_or_default();
    let message = without_nul(&err.message);
    let text = without_nul(
        err.code
            .and_then(|code| {
                err.message
                    .strip_prefix('[')?
                    .strip_prefix(code.as_str())?
                    .strip_prefix("] ")
            })
            .unwrap_or(&err.message),
    );
    let code_text = err
        .code
        .map(|code| CString::new(code.as_str()).expect("code spellings contain no NUL"));
    let previous = LAST_ERROR.with(|slot| {
        slot.replace(Some(LastError {
            payload: err.payload.clone(),
            message,
            text,
            recoverable: err.recoverable,
            status: err.status,
            class: err.class,
            code: err.code,
            code_text,
        }))
    });
    drop(previous);
}

pub(crate) fn store_last_error(message: &str, recoverable: bool, status: RLMeshStatus) {
    let mut err = CapiError::new(status, message);
    err.recoverable = recoverable;
    store(&err);
    CALLBACK_MESSAGE.with(|s| *s.borrow_mut() = Some((message.to_owned(), recoverable)));
    CALLBACK_CLASS.with(|slot| slot.set(None));
}

pub(crate) fn store_last_error_class(message: &str, class: i32) {
    let class = RLMeshErrorClass::from_c(class).unwrap_or(RLMeshErrorClass::RLMeshException);
    let error = error_of_class(class, message);
    let mut err = CapiError::from(error);
    err.message = message.to_string();
    store(&err);
    CALLBACK_MESSAGE.with(|s| *s.borrow_mut() = Some((message.to_owned(), false)));
    CALLBACK_CLASS.with(|slot| slot.set(Some(class)));
}

thread_local! {
    static CALLBACK_CLASS: std::cell::Cell<Option<RLMeshErrorClass>> =
        const { std::cell::Cell::new(None) };
}

pub(crate) fn take_callback_class() -> Option<RLMeshErrorClass> {
    CALLBACK_CLASS.with(|slot| slot.take())
}

pub(crate) fn error_of_class(class: RLMeshErrorClass, message: &str) -> rlmesh::Error {
    use rlmesh::Error;
    let message = message.to_string();
    match class {
        RLMeshErrorClass::ProtocolException => Error::Protocol(message),
        RLMeshErrorClass::EnvironmentException => Error::environment(message),
        RLMeshErrorClass::RecoverableEnvironmentException => {
            Error::environment_recoverable(message)
        }
        RLMeshErrorClass::ModelException => Error::model(message),
        RLMeshErrorClass::ValueError => Error::invalid_argument(message),
        RLMeshErrorClass::AdapterResolutionError => Error::adapter_resolution(message),
        RLMeshErrorClass::TypeError => Error::Type(message),
        RLMeshErrorClass::RuntimeError => Error::Runtime(message),
        RLMeshErrorClass::OSError => Error::Os(message),
        RLMeshErrorClass::ConnectionError => Error::Connection(message),
        RLMeshErrorClass::TimeoutError => rlmesh::binding::AttachedError::with_message(
            Error::Timeout(std::time::Duration::ZERO, None),
            message,
        ),
        RLMeshErrorClass::KeyboardInterrupt => Error::Cancelled,
        RLMeshErrorClass::RLMeshException | RLMeshErrorClass::Invalid => Error::Internal(message),
    }
}

pub(crate) fn last_error_recoverable() -> bool {
    LAST_ERROR.with(|slot| slot.borrow().as_ref().is_some_and(|last| last.recoverable))
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "panic in rlmesh-capi".to_string()
    }
}

fn store_panic(payload: Box<dyn Any + Send>) {
    store(&CapiError::new(RLMeshStatus::Panic, panic_message(payload)));
}

pub(crate) fn guard<F>(f: F) -> RLMeshStatus
where
    F: FnOnce() -> Result<(), CapiError>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            forget_handled_error();
            RLMeshStatus::Ok
        }
        Ok(Err(err)) => {
            store(&err);
            err.status
        }
        Err(payload) => {
            store_panic(payload);
            RLMeshStatus::Panic
        }
    }
}

pub(crate) fn guard_ptr<T, F>(f: F) -> *mut T
where
    F: FnOnce() -> Result<*mut T, CapiError>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(err)) => {
            store(&err);
            std::ptr::null_mut()
        }
        Err(payload) => {
            store_panic(payload);
            std::ptr::null_mut()
        }
    }
}

pub(crate) fn guard_value<T, F>(default: T, f: F) -> T
where
    F: FnOnce() -> T,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(value) => value,
        Err(payload) => {
            store_panic(payload);
            default
        }
    }
}

/// Valid until the next RLMesh call on this thread; NULL if none. Read only
/// after a nonzero status.
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_last_error_message() -> *const c_char {
    LAST_ERROR.with(|slot| match &*slot.borrow() {
        Some(last) => last.message.as_ptr(),
        None => std::ptr::null(),
    })
}

/// The same error's message without the `[CODE] ` an environment or model error's
/// starts with. Valid until the next RLMesh call on this thread; NULL if none.
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_last_error_text() -> *const c_char {
    LAST_ERROR.with(|slot| match &*slot.borrow() {
        Some(last) => last.text.as_ptr(),
        None => std::ptr::null(),
    })
}

/// The status the most recent failing call on this thread recorded — the code a
/// status-returning call would have returned. This is the only status channel
/// the pointer-returning exports have (they report failure as NULL).
/// `RLMESH_OK` when no error is recorded.
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_last_error_status() -> RLMeshStatus {
    LAST_ERROR.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or(RLMeshStatus::Ok, |last| last.status)
    })
}

/// Python's `getattr(exc, "is_recoverable", False)`: nonzero only for a
/// recoverable Environment or Model error.
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_last_error_is_recoverable() -> c_int {
    c_int::from(last_error_recoverable())
}

/// The exact class of the last error on this thread; `INVALID` when none.
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_last_error_class() -> RLMeshErrorClass {
    LAST_ERROR.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or(RLMeshErrorClass::Invalid, |last| last.class)
    })
}

/// Write the last error's code (the wire number of an `RLMeshErrorCode` for the
/// Environment family, of an `RLMeshModelErrorCode` for the Model class) and
/// return true; return false with `*out` untouched when the class carries no
/// code. A NULL `out` only reports whether there is a code.
///
/// # Safety
/// `out` is NULL or points to a writable `int32_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_last_error_code(out: *mut i32) -> bool {
    let code = LAST_ERROR.with(|slot| slot.borrow().as_ref().and_then(|last| last.code));
    match code {
        Some(code) => {
            if let Some(out) = unsafe { out.as_mut() } {
                *out = code.wire();
            }
            true
        }
        None => false,
    }
}

/// The last error's code as Python's `code` text (`"INVALID_ACTION"`); NULL
/// when the class carries no code. Valid until the next RLMesh call on this
/// thread.
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_last_error_code_str() -> *const c_char {
    LAST_ERROR.with(|slot| {
        slot.borrow()
            .as_ref()
            .and_then(|last| last.code_text.as_ref())
            .map_or(std::ptr::null(), |text| text.as_ptr())
    })
}

fn static_cstr(text: Option<&'static str>) -> *const c_char {
    macro_rules! table {
        ($($name:literal),*) => {
            match text {
                $(Some($name) => concat!($name, "\0").as_ptr().cast(),)*
                _ => std::ptr::null(),
            }
        };
    }
    table!(
        "UNSPECIFIED",
        "TIMEOUT",
        "INVALID_ACTION",
        "NOT_READY",
        "BUSY",
        "UNSUPPORTED",
        "INTERNAL",
        "CRASHED",
        "CANCELLED",
        "CLOSED",
        "INVALID_REQUEST",
        "NOT_CONFIGURED"
    )
}

/// The text of an env error code (`"BUSY"`); NULL for an unknown value. The
/// string is static.
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_error_code_str(code: c_int) -> *const c_char {
    static_cstr(env_code_from_wire(code).map(ErrorCode::as_str))
}

/// The text of a model error code (`"INVALID_REQUEST"`); NULL for an unknown
/// value. The string is static.
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_model_error_code_str(code: c_int) -> *const c_char {
    static_cstr(model_code_from_wire(code).map(ModelErrorCode::as_str))
}

/// Python's spelling of a class (`"RecoverableEnvironmentException"`); NULL for
/// `INVALID` or an unknown value. The string is static.
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_error_class_name(class: c_int) -> *const c_char {
    macro_rules! names {
        ($($class:ident),*) => {
            match RLMeshErrorClass::to_rust(class) {
                $(Some(ErrorClass::$class) => concat!(stringify!($class), "\0").as_ptr().cast(),)*
                _ => std::ptr::null(),
            }
        };
    }
    names!(
        RLMeshException,
        ProtocolException,
        EnvironmentException,
        RecoverableEnvironmentException,
        ModelException,
        ValueError,
        AdapterResolutionError,
        TypeError,
        RuntimeError,
        OSError,
        ConnectionError,
        TimeoutError,
        KeyboardInterrupt
    )
}

/// Class inheritance test: reflexive and transitive over the class hierarchy
/// (`CONNECTION_ERROR` is a subclass of `OS_ERROR`). False when either value
/// is `INVALID` or unknown.
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_error_class_is_subclass(class: c_int, base: c_int) -> bool {
    match (
        RLMeshErrorClass::to_rust(class),
        RLMeshErrorClass::to_rust(base),
    ) {
        (Some(class), Some(base)) => class.is_subclass_of(base),
        _ => false,
    }
}

#[cfg(test)]
mod tests;
