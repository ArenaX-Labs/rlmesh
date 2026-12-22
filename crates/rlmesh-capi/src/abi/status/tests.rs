use super::*;
use std::ffi::CStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

fn text(ptr: *const c_char) -> Option<String> {
    (!ptr.is_null()).then(|| {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    })
}

fn fail_with(err: rlmesh::Error) -> RLMeshStatus {
    guard(|| Err(CapiError::from(err)))
}

#[test]
fn each_rust_error_returns_its_status_class_and_text() {
    let cases = [
        (
            rlmesh::Error::Internal("boom".into()),
            RLMeshStatus::Internal,
            RLMeshErrorClass::RLMeshException,
            "boom",
        ),
        (
            rlmesh::Error::Protocol("bad".into()),
            RLMeshStatus::Protocol,
            RLMeshErrorClass::ProtocolException,
            "bad",
        ),
        (
            rlmesh::Error::environment_recoverable("busy"),
            RLMeshStatus::Environment,
            RLMeshErrorClass::RecoverableEnvironmentException,
            "[INTERNAL] busy",
        ),
        (
            rlmesh::Error::model("declined"),
            RLMeshStatus::Model,
            RLMeshErrorClass::ModelException,
            "[INTERNAL] declined",
        ),
        (
            rlmesh::Error::invalid_argument("bad seed"),
            RLMeshStatus::InvalidArgument,
            RLMeshErrorClass::ValueError,
            "bad seed",
        ),
        (
            rlmesh::Error::Type("kind".into()),
            RLMeshStatus::Type,
            RLMeshErrorClass::TypeError,
            "kind",
        ),
        (
            rlmesh::Error::Runtime("closed".into()),
            RLMeshStatus::Runtime,
            RLMeshErrorClass::RuntimeError,
            "closed",
        ),
        (
            rlmesh::Error::Os("exists".into()),
            RLMeshStatus::Os,
            RLMeshErrorClass::OSError,
            "exists",
        ),
        (
            rlmesh::Error::Connection("reset".into()),
            RLMeshStatus::Connection,
            RLMeshErrorClass::ConnectionError,
            "reset",
        ),
        (
            rlmesh::Error::Timeout(Duration::from_secs(5), None),
            RLMeshStatus::Timeout,
            RLMeshErrorClass::TimeoutError,
            "operation timed out after 5s",
        ),
        (
            rlmesh::Error::Cancelled,
            RLMeshStatus::Cancelled,
            RLMeshErrorClass::KeyboardInterrupt,
            "cancelled",
        ),
    ];
    for (error, status, class, message) in cases {
        assert_eq!(fail_with(error), status);
        assert_eq!(rlmesh_last_error_status(), status);
        assert_eq!(rlmesh_last_error_class(), class);
        assert_eq!(text(rlmesh_last_error_message()).as_deref(), Some(message));
    }
}

#[test]
fn authored_timeout_text_survives_host_attachment() {
    let error = error_of_class(RLMeshErrorClass::TimeoutError, "scripted timeout");
    let error = rlmesh::binding::AttachedError::attach(error, 7usize);
    assert_eq!(error.class(), rlmesh::ErrorClass::TimeoutError);
    assert_eq!(error.to_string(), "scripted timeout");
    let error = CapiError::from(error);
    assert_eq!(error.status, RLMeshStatus::Timeout);
    assert_eq!(error.message, "scripted timeout");
}

#[test]
fn codes_are_read_only_for_the_classes_that_carry_one() {
    fail_with(rlmesh::Error::Environment(rlmesh::EnvironmentError {
        code: ErrorCode::Busy,
        message: "later".into(),
        is_recoverable: true,
        class: None,
    }));
    let mut code = -1;
    assert!(unsafe { rlmesh_last_error_code(&mut code) });
    assert_eq!(code, 4);
    assert_eq!(text(rlmesh_last_error_code_str()).as_deref(), Some("BUSY"));
    assert_eq!(rlmesh_last_error_is_recoverable(), 1);

    fail_with(rlmesh::Error::model("declined"));
    assert!(unsafe { rlmesh_last_error_code(&mut code) });
    assert_eq!(code, 10);
    assert_eq!(
        text(rlmesh_last_error_code_str()).as_deref(),
        Some("INTERNAL")
    );
    assert_eq!(rlmesh_last_error_is_recoverable(), 0);

    fail_with(rlmesh::Error::Connection("reset".into()));
    let mut untouched = 77;
    assert!(!unsafe { rlmesh_last_error_code(&mut untouched) });
    assert_eq!(untouched, 77);
    assert!(rlmesh_last_error_code_str().is_null());
    assert_eq!(rlmesh_last_error_is_recoverable(), 0);
}

#[test]
fn code_and_class_spellings_are_static_text() {
    assert_eq!(
        text(rlmesh_error_code_str(2)).as_deref(),
        Some("INVALID_ACTION")
    );
    assert_eq!(
        text(rlmesh_error_code_str(5)).as_deref(),
        Some("UNSUPPORTED")
    );
    assert!(rlmesh_error_code_str(7).is_null());
    assert_eq!(
        text(rlmesh_model_error_code_str(2)).as_deref(),
        Some("INVALID_REQUEST")
    );
    assert!(rlmesh_model_error_code_str(1).is_null());
    assert_eq!(
        text(rlmesh_error_class_name(
            RLMeshErrorClass::RecoverableEnvironmentException as c_int
        ))
        .as_deref(),
        Some("RecoverableEnvironmentException")
    );
    assert_eq!(
        text(rlmesh_error_class_name(RLMeshErrorClass::OSError as c_int)).as_deref(),
        Some("OSError")
    );
    assert!(rlmesh_error_class_name(0).is_null());
    assert!(rlmesh_error_class_name(14).is_null());
    for class in ErrorClass::ALL {
        let value = RLMeshErrorClass::from_rust(class) as c_int;
        assert_eq!(
            text(rlmesh_error_class_name(value)).as_deref(),
            Some(class.name())
        );
    }
}

#[test]
fn is_subclass_follows_python_mro() {
    use RLMeshErrorClass as C;
    let sub = |a: C, b: C| rlmesh_error_class_is_subclass(a as c_int, b as c_int);
    assert!(sub(C::ConnectionError, C::OSError));
    assert!(sub(C::RecoverableEnvironmentException, C::RLMeshException));
    assert!(sub(C::RLMeshException, C::RuntimeError));
    assert!(sub(C::ValueError, C::ValueError));
    assert!(!sub(C::ValueError, C::RLMeshException));
    assert!(!sub(C::Invalid, C::Invalid));
}

#[test]
fn a_panic_reports_the_rlmesh_exception_class() {
    let status = guard(|| panic!("boom"));
    assert_eq!(status, RLMeshStatus::Panic);
    assert_eq!(rlmesh_last_error_class(), RLMeshErrorClass::RLMeshException);
    assert!(rlmesh_error_class_is_subclass(
        rlmesh_last_error_class() as c_int,
        RLMeshErrorClass::RLMeshException as c_int
    ));
}

#[test]
fn a_callback_failing_without_an_error_names_its_status() {
    let _frame = CallbackFrame::enter();
    let rlmesh::Error::Internal(text) = crate::ffi::callback_error("hook", 4) else {
        panic!("a hook failure is the RLMeshException class");
    };
    assert_eq!(text, "callback failed with status 4");
    let rlmesh::Error::Environment(env) = crate::ffi::callback_error("env", -2) else {
        panic!("an env failure is the Environment class");
    };
    assert_eq!(env.message, "callback failed with status -2");
}

#[test]
fn a_callback_that_returns_a_failed_calls_status_keeps_that_calls_text() {
    let _frame = CallbackFrame::enter();
    let status = guard(|| Err(CapiError::type_error("expected 3 float32 elements"))) as i32;
    let rlmesh::Error::Model(model) = crate::ffi::callback_error("model", status) else {
        panic!("a predict failure is the Model class");
    };
    assert_eq!(model.message, "expected 3 float32 elements");
    assert_eq!(guard(|| Ok(())), RLMeshStatus::Ok);
    let rlmesh::Error::Model(handled) = crate::ffi::callback_error("model", status) else {
        panic!("a predict failure is the Model class");
    };
    assert_eq!(
        handled.message,
        format!("callback failed with status {status}")
    );
    let rlmesh::Error::Model(other) = crate::ffi::callback_error("model", status + 1) else {
        panic!("a predict failure is the Model class");
    };
    assert_eq!(
        other.message,
        format!("callback failed with status {}", status + 1)
    );
}

#[test]
fn adapter_resolution_is_a_value_error_with_its_own_class() {
    let status = guard(|| Err(rlmesh::Error::adapter_resolution("no bridge").into()));
    assert_eq!(status, RLMeshStatus::InvalidArgument);
    assert_eq!(
        rlmesh_last_error_class(),
        RLMeshErrorClass::AdapterResolutionError
    );
}

unsafe extern "C" fn free(p: *mut c_void) {
    let count = unsafe { Box::from_raw(p.cast::<Arc<AtomicUsize>>()) };
    count.fetch_add(1, Ordering::SeqCst);
    // Reentrant error reads must not meet a borrowed TLS slot.
    let _ = rlmesh_last_error_class();
}
fn payload(count: &Arc<AtomicUsize>) -> *mut c_void {
    Box::into_raw(Box::new(Arc::clone(count))).cast()
}
#[test]
fn nested_callbacks_restore_pending_class_text_and_payload() {
    let count = Arc::new(AtomicUsize::new(0));
    let frame = CallbackFrame::enter();
    store_last_error_class("outer", RLMeshErrorClass::TypeError as i32);
    rlmesh_ext_callback_set_error_payload(payload(&count), Some(free));
    {
        let _inner = CallbackFrame::enter();
        store_last_error_class("inner", RLMeshErrorClass::ValueError as i32);
        rlmesh_ext_callback_set_error_payload(payload(&count), Some(free));
        let error = crate::ffi::callback_error("context", 1);
        assert_eq!(error.class(), ErrorClass::ValueError);
        drop(error);
    }
    assert_eq!(count.load(Ordering::SeqCst), 1);
    let error = crate::ffi::callback_error("context", 1);
    assert_eq!(error.class(), ErrorClass::TypeError);
    assert_eq!(error.to_string(), "outer");
    drop(frame);
    std::thread::spawn(move || {
        assert_eq!(guard(|| Err(error.into())), RLMeshStatus::Type);
        let p = rlmesh_ext_last_error_take_payload();
        assert!(!p.is_null());
        assert!(rlmesh_ext_last_error_take_payload().is_null());
        unsafe { free(p) };
    })
    .join()
    .unwrap();
    assert_eq!(count.load(Ordering::SeqCst), 2);
}
#[test]
fn payloads_free_once_on_replacement_success_and_error_overwrite() {
    let count = Arc::new(AtomicUsize::new(0));
    {
        let _frame = CallbackFrame::enter();
        rlmesh_ext_callback_set_error_payload(payload(&count), Some(free));
        rlmesh_ext_callback_set_error_payload(payload(&count), Some(free));
        assert_eq!(count.load(Ordering::SeqCst), 1);
    }
    assert_eq!(count.load(Ordering::SeqCst), 2);
    let error = {
        let _frame = CallbackFrame::enter();
        rlmesh_ext_callback_set_error_payload(payload(&count), Some(free));
        store_last_error_class("bad", RLMeshErrorClass::TypeError as i32);
        crate::ffi::callback_error("context", 1)
    };
    let clone = error.clone();
    assert_eq!(guard(|| Err(error.into())), RLMeshStatus::Type);
    assert_eq!(
        guard(|| Err(CapiError::invalid_arg("replace"))),
        RLMeshStatus::InvalidArgument
    );
    assert_eq!(count.load(Ordering::SeqCst), 2);
    drop(clone);
    assert_eq!(count.load(Ordering::SeqCst), 3);
}

#[test]
fn the_error_text_drops_exactly_the_code_prefix() {
    for (err, code, expected) in [
        (
            rlmesh::Error::environment("[x] y"),
            Some("INTERNAL"),
            "[x] y",
        ),
        (
            rlmesh::Error::model("declined"),
            Some("INTERNAL"),
            "declined",
        ),
        (
            rlmesh::Error::Runtime("[INTERNAL] kept".into()),
            None,
            "[INTERNAL] kept",
        ),
    ] {
        fail_with(err);
        assert_eq!(text(rlmesh_last_error_code_str()).as_deref(), code);
        assert_eq!(text(rlmesh_last_error_text()).as_deref(), Some(expected));
    }
}
