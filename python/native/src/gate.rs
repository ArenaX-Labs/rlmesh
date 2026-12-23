//! The one way from this extension's threads into Python, and back.
//!
//! Python before 3.14 ends a thread that asks for its lock while it shuts down by unwinding the
//! thread's stack, which Rust frames do not survive. Once the gate is closed, every thread but
//! the one that closed it stops here instead, for good and without Python's lock.

#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::cell::Cell;
use std::ffi::c_ulong;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::{Arc, PoisonError, Weak};

use pyo3::prelude::*;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::gen_stub_pyfunction;

static CLOSED: AtomicBool = AtomicBool::new(false);
/// Closed also for a call from within a user's code, which may only finish before.
static SEALED: AtomicBool = AtomicBool::new(false);
static THREADS: std::sync::Mutex<Vec<Weak<Entrant>>> = std::sync::Mutex::new(Vec::new());

struct Entrant {
    ident: c_ulong,
    process: u32,
    /// How many calls into Python it is in, one within the other.
    depth: AtomicUsize,
}

thread_local! {
    static THIS: Arc<Entrant> = register();
    static CLOSED_IT: Cell<bool> = const { Cell::new(false) };
}

#[allow(unsafe_code)]
fn register() -> Arc<Entrant> {
    unsafe extern "C" {
        fn PyThread_get_thread_ident() -> c_ulong;
    }
    let this = Arc::new(Entrant {
        // SAFETY: it needs neither Python's lock nor a thread state.
        ident: unsafe { PyThread_get_thread_ident() },
        process: std::process::id(),
        depth: AtomicUsize::new(0),
    });
    let mut threads = THREADS.lock().unwrap_or_else(PoisonError::into_inner);
    threads.retain(|thread| thread.strong_count() > 0);
    threads.push(Arc::downgrade(&this));
    this
}

struct Inside;

impl Drop for Inside {
    fn drop(&mut self) {
        let _ = THIS.try_with(|this| this.depth.fetch_sub(1, SeqCst));
    }
}

fn enter() -> Inside {
    debug_assert!(
        !rlmesh::binding::lock::holds_one(),
        "a thread asks for Python while it holds a lock that a thread in Python may wait for"
    );
    // Counted before the gate is looked at, as `close_gate` closes it before it counts.
    let stops = THIS.try_with(|this| {
        let outermost = this.depth.fetch_add(1, SeqCst) == 0;
        let closed = if outermost { &CLOSED } else { &SEALED };
        let stops = closed.load(SeqCst) && !CLOSED_IT.get();
        if stops {
            this.depth.fetch_sub(1, SeqCst);
        }
        stops
    });
    if stops == Ok(true) {
        park();
    }
    Inside
}

fn park() -> ! {
    #[cfg(unix)]
    if holds_python() {
        // SAFETY: it holds Python's lock, and never runs Python code again.
        #[allow(unsafe_code)]
        unsafe {
            pyo3::ffi::PyEval_SaveThread();
        }
    }
    loop {
        std::thread::park();
    }
}

#[cfg(unix)]
#[allow(unsafe_code)]
fn holds_python() -> bool {
    unsafe extern "C" {
        fn PyGILState_Check() -> std::ffi::c_int;
    }
    // Once Python has ended the first says yes to every thread, and the second knows none.
    // SAFETY: any thread may ask both, at any time.
    unsafe { PyGILState_Check() == 1 && !pyo3::ffi::PyGILState_GetThisThreadState().is_null() }
}

/// [`Python::attach`], through the gate.
pub(crate) fn attach<R>(call: impl for<'py> FnOnce(Python<'py>) -> R) -> R {
    let _inside = enter();
    Python::attach(call)
}

/// [`Python::try_attach`], through the gate.
pub(crate) fn try_attach<R>(call: impl for<'py> FnOnce(Python<'py>) -> R) -> Option<R> {
    let _inside = enter();
    Python::try_attach(call)
}

/// [`Python::detach`], through the gate on the way back.
pub(crate) fn detach<R: Send>(py: Python<'_>, call: impl FnOnce() -> R + Send) -> R {
    let (out, _inside) = py.detach(|| (call(), enter()));
    out
}

/// Whether Python is about to shut down: what would wait for another of our threads must not start.
pub(crate) fn is_closed() -> bool {
    CLOSED.load(SeqCst)
}

/// Refuses `what` once the gate is closed: its threads would stop at it, and it would never end.
pub(crate) fn check_open(what: &str) -> PyResult<()> {
    if is_closed() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
            "{what}: Python is shutting down"
        )));
    }
    Ok(())
}

/// Lets no thread of ours but this one into Python any more, nor back to it. A thread inside may
/// still use rlmesh to finish, until the gate is `sealed` too.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (sealed=false))]
pub fn close_gate(sealed: bool) {
    CLOSED_IT.set(true);
    CLOSED.store(true, SeqCst);
    SEALED.fetch_or(sealed, SeqCst);
}

/// The other threads that run Python code called from this extension, by `threading.get_ident()`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn threads_inside() -> Vec<c_ulong> {
    let me = THIS.with(Arc::as_ptr);
    THREADS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .filter_map(Weak::upgrade)
        .filter(|thread| {
            thread.process == std::process::id()
                && thread.depth.load(SeqCst) > 0
                && !std::ptr::eq(Arc::as_ptr(thread), me)
        })
        .map(|thread| thread.ident)
        .collect()
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    #[allow(unsafe_code)]
    fn no_thread_holds_the_lock_of_a_python_that_has_ended() {
        Python::initialize();
        assert!(!holds_python());
        // SAFETY: Python is there, and this test has its process to itself.
        unsafe {
            pyo3::ffi::PyGILState_Ensure();
            assert!(holds_python());
            pyo3::ffi::Py_FinalizeEx();
        }
        assert!(!holds_python());
    }
}
