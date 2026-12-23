//! What the library has to say to whoever runs it, told to the program as it happens.

use std::sync::Arc;

use napi::Status;
use napi::threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode::NonBlocking};
use napi_derive::napi;
use rlmesh::binding::ADVISORY_HOOK;

/// Calls `listener`, which keeps no process alive, with the advisories of each model that is fitted to an
/// environment here, for a run or a served model, and with the library's own warnings. A process has
/// one listener: the first.
#[napi]
pub fn on_advice(listener: ThreadsafeFunction<String, (), String, Status, false, true>) {
    let listener = Arc::new(listener);
    let warned = listener.clone();
    let hook = Box::new(move |message: &str| {
        listener.call(message.to_string(), NonBlocking);
    });
    if ADVISORY_HOOK.set(hook).is_ok() {
        rlmesh::set_warning_handler(Some(Box::new(move |warning| {
            warned.call(warning.message.clone(), NonBlocking);
            Ok(())
        })));
    }
}
