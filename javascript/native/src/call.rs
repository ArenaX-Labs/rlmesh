//! Calls from the library's threads to the program's functions, which run on the JS thread.

use std::sync::{Arc, mpsc};
use std::time::Duration;

use napi::bindgen_prelude::{FromNapiValue, JsObjectValue, JsValuesTupleIntoVec, Object, Promise};
use napi::threadsafe_function::ThreadsafeFunction;
use napi::{Result, Status, sys, tokio};
use rlmesh::Error;
use tokio_util::sync::CancellationToken;

use crate::errors::{SERVER_CLOSED, core_err, failed};

/// A function of the program. The package wraps each one (`toNativeCallback`), so that it never throws
/// and answers with a [`Reply`]. A callback keeps no process alive.
pub type Callback<A, R> = Arc<ThreadsafeFunction<A, Promise<Reply<R>>, A, Status, false, true>>;

/// `{ value }`, or `{ error }`, `{ name, message }` of what the function threw.
pub struct Reply<R>(std::result::Result<R, Thrown>);

/// An error the program threw.
pub struct Thrown {
    name: String,
    message: String,
}

impl Thrown {
    /// An environment's error, in the class that reaches a client in another language.
    pub fn in_environment(self) -> Error {
        match self.name.as_str() {
            "RangeError" => Error::invalid_argument(self.message),
            "TypeError" => Error::Type(self.message),
            "Error" => Error::environment(self.message),
            name => Error::environment(format!("{name}: {}", self.message)),
        }
    }

    pub fn in_model(self) -> Error {
        match self.name.as_str() {
            "Error" => Error::model(self.message),
            name => Error::model(format!("{name}: {}", self.message)),
        }
    }
}

#[allow(
    unsafe_code,
    reason = "the trait's method is unsafe; it only reads the object it was given"
)]
impl<R: FromNapiValue> FromNapiValue for Reply<R> {
    unsafe fn from_napi_value(env: sys::napi_env, value: sys::napi_value) -> Result<Self> {
        let reply = unsafe { Object::from_napi_value(env, value) }?;
        Ok(Self(match reply.get::<Object>("error")? {
            Some(error) => Err(Thrown {
                name: error.get_named_property("name")?,
                message: error.get_named_property("message")?,
            }),
            None => Ok(reply.get_named_property_unchecked("value")?),
        }))
    }
}

/// Runs `work`, which blocks, on a thread of its own: the library refuses to block one of a runtime's.
pub async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> rlmesh::Result<T> + Send + 'static,
) -> Result<T> {
    let (done, finished) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || done.send(work()));
    match finished.await {
        Ok(result) => result.map_err(|err| core_err(&err)),
        Err(_) => Err(failed("the library's thread stopped")),
    }
}

/// Calls `f` on the JS thread and waits for its answer. Once `stop` is cancelled it waits only
/// `grace` more, so that a function which never answers holds up nobody.
pub fn ask<A, R>(
    f: &Callback<A, R>,
    args: A,
    stop: &CancellationToken,
    grace: Duration,
) -> rlmesh::Result<std::result::Result<R, Thrown>>
where
    A: JsValuesTupleIntoVec + Send + 'static,
    R: FromNapiValue + Send + 'static,
{
    let (f, stop) = (f.clone(), stop.clone());
    let (answer, answered) = mpsc::sync_channel(1);
    // This thread may be driving a runtime of its own, so the wait for the promise is on Node's.
    napi::bindgen_prelude::spawn(async move {
        let asked = async { f.call_async(args).await?.await };
        let given_up = async {
            stop.cancelled().await;
            tokio::time::sleep(grace).await;
        };
        let _ = answer.send(tokio::select! {
            reply = asked => reply.map_err(|err| Error::Type(err.reason.to_string())),
            () = given_up => Err(Error::Runtime(SERVER_CLOSED.into())),
        });
    });
    answered
        .recv()
        .unwrap_or(Err(Error::Cancelled))
        .map(|reply| reply.0)
}
