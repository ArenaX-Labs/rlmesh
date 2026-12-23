//! Warnings with RLMesh's categories.

use std::collections::HashSet;
use std::fmt;
use std::sync::{Arc, Mutex, RwLock};

use crate::Result;

/// A warning category.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum WarningCategory {
    /// `UserWarning`.
    UserWarning,
    /// `RuntimeWarning`.
    RuntimeWarning,
    /// `rlmesh.WorkflowEditionWarning`, a `UserWarning`.
    WorkflowEditionWarning,
}

impl WarningCategory {
    /// The class name (`"WorkflowEditionWarning"`).
    pub fn name(self) -> &'static str {
        match self {
            WarningCategory::UserWarning => "UserWarning",
            WarningCategory::RuntimeWarning => "RuntimeWarning",
            WarningCategory::WorkflowEditionWarning => "WorkflowEditionWarning",
        }
    }

    /// Class inheritance test: reflexive, and `WorkflowEditionWarning` is a
    /// `UserWarning`.
    pub fn is_subclass_of(self, other: WarningCategory) -> bool {
        self == other
            || (self == WarningCategory::WorkflowEditionWarning
                && other == WarningCategory::UserWarning)
    }
}

impl fmt::Display for WarningCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One warning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Warning {
    /// Its category.
    pub category: WarningCategory,
    /// Its text.
    pub message: String,
}

impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.category, self.message)
    }
}

/// A warning handler: returns `Err` to fail the operation that warned.
pub type WarningHandler = Box<dyn Fn(&Warning) -> Result<()> + Send + Sync>;

type SharedHandler = Arc<dyn Fn(&Warning) -> Result<()> + Send + Sync>;

static HANDLER: RwLock<Option<SharedHandler>> = RwLock::new(None);

/// Install the process-wide warning handler; `None` restores the default (stderr, each
/// distinct warning once).
pub fn set_warning_handler(handler: Option<WarningHandler>) {
    let handler: Option<SharedHandler> = handler.map(SharedHandler::from);
    let previous = {
        let mut slot = HANDLER.write().unwrap_or_else(|err| err.into_inner());
        std::mem::replace(&mut *slot, handler)
    };
    // Dropped outside the lock: a handler's drop (a C `free_user_data`) may install another handler.
    drop(previous);
}

thread_local! {
    static HELD: std::cell::RefCell<Option<Vec<Warning>>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f` and returns what it warned of, for the caller to [`send`] once it holds no lock: a
/// handler may run a user's code, and wait for a thread that wants that lock.
pub(crate) fn held_back<R>(f: impl FnOnce() -> R) -> (R, Vec<Warning>) {
    struct Restore(Option<Vec<Warning>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            HELD.with(|held| *held.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(HELD.with(|held| held.replace(Some(Vec::new()))));
    let out = f();
    (out, HELD.with(|held| held.take()).unwrap_or_default())
}

pub(crate) fn warn(category: WarningCategory, message: impl Into<String>) -> Result<()> {
    let warning = Warning {
        category,
        message: message.into(),
    };
    let warning = HELD.with(|held| match &mut *held.borrow_mut() {
        Some(held) => {
            held.push(warning);
            None
        }
        None => Some(warning),
    });
    warning.map_or(Ok(()), send)
}

pub(crate) fn send(warning: Warning) -> Result<()> {
    if let Some(work) = work_context() {
        check_cancelled()?;
        let (reply, result) = std::sync::mpsc::sync_channel(1);
        work.warnings
            .send((warning, reply))
            .map_err(|_| crate::Error::Cancelled)?;
        return result.recv().unwrap_or(Err(crate::Error::Cancelled));
    }
    deliver(&warning)
}

fn deliver(warning: &Warning) -> Result<()> {
    let handler = HANDLER
        .read()
        .unwrap_or_else(|err| err.into_inner())
        .clone();
    match handler {
        Some(handler) => handler(warning),
        None => {
            default_handler(warning);
            Ok(())
        }
    }
}

#[allow(clippy::print_stderr)]
fn default_handler(warning: &Warning) {
    static SEEN: Mutex<Option<HashSet<(WarningCategory, String)>>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|err| err.into_inner());
    if seen
        .get_or_insert_with(HashSet::new)
        .insert((warning.category, warning.message.clone()))
    {
        eprintln!("rlmesh: {warning}");
    }
}

type WarningRequest = (Warning, std::sync::mpsc::SyncSender<Result<()>>);

#[derive(Clone)]
pub(crate) struct WorkContext {
    cancelled: Arc<std::sync::atomic::AtomicBool>,
    warnings: tokio::sync::mpsc::UnboundedSender<WarningRequest>,
}

thread_local! {
    static WORK: std::cell::RefCell<Option<WorkContext>> = const { std::cell::RefCell::new(None) };
}

pub(crate) fn work_context() -> Option<WorkContext> {
    WORK.with(|work| work.borrow().clone())
}

pub(crate) fn check_cancelled() -> Result<()> {
    if work_context().is_some_and(|work| work.cancelled.load(std::sync::atomic::Ordering::SeqCst)) {
        Err(crate::Error::Cancelled)
    } else {
        Ok(())
    }
}

pub(crate) fn with_work<R>(work: Option<WorkContext>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<WorkContext>);
    impl Drop for Restore {
        fn drop(&mut self) {
            WORK.with(|work| *work.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(WORK.with(|slot| slot.replace(work)));
    f()
}

pub(crate) async fn blocking<R: Send + 'static>(
    f: impl FnOnce() -> R + Send + 'static,
) -> Result<R> {
    use std::future::Future;
    use std::task::Poll;
    struct Cancel(Arc<std::sync::atomic::AtomicBool>);
    impl Drop for Cancel {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
    let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let _cancel = Cancel(cancelled.clone());
    let (warnings, mut incoming) = tokio::sync::mpsc::unbounded_channel();
    let work = WorkContext {
        cancelled,
        warnings,
    };
    let mut job = tokio::task::spawn_blocking(move || {
        with_work(Some(work), || {
            check_cancelled()?;
            Ok(f())
        })
    });
    std::future::poll_fn(move |cx| {
        while let Poll::Ready(Some((warning, reply))) = incoming.poll_recv(cx) {
            let _ = reply.send(deliver(&warning));
        }
        match std::pin::Pin::new(&mut job).poll(cx) {
            Poll::Ready(Ok(out)) => Poll::Ready(out),
            Poll::Ready(Err(err)) => Poll::Ready(Err(crate::Error::Internal(format!(
                "model task panicked: {err}"
            )))),
            Poll::Pending => Poll::Pending,
        }
    })
    .await
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Error;

    pub(crate) static HANDLER_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn categories_follow_python() {
        use WarningCategory::*;
        assert!(WorkflowEditionWarning.is_subclass_of(UserWarning));
        assert!(UserWarning.is_subclass_of(UserWarning));
        assert!(!UserWarning.is_subclass_of(WorkflowEditionWarning));
        assert!(!RuntimeWarning.is_subclass_of(UserWarning));
        let warning = Warning {
            category: RuntimeWarning,
            message: "short chunk".into(),
        };
        assert_eq!(warning.to_string(), "RuntimeWarning: short chunk");
    }

    #[test]
    fn a_warning_held_back_reaches_its_handler_only_when_it_is_sent() {
        let _guard = HANDLER_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let seen = Arc::new(Mutex::new(0));
        let sink = seen.clone();
        set_warning_handler(Some(Box::new(move |_| {
            *sink.lock().unwrap() += 1;
            Ok(())
        })));
        let ((), held) = held_back(|| warn(WarningCategory::UserWarning, "later").unwrap());
        assert_eq!((held.len(), *seen.lock().unwrap()), (1, 0));
        held.into_iter().try_for_each(send).unwrap();
        warn(WarningCategory::UserWarning, "now").unwrap();
        set_warning_handler(None);
        assert_eq!(*seen.lock().unwrap(), 2);
    }

    #[test]
    fn a_failing_handler_fails_the_warning_call() {
        let _guard = HANDLER_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = seen.clone();
        set_warning_handler(Some(Box::new(move |warning: &Warning| {
            sink.lock().unwrap().push(warning.clone());
            Err(Error::Runtime("warnings are errors".into()))
        })));
        let err = warn(WarningCategory::UserWarning, "careful").unwrap_err();
        set_warning_handler(None);
        assert_eq!(err.to_string(), "warnings are errors");
        assert_eq!(seen.lock().unwrap()[0].message, "careful");
        assert!(warn(WarningCategory::UserWarning, "careful").is_ok());
    }
}
