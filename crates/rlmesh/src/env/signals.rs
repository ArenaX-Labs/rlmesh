//! Signal handling for a foreground `serve()`.
//!
//! A foreground serve saves the SIGINT and SIGTERM dispositions on entry and restores them
//! when it returns, by any path. Concurrent foreground serves share one reference-counted
//! installation per signal: the first to enter installs, the last to return restores.
//!
//! SIGINT stops every foreground server (it drains and closes its env, and `serve()` fails
//! with the cancellation class); SIGTERM stops gracefully, waiting for the env or model call
//! in progress. A second signal of either kind while the stop runs restores that signal's
//! default disposition and re-raises it. On Windows nothing is installed.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::lifecycle::ShutdownTrigger;

/// One foreground serve's registration; dropping it unregisters and, for the
/// last one of a signal, restores that signal's saved disposition.
pub struct SignalScope {
    #[cfg_attr(not(unix), allow(dead_code))]
    id: u64,
    interrupted: Arc<AtomicBool>,
}

impl SignalScope {
    /// Whether SIGINT stopped this serve.
    pub fn interrupted(&self) -> bool {
        self.interrupted.load(Ordering::SeqCst)
    }
}

/// What a signal stops.
enum Stop {
    Serve(ShutdownTrigger),
    Run(crate::ext::CancelToken),
}

impl Stop {
    fn fire(&self, signal: &str) {
        match self {
            Stop::Serve(trigger) => {
                trigger.trigger(signal);
            }
            Stop::Run(token) => token.cancel(),
        }
    }
}

pub(crate) fn enter(trigger: ShutdownTrigger) -> SignalScope {
    enter_with(trigger, true)
}

/// SIGINT cancels `token` while the scope lives. `None` when the program has its own handler.
pub(crate) fn enter_run(token: crate::ext::CancelToken) -> Option<SignalScope> {
    #[cfg(unix)]
    {
        let interrupted = Arc::new(AtomicBool::new(false));
        unix::register(Stop::Run(token), Arc::clone(&interrupted), true, false)
            .map(|id| SignalScope { id, interrupted })
    }
    #[cfg(not(unix))]
    {
        let _ = token;
        None
    }
}

pub(crate) fn enter_with(trigger: ShutdownTrigger, sigint: bool) -> SignalScope {
    let interrupted = Arc::new(AtomicBool::new(false));
    #[cfg(unix)]
    {
        let id = unix::register(Stop::Serve(trigger), Arc::clone(&interrupted), sigint, true)
            .expect("a serve takes the signals from any handler");
        SignalScope { id, interrupted }
    }
    #[cfg(not(unix))]
    {
        let _ = (trigger, sigint);
        SignalScope { id: 0, interrupted }
    }
}

pub(crate) fn end_by_interrupt() -> ! {
    #[cfg(unix)]
    unix::raise_default(libc::SIGINT);
    std::process::exit(130)
}

impl Drop for SignalScope {
    fn drop(&mut self) {
        #[cfg(unix)]
        unix::unregister(self.id);
    }
}

#[cfg(unix)]
#[allow(unsafe_code)]
mod unix {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use super::Stop;

    static SIGINTS: AtomicUsize = AtomicUsize::new(0);
    static SIGTERMS: AtomicUsize = AtomicUsize::new(0);
    static INTERRUPTS: AtomicUsize = AtomicUsize::new(0);
    static TERMINATIONS: AtomicUsize = AtomicUsize::new(0);

    struct Server {
        stop: Stop,
        interrupted: Arc<AtomicBool>,
        sigint: bool,
        sigterm: bool,
    }

    #[derive(Default)]
    struct Registry {
        next_id: u64,
        servers: HashMap<u64, Server>,
        saved_int: Option<libc::sigaction>,
        saved_term: Option<libc::sigaction>,
        stop_watcher: Option<Arc<AtomicBool>>,
    }

    // SAFETY: `libc::sigaction` holds a handler address and a signal mask:
    // plain data, moved between threads only under the mutex.
    unsafe impl Send for Registry {}

    static STATE: Mutex<Option<Registry>> = Mutex::new(None);

    extern "C" fn on_signal(signal: libc::c_int) {
        if signal == libc::SIGINT {
            SIGINTS.fetch_add(1, Ordering::SeqCst);
            if INTERRUPTS.fetch_add(1, Ordering::SeqCst) >= 1 {
                // SAFETY: async-signal-safe calls only (`signal`, `raise`).
                unsafe {
                    libc::signal(libc::SIGINT, libc::SIG_DFL);
                    libc::raise(libc::SIGINT);
                }
            }
        } else {
            SIGTERMS.fetch_add(1, Ordering::SeqCst);
            if TERMINATIONS.fetch_add(1, Ordering::SeqCst) >= 1 {
                // SAFETY: async-signal-safe calls only (`signal`, `raise`).
                unsafe {
                    libc::signal(libc::SIGTERM, libc::SIG_DFL);
                    libc::raise(libc::SIGTERM);
                }
            }
        }
    }

    fn install(signal: libc::c_int) -> libc::sigaction {
        // SAFETY: a zeroed sigaction is a valid value to fill; `sigaction`
        // reads `action` and writes the previous disposition into `saved`.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_signal as extern "C" fn(libc::c_int) as usize;
            libc::sigemptyset(&mut action.sa_mask);
            action.sa_flags = libc::SA_RESTART;
            let mut saved: libc::sigaction = std::mem::zeroed();
            libc::sigaction(signal, &action, &mut saved);
            saved
        }
    }

    pub(super) fn raise_default(signal: libc::c_int) {
        // SAFETY: plain libc calls with a valid signal number.
        unsafe {
            libc::signal(signal, libc::SIG_DFL);
            libc::raise(signal);
        }
    }

    fn restore(signal: libc::c_int, saved: &libc::sigaction) {
        // SAFETY: `saved` came from a successful `sigaction` call.
        unsafe {
            libc::sigaction(signal, saved, std::ptr::null_mut());
        }
    }

    fn is_default(signal: libc::c_int) -> bool {
        // SAFETY: a null action only reads the disposition into `current`.
        unsafe {
            let mut current: libc::sigaction = std::mem::zeroed();
            libc::sigaction(signal, std::ptr::null(), &mut current);
            current.sa_sigaction == libc::SIG_DFL
        }
    }

    pub(super) fn register(
        stop: Stop,
        interrupted: Arc<AtomicBool>,
        sigint: bool,
        sigterm: bool,
    ) -> Option<u64> {
        let mut state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        let registry = state.get_or_insert_with(Registry::default);
        if matches!(stop, Stop::Run(_)) && registry.saved_int.is_none() && !is_default(libc::SIGINT)
        {
            return None;
        }
        if registry.stop_watcher.is_none() {
            let stop = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&stop);
            // Snapshot before installing either handler, not on the new thread.
            let ints = SIGINTS.load(Ordering::SeqCst);
            let terms = SIGTERMS.load(Ordering::SeqCst);
            let _ = std::thread::Builder::new()
                .name("rlmesh-signals".to_string())
                .spawn(move || watch(&flag, ints, terms));
            registry.stop_watcher = Some(stop);
        }
        if sigterm && registry.saved_term.is_none() {
            TERMINATIONS.store(0, Ordering::SeqCst);
            registry.saved_term = Some(install(libc::SIGTERM));
        }
        if sigint && registry.saved_int.is_none() {
            INTERRUPTS.store(0, Ordering::SeqCst);
            registry.saved_int = Some(install(libc::SIGINT));
        }
        registry.next_id += 1;
        let id = registry.next_id;
        registry.servers.insert(
            id,
            Server {
                stop,
                interrupted,
                sigint,
                sigterm,
            },
        );
        Some(id)
    }

    pub(super) fn unregister(id: u64) {
        let mut state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        let Some(registry) = state.as_mut() else {
            return;
        };
        registry.servers.remove(&id);
        if !registry.servers.values().any(|server| server.sigint)
            && let Some(saved) = registry.saved_int.take()
        {
            restore(libc::SIGINT, &saved);
        }
        if !registry.servers.values().any(|server| server.sigterm)
            && let Some(saved) = registry.saved_term.take()
        {
            restore(libc::SIGTERM, &saved);
        }
        if registry.servers.is_empty()
            && let Some(stop) = registry.stop_watcher.take()
        {
            stop.store(true, Ordering::SeqCst);
        }
    }

    #[cfg(test)]
    pub(super) fn signal_before_watch_regression() {
        let trigger = crate::lifecycle::ShutdownTrigger::new();
        let mut registry = Registry::default();
        registry.servers.insert(
            1,
            Server {
                stop: Stop::Serve(trigger.clone()),
                interrupted: Arc::new(AtomicBool::new(false)),
                sigint: false,
                sigterm: true,
            },
        );
        *STATE.lock().unwrap() = Some(registry);
        SIGTERMS.store(1, Ordering::SeqCst);
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let watcher = std::thread::spawn(move || watch(&flag, 0, 0));
        for _ in 0..100 {
            if trigger.reason().is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        stop.store(true, Ordering::SeqCst);
        watcher.join().unwrap();
        assert_eq!(trigger.reason().as_deref(), Some("sigterm"));
        *STATE.lock().unwrap() = None;
    }

    fn watch(stop: &AtomicBool, mut ints: usize, mut terms: usize) {
        while !stop.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(20));
            let now_ints = SIGINTS.load(Ordering::SeqCst);
            let now_terms = SIGTERMS.load(Ordering::SeqCst);
            let sigint = now_ints != ints;
            let sigterm = now_terms != terms;
            (ints, terms) = (now_ints, now_terms);
            if !sigint && !sigterm {
                continue;
            }
            let state = STATE.lock().unwrap_or_else(|err| err.into_inner());
            for server in state.iter().flat_map(|state| state.servers.values()) {
                if sigint && server.sigint {
                    server.interrupted.store(true, Ordering::SeqCst);
                    server.stop.fire("sigint");
                } else if sigterm && server.sigterm {
                    server.stop.fire("sigterm");
                }
            }
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn a_signal_received_before_the_watcher_starts_is_delivered() {
        unix::signal_before_watch_regression();
    }
}
