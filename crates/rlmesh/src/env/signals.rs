//! Signal handling for a foreground `serve()` and for a run.
//!
//! A serve takes SIGINT and SIGTERM from any handler while it runs. A run takes SIGINT only
//! where the program has no handler of its own, and a handler that a serve took goes back when
//! the last serve ends, also while a run goes on. Concurrent serves and runs share one
//! reference-counted installation per signal: the first to enter installs, and the last to
//! return restores what was there, unless the program has installed a handler since.
//!
//! SIGINT stops every foreground server (it drains and closes its env, and `serve()` fails
//! with the cancellation class) and cancels every run; SIGTERM stops a server gracefully,
//! waiting for the env or model call in progress. One that comes too late to stop anything goes to
//! what was there before. A second signal of either kind while the
//! stop runs restores that signal's default disposition and re-raises it. While a program's
//! robot loop holds the signals ([`hold`]), a serve leaves them to it, and SIGTERM and SIGHUP
//! end nothing by default: the loop asks for them ([`taken`]) and ends the program itself. On
//! Windows nothing is installed.
//!
//! A run on a robot takes both signals from any handler too while it drives, and SIGHUP unless it
//! is ignored, so that the first one gives the robot's parts back from a thread of the library's,
//! whatever the model's `predict` is doing, and the second ends the process. It then sends the
//! signal on ([`pass_on`]), unless a robot loop had it first and sees to that.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::lifecycle::ShutdownTrigger;

/// One foreground serve's or run's registration; dropping it unregisters and, for the last one
/// of a signal, gives that signal back.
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
#[cfg_attr(not(unix), allow(dead_code))]
enum Stop {
    Serve(ShutdownTrigger),
    /// A run on a robot.
    Robot(ShutdownTrigger),
    Run(crate::ext::CancelToken),
}

#[cfg_attr(not(unix), allow(dead_code))]
impl Stop {
    /// Whether it takes the signals from any handler, and leaves them to a robot loop.
    fn takes_any(&self) -> bool {
        !matches!(self, Stop::Run(_))
    }

    fn fire(&self, signal: &str) {
        match self {
            Stop::Serve(trigger) | Stop::Robot(trigger) => {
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
    enter_any(Stop::Serve(trigger), sigint)
}

/// SIGINT, SIGTERM and SIGHUP trigger `trigger`, for a run on a robot, while the scope lives.
pub(crate) fn enter_robot(trigger: ShutdownTrigger) -> SignalScope {
    enter_any(Stop::Robot(trigger), true)
}

fn enter_any(stop: Stop, sigint: bool) -> SignalScope {
    let interrupted = Arc::new(AtomicBool::new(false));
    #[cfg(unix)]
    {
        let id = unix::register(stop, Arc::clone(&interrupted), sigint, true)
            .expect("it takes the signals from any handler");
        SignalScope { id, interrupted }
    }
    #[cfg(not(unix))]
    {
        let _ = (stop, sigint);
        SignalScope { id: 0, interrupted }
    }
}

/// While `held`, the signals are the program's own, whose robot loop must stop its motors before
/// anything else: a serve gives them up, and takes them when the loop is over. The loop passes
/// one on with [`stop_serves`].
pub(crate) fn hold(held: bool) {
    #[cfg(unix)]
    unix::hold(held);
    #[cfg(not(unix))]
    let _ = held;
}

/// Stops every foreground server as `signal` (`sigint`, `sigterm`) would have.
pub(crate) fn stop_serves(signal: &str) {
    #[cfg(unix)]
    unix::stop_serves(signal);
    #[cfg(not(unix))]
    let _ = signal;
}

/// Sends the signal a [`ShutdownTrigger`] was triggered by on to whoever handled it before, once
/// the scope that took it is dropped. A SIGINT nobody handled is not sent on: the caller hears of
/// it by its call's outcome.
pub(crate) fn pass_on(reason: &str) {
    #[cfg(unix)]
    match reason {
        "sigint" => unix::send_handled(libc::SIGINT),
        "sigterm" => unix::send(libc::SIGTERM),
        "sighup" => unix::send(libc::SIGHUP),
        _ => {}
    }
    #[cfg(not(unix))]
    let _ = reason;
}

/// The signal that came while a robot loop holds them and the program handles it not, once.
pub(crate) fn taken() -> Option<std::ffi::c_int> {
    #[cfg(unix)]
    return unix::taken();
    #[cfg(not(unix))]
    None
}

/// Takes SIGINT, SIGTERM or SIGHUP for the robot loops, while they hold the signals, from any
/// handler: for a program whose main thread is over, or long in one native call.
pub(crate) fn take_for_loops(signal: std::ffi::c_int) {
    #[cfg(unix)]
    unix::take_for_loops(signal);
    #[cfg(not(unix))]
    let _ = signal;
}

/// Has the next signal that the loops hold end the process by its default action: their parts are
/// safe, and neither they nor the main thread may ever come back.
pub(crate) fn end_at_next() {
    #[cfg(unix)]
    unix::end_at_next();
}

/// Ends the process by `signal`'s default action.
pub(crate) fn end_by(signal: std::ffi::c_int) {
    #[cfg(unix)]
    unix::raise_default(signal);
    #[cfg(not(unix))]
    std::process::exit(128 + signal);
}

/// Interrupts the system call the thread `ident` (a `pthread_t`) waits in.
pub(crate) fn wake(ident: u64) {
    #[cfg(unix)]
    unix::wake(ident);
    #[cfg(not(unix))]
    let _ = ident;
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
    static SIGHUPS: AtomicUsize = AtomicUsize::new(0);
    static HANGUPS: AtomicUsize = AtomicUsize::new(0);
    static UNDER_INT: AtomicUsize = AtomicUsize::new(libc::SIG_DFL);
    static UNDER_TERM: AtomicUsize = AtomicUsize::new(libc::SIG_DFL);
    static UNDER_HUP: AtomicUsize = AtomicUsize::new(libc::SIG_DFL);
    /// [`Registry::held`], for the handler.
    static HELD: AtomicBool = AtomicBool::new(false);
    /// Whether a held signal ends the process by its default action: see [`end_at_next`].
    static ENDS: AtomicBool = AtomicBool::new(false);

    struct Server {
        stop: Stop,
        interrupted: Arc<AtomicBool>,
        sigint: bool,
        sigterm: bool,
        sighup: bool,
    }

    const AT_REST: usize = usize::MAX / 2;

    /// One signal's handler while a registration needs it.
    struct Taken {
        signal: libc::c_int,
        count: &'static AtomicUsize,
        /// The count when the watcher last looked, or when it was taken.
        acted: usize,
        /// The signals since it was taken; from the second on, the handler gives up to the
        /// default. [`AT_REST`] and more while nothing takes it.
        seen: &'static AtomicUsize,
        /// The program's handler, once another was put over ours, which then calls ours.
        under: &'static AtomicUsize,
        saved: Option<libc::sigaction>,
    }

    impl Taken {
        /// Whether it goes back to a handler of the program's.
        fn is_programs(&self) -> bool {
            self.saved.is_some_and(|s| s.sa_sigaction != libc::SIG_DFL)
        }

        /// Takes it from any handler, but not from a program that ignores it (`nohup`).
        fn take_unless_ignored(&mut self) {
            let handler = sigaction(self.signal, std::ptr::null()).sa_sigaction;
            self.take(handler != libc::SIG_IGN);
        }

        fn take(&mut self, from_any: bool) -> bool {
            if !from_any && self.is_programs() {
                return false;
            }
            if self.saved.is_none() {
                self.seen.store(0, Ordering::SeqCst);
                self.arrived();
            }
            let previous = replace(self.signal, &action(ours()), |current| {
                from_any || [libc::SIG_DFL, ours()].contains(&current)
            });
            match previous {
                Some(previous) if previous.sa_sigaction != ours() => {
                    if let Some(under) = self.saved.replace(previous) {
                        self.covered(&under);
                    }
                }
                Some(_) => {
                    self.saved.get_or_insert_with(|| action(libc::SIG_DFL));
                }
                None if self.saved.is_none() => self.seen.store(AT_REST, Ordering::SeqCst),
                None => {}
            }
            previous.is_some()
        }

        /// Whether the signal came since the last look.
        fn arrived(&mut self) -> bool {
            let now = self.count.load(Ordering::SeqCst);
            std::mem::replace(&mut self.acted, now) != now
        }

        fn covered(&self, handler: &libc::sigaction) {
            if handler.sa_flags & libc::SA_SIGINFO == 0 {
                self.under.store(handler.sa_sigaction, Ordering::SeqCst);
            }
        }

        /// The signal, when one came that nothing acted on: it is for the handler that is back.
        fn give_back(&mut self) -> Option<libc::c_int> {
            let saved = self.saved.take()?;
            let back = replace(self.signal, &saved, |current| current == ours());
            if back.is_none() {
                self.covered(&saved);
            }
            self.seen.store(AT_REST, Ordering::SeqCst);
            self.arrived().then_some(self.signal)
        }
    }

    struct Registry {
        next_id: u64,
        servers: HashMap<u64, Server>,
        int: Taken,
        term: Taken,
        hup: Taken,
        held: bool,
        /// Whether SIGINT is the loops' too: see [`take_for_loops`].
        held_int: bool,
        stop_watcher: Option<Arc<AtomicBool>>,
    }

    impl Default for Registry {
        fn default() -> Self {
            let taken = |signal, count, seen, under| Taken {
                signal,
                count,
                acted: 0,
                seen,
                under,
                saved: None,
            };
            Self {
                next_id: 0,
                servers: HashMap::new(),
                int: taken(libc::SIGINT, &SIGINTS, &INTERRUPTS, &UNDER_INT),
                term: taken(libc::SIGTERM, &SIGTERMS, &TERMINATIONS, &UNDER_TERM),
                hup: taken(libc::SIGHUP, &SIGHUPS, &HANGUPS, &UNDER_HUP),
                held: false,
                held_int: false,
                stop_watcher: None,
            }
        }
    }

    impl Registry {
        /// Stops what the signals since the last look are for.
        fn act(&mut self) {
            if self.held {
                return;
            }
            let (sigint, sigterm) = (self.int.arrived(), self.term.arrived());
            let sighup = self.hup.arrived();
            for server in self.servers.values() {
                if sigint && server.sigint {
                    server.interrupted.store(true, Ordering::SeqCst);
                    server.stop.fire("sigint");
                } else if sigterm && server.sigterm {
                    server.stop.fire("sigterm");
                } else if sighup && server.sighup {
                    server.stop.fire("sighup");
                }
            }
        }
    }

    // SAFETY: `libc::sigaction` holds a handler address and a signal mask:
    // plain data, moved between threads only under the mutex.
    unsafe impl Send for Registry {}

    static STATE: Mutex<Option<Registry>> = Mutex::new(None);

    extern "C" fn on_signal(signal: libc::c_int) {
        let (count, seen, under) = match signal {
            libc::SIGINT => (&SIGINTS, &INTERRUPTS, &UNDER_INT),
            libc::SIGTERM => (&SIGTERMS, &TERMINATIONS, &UNDER_TERM),
            _ => (&SIGHUPS, &HANGUPS, &UNDER_HUP),
        };
        count.fetch_add(1, Ordering::SeqCst);
        let before = seen.fetch_add(1, Ordering::SeqCst);
        if before >= AT_REST && sigaction(signal, std::ptr::null()).sa_sigaction != ours() {
            // Taken out while it runs, for it may call this one.
            let handler = under.swap(libc::SIG_DFL, Ordering::SeqCst);
            if ![libc::SIG_DFL, libc::SIG_IGN].contains(&handler) {
                // SAFETY: the address of a handler that takes the signal alone, as it was installed.
                let call: extern "C" fn(libc::c_int) = unsafe { std::mem::transmute(handler) };
                call(signal);
                under.store(handler, Ordering::SeqCst);
            }
            return;
        }
        if before >= 1 && (!HELD.load(Ordering::SeqCst) || ENDS.load(Ordering::SeqCst)) {
            // SAFETY: async-signal-safe calls only (`signal`, `raise`).
            unsafe {
                libc::signal(signal, libc::SIG_DFL);
                libc::raise(signal);
            }
        }
    }

    fn ours() -> libc::sighandler_t {
        on_signal as extern "C" fn(libc::c_int) as usize
    }

    fn action(handler: libc::sighandler_t) -> libc::sigaction {
        // SAFETY: a zeroed sigaction is a valid value to fill.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = handler;
            libc::sigemptyset(&mut action.sa_mask);
            action.sa_flags = libc::SA_RESTART;
            action
        }
    }

    /// Reads `signal`'s disposition, and sets it to `new` unless that is null.
    fn sigaction(signal: libc::c_int, new: *const libc::sigaction) -> libc::sigaction {
        // SAFETY: `new` is null or a valid action, and `previous` is writable.
        unsafe {
            let mut previous: libc::sigaction = std::mem::zeroed();
            libc::sigaction(signal, new, &mut previous);
            previous
        }
    }

    /// Puts `new` in place of a handler that `may_replace` accepts and returns the one it
    /// replaced. The exchange itself says what was there, so a handler the program installs
    /// meanwhile goes back.
    fn replace(
        signal: libc::c_int,
        new: &libc::sigaction,
        mut may_replace: impl FnMut(libc::sighandler_t) -> bool,
    ) -> Option<libc::sigaction> {
        if !may_replace(sigaction(signal, std::ptr::null()).sa_sigaction) {
            return None;
        }
        let previous = sigaction(signal, new);
        if !may_replace(previous.sa_sigaction) {
            sigaction(signal, &previous);
            return None;
        }
        Some(previous)
    }

    pub(super) fn raise_default(signal: libc::c_int) {
        // SAFETY: plain libc calls with a valid signal number.
        unsafe {
            libc::signal(signal, libc::SIG_DFL);
            libc::raise(signal);
        }
    }

    /// Sends `signal` to the process when something handles it.
    pub(super) fn send_handled(signal: libc::c_int) {
        let handler = sigaction(signal, std::ptr::null()).sa_sigaction;
        if ![libc::SIG_DFL, libc::SIG_IGN].contains(&handler) {
            send(signal);
        }
    }

    /// To the process: this thread may block the signal, and `raise` reaches no other.
    pub(super) fn send(signal: libc::c_int) {
        // SAFETY: plain libc calls with a valid signal number.
        unsafe { libc::kill(libc::getpid(), signal) };
    }

    pub(super) fn register(
        stop: Stop,
        interrupted: Arc<AtomicBool>,
        sigint: bool,
        sigterm: bool,
    ) -> Option<u64> {
        let mut state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        let registry = state.get_or_insert_with(Registry::default);
        let serve = stop.takes_any();
        let sighup = matches!(stop, Stop::Robot(_));
        if !(registry.held && serve) {
            if sigint && !registry.int.take(serve) {
                return None;
            }
            if sigterm {
                registry.term.take(true);
            }
            if sighup {
                registry.hup.take_unless_ignored();
            }
        }
        if registry.stop_watcher.is_none() {
            let stop = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&stop);
            let _ = std::thread::Builder::new()
                .name("rlmesh-signals".to_string())
                .spawn(move || watch(&flag));
            registry.stop_watcher = Some(stop);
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
                sighup,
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
        let mut left = registry.servers.values().filter(|server| server.sigint);
        let needed = if registry.int.is_programs() {
            left.any(|server| server.stop.takes_any())
        } else {
            left.next().is_some()
        };
        let mut late = [None; 3];
        if !needed && !registry.held_int {
            late[0] = registry.int.give_back();
        }
        if !registry.held && !registry.servers.values().any(|server| server.sigterm) {
            late[1] = registry.term.give_back();
        }
        if !registry.held && !registry.servers.values().any(|server| server.sighup) {
            late[2] = registry.hup.give_back();
        }
        if registry.servers.is_empty()
            && let Some(stop) = registry.stop_watcher.take()
        {
            stop.store(true, Ordering::SeqCst);
        }
        drop(state);
        pass_on(late);
    }

    pub(super) fn hold(held: bool) {
        let mut state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        let registry = state.get_or_insert_with(Registry::default);
        // One that came just before is still the serves'.
        registry.act();
        let late = [
            registry.int.give_back(),
            registry.term.give_back(),
            registry.hup.give_back(),
        ];
        registry.held = held;
        registry.held_int = false;
        HELD.store(held, Ordering::SeqCst);
        ENDS.store(false, Ordering::SeqCst);
        if held {
            registry.term.take(false);
            registry.hup.take(false);
        } else {
            let serves = |needs: fn(&Server) -> bool| {
                let mut servers = registry.servers.values();
                servers.any(|s| s.stop.takes_any() && needs(s))
            };
            let (int, term) = (serves(|s| s.sigint), serves(|s| s.sigterm));
            if int {
                registry.int.take(true);
            }
            if term {
                registry.term.take(true);
            }
            if serves(|s| s.sighup) {
                registry.hup.take_unless_ignored();
            }
        }
        drop(state);
        pass_on(late);
    }

    pub(super) fn taken() -> Option<libc::c_int> {
        let mut state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        let registry = state.as_mut().filter(|registry| registry.held)?;
        [&mut registry.term, &mut registry.hup, &mut registry.int]
            .into_iter()
            .find_map(|taken| (taken.saved.is_some() && taken.arrived()).then_some(taken.signal))
    }

    pub(super) fn take_for_loops(signal: libc::c_int) {
        let mut state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        let Some(registry) = state.as_mut().filter(|registry| registry.held) else {
            return;
        };
        match signal {
            libc::SIGINT => registry.held_int = registry.int.take(true),
            libc::SIGTERM => _ = registry.term.take(true),
            libc::SIGHUP => _ = registry.hup.take(true),
            _ => {}
        }
    }

    pub(super) fn end_at_next() {
        let state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        let Some(registry) = state.as_ref().filter(|registry| registry.held) else {
            return;
        };
        for taken in [&registry.int, &registry.term, &registry.hup] {
            if taken.saved.is_some() {
                taken.seen.fetch_max(1, Ordering::SeqCst);
            }
        }
        ENDS.store(true, Ordering::SeqCst);
    }

    pub(super) fn wake(ident: u64) {
        extern "C" fn nothing(_: libc::c_int) {}
        let mut interrupts = action(nothing as extern "C" fn(libc::c_int) as usize);
        interrupts.sa_flags = 0;
        replace(libc::SIGURG, &interrupts, |current| {
            current == libc::SIG_DFL
        });
        // SAFETY: the caller names a thread that is alive.
        unsafe { libc::pthread_kill(ident as libc::pthread_t, libc::SIGURG) };
    }

    pub(super) fn stop_serves(signal: &str) {
        let state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        for server in state.iter().flat_map(|registry| registry.servers.values()) {
            if server.stop.takes_any() {
                server
                    .interrupted
                    .fetch_or(signal == "sigint", Ordering::SeqCst);
                server.stop.fire(match server.stop {
                    // The loop sends the signal on itself.
                    Stop::Robot(_) => "robot loop",
                    _ => signal,
                });
            }
        }
    }

    /// Raises again what came too late for whoever had the signals.
    fn pass_on(late: [Option<libc::c_int>; 3]) {
        late.into_iter().flatten().for_each(send);
    }

    fn watch(stop: &AtomicBool) {
        while !stop.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(20));
            act();
        }
    }

    fn act() {
        let mut state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(registry) = state.as_mut() {
            registry.act();
        }
    }

    #[cfg(test)]
    mod tests;
}
