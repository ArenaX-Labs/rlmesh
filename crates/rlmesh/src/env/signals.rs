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
//! signals on when its scope ends, unless a robot loop had it first and sees to that.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio_util::sync::CancellationToken;

use crate::lifecycle::ShutdownTrigger;

/// One foreground serve's or run's registration; dropping it unregisters and, for the last one
/// of a signal, gives that signal back. Each signal that its call did not deal with then goes to
/// whoever handled it before.
pub struct SignalScope {
    #[cfg_attr(not(unix), allow(dead_code))]
    id: u64,
    interrupted: Arc<AtomicBool>,
    #[cfg_attr(not(unix), allow(dead_code))]
    told: bool,
}

impl SignalScope {
    /// Whether SIGINT stopped this serve or run.
    pub fn interrupted(&self) -> bool {
        self.interrupted.load(Ordering::SeqCst)
    }

    /// Drops it, and says whether SIGINT stopped it: only now can none come any more that it takes.
    /// The caller is `told` of a SIGINT when its call's outcome says so: then a serve's is not sent
    /// on, and a run's only if the program handles it.
    pub(crate) fn end(mut self, told: bool) -> bool {
        self.told = told;
        let interrupted = Arc::clone(&self.interrupted);
        drop(self);
        interrupted.load(Ordering::SeqCst)
    }
}

/// What a signal stops.
#[cfg_attr(not(unix), allow(dead_code))]
enum Stop {
    Serve(ShutdownTrigger),
    /// A run on a robot, and whether it has given the robot back.
    Robot(ShutdownTrigger, CancellationToken),
    Run(crate::ext::CancelToken),
}

#[cfg_attr(not(unix), allow(dead_code))]
impl Stop {
    /// Whether it takes the signals from any handler, and leaves them to a robot loop.
    fn takes_any(&self) -> bool {
        !matches!(self, Stop::Run(_))
    }

    /// Whether `signal` is what stops it: something else may have come first.
    fn fire(&self, signal: &str) -> bool {
        match self {
            Stop::Serve(trigger) | Stop::Robot(trigger, _) => {
                trigger.trigger(signal) || trigger.reason().as_deref() == Some(signal)
            }
            Stop::Run(token) => {
                token.cancel();
                true
            }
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
        let id = unix::register(Stop::Run(token), Arc::clone(&interrupted), true, false)?;
        Some(SignalScope {
            id,
            interrupted,
            told: false,
        })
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
/// `given_back` fires once it has then given the robot back.
pub(crate) fn enter_robot(trigger: ShutdownTrigger, given_back: CancellationToken) -> SignalScope {
    enter_any(Stop::Robot(trigger, given_back), true)
}

/// Waits until no run on a robot that something stopped is still giving it back, for `limit` at
/// most: the end of the process would cut that short. It stops first those that began before a
/// time as long ago as `stops`.
pub(crate) fn wait_for_the_robots(limit: std::time::Duration, stops: Option<std::time::Duration>) {
    #[cfg(unix)]
    {
        if let Some(ago) = stops {
            unix::stop_robots(ago);
        }
        let ends = std::time::Instant::now() + limit;
        while unix::gives_back() && std::time::Instant::now() < ends {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    #[cfg(not(unix))]
    let _ = (limit, stops);
}

fn enter_any(stop: Stop, sigint: bool) -> SignalScope {
    let interrupted = Arc::new(AtomicBool::new(false));
    #[cfg(unix)]
    let id = unix::register(stop, Arc::clone(&interrupted), sigint, true)
        .expect("it takes the signals from any handler");
    #[cfg(not(unix))]
    let id = {
        let _ = (stop, sigint);
        0
    };
    SignalScope {
        id,
        interrupted,
        told: false,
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

/// Notes every SIGINT from now on that a handler of the program's language gets, and leaves it to
/// that handler. Says how long ago the last one came since this was asked before. For the loops of
/// other threads: that handler may run late, or tell nobody.
pub(crate) fn note_interrupts() -> Option<std::time::Duration> {
    #[cfg(unix)]
    return unix::note_interrupts();
    #[cfg(not(unix))]
    None
}

/// While one lives, SIGINT is noted without a loop too: for a run on a robot in another thread.
pub struct Noted(());

pub(crate) fn note_for_a_run() -> Noted {
    #[cfg(unix)]
    unix::note_for_a_run(true);
    Noted(())
}

impl Drop for Noted {
    fn drop(&mut self) {
        #[cfg(unix)]
        unix::note_for_a_run(false);
    }
}

/// Runs `set`, by which the program's language sets another handler of its own for SIGINT. Its native
/// one takes the place of whatever is there each time, and calls none of them: that goes back, for
/// it calls the language's in its turn.
pub(crate) fn keep_the_native<R>(set: impl FnOnce() -> R) -> R {
    #[cfg(unix)]
    return unix::keep_the_native(set);
    #[cfg(not(unix))]
    set()
}

/// The result is ready once a SIGINT came after this call, whoever handles it. An ignored one never
/// comes, and one with the default action ends the process.
#[cfg(unix)]
pub(crate) fn interrupted() -> impl Future<Output = ()> + Send + 'static {
    let noted = note_for_a_run();
    let began = unix::now_ns();
    unix::last_noted();
    async move {
        let _noted = noted;
        while unix::last_noted() < began {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    }
}

/// Whether a SIGINT would end the process.
pub(crate) fn interrupts_by_default() -> bool {
    #[cfg(unix)]
    return unix::interrupts_by_default();
    #[cfg(not(unix))]
    false
}

/// Has the next signal that the loops hold end the process by its default action: their parts are
/// safe, and neither they nor the main thread may ever come back.
pub(crate) fn end_at_next() {
    #[cfg(unix)]
    unix::end_at_next();
}

/// Gives `signal` its default action, whatever handles it.
pub(crate) fn to_default(signal: std::ffi::c_int) {
    #[cfg(unix)]
    unix::to_default(signal);
    #[cfg(not(unix))]
    let _ = signal;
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
        unix::unregister(self.id, self.told);
    }
}

#[cfg(unix)]
#[allow(unsafe_code)]
mod unix {
    use std::cell::UnsafeCell;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, MutexGuard, Once};
    use std::time::Duration;

    use super::Stop;

    static INTERRUPTS: AtomicUsize = AtomicUsize::new(0);
    static TERMINATIONS: AtomicUsize = AtomicUsize::new(0);
    static HANGUPS: AtomicUsize = AtomicUsize::new(0);
    static UNDER_INT: AtomicUsize = AtomicUsize::new(libc::SIG_DFL);
    static UNDER_TERM: AtomicUsize = AtomicUsize::new(libc::SIG_DFL);
    static UNDER_HUP: AtomicUsize = AtomicUsize::new(libc::SIG_DFL);
    /// When the last SIGINT came that ours took.
    static HEARD_AT: AtomicI64 = AtomicI64::new(0);
    static LEFT_INT: AtomicI64 = AtomicI64::new(0);
    static LEFT_TERM: AtomicI64 = AtomicI64::new(0);
    static LEFT_HUP: AtomicI64 = AtomicI64::new(0);
    /// [`Registry::held`], for the handler.
    static HELD: AtomicBool = AtomicBool::new(false);
    /// Whether a held signal ends the process by its default action: see [`end_at_next`].
    static ENDS: AtomicBool = AtomicBool::new(false);

    /// The order in which [`Registry::each`] and everything told by signal has them.
    const NAMES: [&str; 3] = ["sigint", "sigterm", "sighup"];
    const INT: usize = 0;

    struct Server {
        stop: Stop,
        interrupted: Arc<AtomicBool>,
        began: std::time::Instant,
        takes: [bool; 3],
        /// Those it heard of and did not deal with, for when it ends.
        owes: [bool; 3],
    }

    impl Server {
        /// Whether that dealt with it: a serve that a signal stops has done what it asks for.
        fn hear(&mut self, n: usize) -> bool {
            if n == INT {
                self.interrupted.store(true, Ordering::SeqCst);
            }
            let dealt = self.stop.fire(NAMES[n]) && self.is_serve();
            self.owes[n] |= !dealt;
            dealt
        }

        fn is_serve(&self) -> bool {
            matches!(self.stop, Stop::Serve(_))
        }
    }

    const AT_REST: usize = usize::MAX / 2;

    /// One signal's handler while a registration needs it.
    struct Taken {
        signal: libc::c_int,
        /// The signals since it was taken; from the second on, the handler gives up to the
        /// default. [`AT_REST`] and more while nothing takes it.
        seen: &'static AtomicUsize,
        /// How many of them something acted on.
        acted: usize,
        /// Until when our handler, given back, may still have begun before that: one such call
        /// sends its signal again, to the handler that is there now.
        left: &'static AtomicI64,
        /// The program's handler, once another was put over ours, which then calls ours.
        under: &'static AtomicUsize,
        saved: Option<libc::sigaction>,
        /// Whether one is for the handler that comes back, though something acted on it.
        owed: bool,
        /// [`Self::seen`] as the process last forked.
        at_fork: usize,
        /// Whether a handler was ever put over ours, which may call ours from anywhere now.
        called: bool,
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
            let there = sigaction(self.signal, std::ptr::null()).sa_sigaction;
            let is_free = [libc::SIG_DFL, ours()].contains(&there);
            if !from_any && (self.is_programs() || (self.saved.is_none() && !is_free)) {
                return false;
            }
            if self.saved.is_none() {
                self.acted = 0;
                self.seen.store(0, Ordering::SeqCst);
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
                // Ours may have been there for a moment.
                None if self.saved.is_none() && self.rests(true) => send(self.signal),
                None => {}
            }
            previous.is_some()
        }

        /// Whether the signal came, and nothing has looked yet.
        fn waits(&self) -> bool {
            let now = self.seen.load(Ordering::SeqCst);
            now < AT_REST && now != self.acted
        }

        /// Whether the signal came since the last look.
        fn arrived(&mut self) -> bool {
            let now = self.seen.load(Ordering::SeqCst);
            now < AT_REST && std::mem::replace(&mut self.acted, now) != now
        }

        /// Our handler is out: whether a signal came that nothing acted on. A call of it that
        /// counts only from here on finds `left`. `alone`: no other handler calls ours.
        fn rests(&mut self, alone: bool) -> bool {
            // Shorter where another handler may call ours: each such call would look like one.
            let window = if alone { LEFT_NS } else { LEFT_NS / 5 };
            self.left.store(now_ns() + window, Ordering::SeqCst);
            let seen = self.seen.swap(AT_REST, Ordering::SeqCst);
            seen < AT_REST && seen != self.acted
        }

        fn covered(&mut self, handler: &libc::sigaction) {
            self.called = true;
            if handler.sa_flags & libc::SA_SIGINFO == 0 || is_note(handler.sa_sigaction) {
                self.under.store(handler.sa_sigaction, Ordering::SeqCst);
            }
        }

        /// The signal, when one came that is for the handler that is back.
        fn give_back(&mut self) -> Option<libc::c_int> {
            let saved = self.saved.take()?;
            let back = replace(self.signal, &saved, |current| current == ours());
            if back.is_none() {
                self.covered(&saved);
            }
            let late = self.rests(back.is_some() && !self.called);
            (std::mem::take(&mut self.owed) || late).then_some(self.signal)
        }
    }

    struct Registry {
        next_id: u64,
        servers: HashMap<u64, Server>,
        int: Taken,
        term: Taken,
        hup: Taken,
        held: bool,
        /// How many [`Noted`](super::Noted) live.
        runs: usize,
        /// Whether [`note`] was put over something since it was last needed.
        noted: bool,
        /// Whether SIGINT is the loops' too: see [`take_for_loops`].
        held_int: bool,
        stop_watcher: Option<Arc<AtomicBool>>,
    }

    impl Default for Registry {
        fn default() -> Self {
            let taken = |signal, seen, left, under| Taken {
                signal,
                seen,
                acted: 0,
                left,
                under,
                saved: None,
                owed: false,
                at_fork: 0,
                called: false,
            };
            Self {
                next_id: 0,
                servers: HashMap::new(),
                int: taken(libc::SIGINT, &INTERRUPTS, &LEFT_INT, &UNDER_INT),
                term: taken(libc::SIGTERM, &TERMINATIONS, &LEFT_TERM, &UNDER_TERM),
                hup: taken(libc::SIGHUP, &HANGUPS, &LEFT_HUP, &UNDER_HUP),
                held: false,
                runs: 0,
                noted: false,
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
            let came = self.each().map(Taken::arrived);
            for (n, _) in came.iter().enumerate().filter(|(_, came)| **came) {
                let mut dealt = false;
                for server in self.servers.values_mut().filter(|server| server.takes[n]) {
                    dealt |= server.hear(n);
                }
                // For the others too, which something else had stopped.
                for serve in self.servers.values_mut().filter(|server| server.is_serve()) {
                    serve.owes[n] &= !dealt;
                }
            }
        }

        /// What a server that begins now has to know: a signal that the others are still ending by
        /// ends it too, and one that is done with does not make the next the second.
        fn catch_up(&mut self, server: &mut Server) {
            let takes = server.takes;
            for n in (0..3).filter(|n| takes[*n]) {
                let owed = self.any(|other| other.owes[n]);
                let taken = &mut *self.each()[n];
                if taken.owed || (owed && taken.acted > 0) {
                    server.hear(n);
                    // Not twice.
                    server.owes[n] &= !taken.owed;
                } else if taken.saved.is_some() {
                    let acted = std::mem::take(&mut taken.acted);
                    taken.seen.fetch_sub(acted, Ordering::SeqCst);
                }
            }
        }

        /// In a forked child: what came to it, and not to the parent, since the fork.
        fn leave_to_the_parent(&mut self) -> [Option<libc::c_int>; 3] {
            // Not dropped: a thread that is not here may hold a lock in them.
            std::mem::forget(std::mem::take(&mut self.servers));
            std::mem::forget(self.stop_watcher.take());
            self.note_no_more();
            (self.held, self.held_int, self.runs) = (false, false, 0);
            HELD.store(false, Ordering::SeqCst);
            ENDS.store(false, Ordering::SeqCst);
            self.each().map(|taken| {
                (taken.acted, taken.owed) = (taken.at_fork, false);
                taken.give_back()
            })
        }

        /// Whether [`note`] is needed; then it is put over whatever is there. The program's language
        /// and libraries put theirs over it at any time.
        fn note_on_top(&mut self) -> bool {
            if !self.held && self.runs == 0 {
                return false;
            }
            let there = sigaction(libc::SIGINT, std::ptr::null());
            let handler = there.sa_sigaction;
            // Without a handler the system ends the program, or ignores the signal, as before.
            let none = [libc::SIG_DFL, libc::SIG_IGN, ours()].contains(&handler);
            let informed = there.sa_flags & libc::SA_SIGINFO != 0;
            // First, for the signal may come at once.
            if !none
                && !is_note(handler)
                && let Some(note) = note_over(handler, informed)
            {
                let mut over = there;
                over.sa_sigaction = note;
                if !std::mem::replace(&mut self.noted, true) {
                    // What was sent on before went to somebody else.
                    SENT_ON.store(0, Ordering::SeqCst);
                }
                replace(libc::SIGINT, &over, |current| current == handler);
            }
            true
        }

        fn note_no_more(&mut self) {
            self.noted = false;
            // Where another lies over it, which calls it, it stays and only hands on.
            match &mut self.int.saved {
                Some(saved) if is_note(saved.sa_sigaction) => *saved = under_note(*saved),
                _ => {
                    let there = sigaction(libc::SIGINT, std::ptr::null());
                    if is_note(there.sa_sigaction) {
                        replace(libc::SIGINT, &under_note(there), |current| {
                            current == there.sa_sigaction
                        });
                    }
                }
            }
        }

        fn each(&mut self) -> [&mut Taken; 3] {
            [&mut self.int, &mut self.term, &mut self.hup]
        }

        fn any(&self, needs: impl Fn(&Server) -> bool) -> bool {
            self.servers.values().any(needs)
        }

        /// Whether a server that ended owes signal `n` to someone: returned now, or once our
        /// handler goes, for to ours it would be a second one, which ends the process.
        fn owe(&mut self, n: usize, told: bool) -> Option<libc::c_int> {
            let loops = self.held && (n != INT || self.held_int);
            let taken = &mut *self.each()[n];
            let signal = taken.signal;
            let under = match taken.saved {
                Some(saved) if !loops => saved,
                _ => sigaction(signal, std::ptr::null()),
            };
            if n == INT && told && [libc::SIG_DFL, libc::SIG_IGN].contains(&under.sa_sigaction) {
                return None;
            }
            let now = loops || taken.saved.is_none();
            taken.owed |= !now;
            // Once for all that owe it.
            for server in self.servers.values_mut() {
                server.owes[n] = false;
            }
            now.then_some(signal)
        }
    }

    // SAFETY: `libc::sigaction` holds a handler address and a signal mask:
    // plain data, moved between threads only under the mutex.
    unsafe impl Send for Registry {}

    static STATE: Mutex<Option<Registry>> = Mutex::new(None);

    /// [`STATE`]'s lock across a fork, held and let go by the thread that forks.
    struct Forking(UnsafeCell<Option<MutexGuard<'static, Option<Registry>>>>);
    // SAFETY: only the thread that holds the lock in it touches it.
    unsafe impl Sync for Forking {}
    static FORKING: Forking = Forking(UnsafeCell::new(None));

    /// A forked child has our handlers, and no thread that acts on what they count. It gets back
    /// what was there before them, and leaves the parent's serves and runs to the parent.
    fn mind_forks() {
        extern "C" fn before() {
            let mut state = STATE.lock().unwrap_or_else(|err| err.into_inner());
            if let Some(registry) = state.as_mut() {
                for taken in registry.each() {
                    taken.at_fork = taken.seen.load(Ordering::SeqCst);
                }
            }
            // SAFETY: this thread holds the lock.
            unsafe { *FORKING.0.get() = Some(state) };
        }
        extern "C" fn in_parent() {
            // SAFETY: as above, since `before`.
            drop(unsafe { (*FORKING.0.get()).take() });
        }
        extern "C" fn in_child() {
            // SAFETY: as above, and this thread is the one that forked.
            let Some(mut state) = (unsafe { (*FORKING.0.get()).take() }) else {
                return;
            };
            let late = state.as_mut().map(Registry::leave_to_the_parent);
            drop(state);
            late.into_iter().for_each(pass_on);
        }
        static ONCE: Once = Once::new();
        // SAFETY: three handlers that live for ever.
        ONCE.call_once(|| unsafe {
            libc::pthread_atfork(Some(before), Some(in_parent), Some(in_child));
        });
    }

    extern "C" fn on_signal(signal: libc::c_int) {
        let seen = match signal {
            libc::SIGINT => &INTERRUPTS,
            libc::SIGTERM => &TERMINATIONS,
            _ => &HANGUPS,
        };
        let before = seen.fetch_add(1, Ordering::SeqCst);
        if signal == libc::SIGINT && before < AT_REST {
            HEARD_AT.store(came_at(), Ordering::SeqCst);
        }
        heard(signal, before);
    }

    /// The rest of the handler: it may run long after `before` was read.
    fn heard(signal: libc::c_int, before: usize) {
        if before >= AT_REST {
            let is_ours = sigaction(signal, std::ptr::null()).sa_sigaction == ours();
            let (left, under) = match signal {
                libc::SIGINT => (&LEFT_INT, &UNDER_INT),
                libc::SIGTERM => (&LEFT_TERM, &UNDER_TERM),
                _ => (&LEFT_HUP, &UNDER_HUP),
            };
            // Taken out while it runs, for it may call this one. The note ends such a circle itself.
            let handler = match under.load(Ordering::SeqCst) {
                _ if is_ours => libc::SIG_DFL,
                handler if is_note(handler) => handler,
                _ => under.swap(libc::SIG_DFL, Ordering::SeqCst),
            };
            if ![libc::SIG_DFL, libc::SIG_IGN].contains(&handler) {
                let informed = notes().iter().any(|[_, informed]| *informed == handler);
                // SAFETY: the address of a handler that takes the signal alone, or of a note that
                // does without the rest.
                unsafe {
                    if informed {
                        let (info, context) = (std::ptr::null_mut(), std::ptr::null_mut());
                        std::mem::transmute::<usize, Informed>(handler)(signal, info, context);
                    } else {
                        std::mem::transmute::<usize, extern "C" fn(libc::c_int)>(handler)(signal);
                    }
                }
                under.store(handler, Ordering::SeqCst);
                return;
            }
            if left.swap(0, Ordering::SeqCst) > now_ns() {
                if signal == libc::SIGINT {
                    HEARD_AT.store(came_at(), Ordering::SeqCst);
                }
                // Also when it was taken again since: then it counts for whoever has it now.
                send(signal);
                return;
            }
            if !is_ours {
                return;
            }
        }
        if before >= 1 && (!HELD.load(Ordering::SeqCst) || ENDS.load(Ordering::SeqCst)) {
            // SAFETY: async-signal-safe calls only (`signal`, `raise`).
            unsafe {
                libc::signal(signal, libc::SIG_DFL);
                libc::raise(signal);
            }
        }
    }

    const LEFT_NS: i64 = 1_000_000_000;

    /// Safe in a signal handler.
    pub(super) fn now_ns() -> i64 {
        // SAFETY: a plain libc call that fills the value it is given.
        unsafe {
            let mut now: libc::timespec = std::mem::zeroed();
            libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now);
            now.tv_sec * 1_000_000_000 + now.tv_nsec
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

    pub(super) fn to_default(signal: libc::c_int) {
        sigaction(signal, &action(libc::SIG_DFL));
    }

    pub(super) fn raise_default(signal: libc::c_int) {
        // SAFETY: plain libc calls with a valid signal number.
        unsafe {
            libc::signal(signal, libc::SIG_DFL);
            libc::raise(signal);
        }
    }

    /// To the process: this thread may block the signal, and `raise` reaches no other.
    pub(super) fn send(signal: libc::c_int) {
        if signal == libc::SIGINT {
            SENT_AT.store(now_ns(), Ordering::SeqCst);
            SENT_ON.store(HEARD_AT.load(Ordering::SeqCst), Ordering::SeqCst);
        }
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
        mind_forks();
        let registry = state.get_or_insert_with(Registry::default);
        let serve = stop.takes_any();
        let sighup = matches!(stop, Stop::Robot(..));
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
        let mut server = Server {
            stop,
            interrupted,
            began: std::time::Instant::now(),
            takes: [sigint, sigterm, sighup],
            owes: [false; 3],
        };
        if !registry.held {
            registry.catch_up(&mut server);
        }
        registry.servers.insert(id, server);
        Some(id)
    }

    pub(super) fn unregister(id: u64, told: bool) {
        let mut state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        let Some(registry) = state.as_mut() else {
            return;
        };
        let Some(mut ended) = registry.servers.remove(&id) else {
            return;
        };
        if matches!(ended.stop, Stop::Robot(..)) && registry.int.waits() {
            // It goes on to the program below, and the run says so too.
            ended.interrupted.store(true, Ordering::SeqCst);
        }
        if told && matches!(ended.stop, Stop::Serve(_)) {
            ended.owes[INT] = false;
        }
        let late = [0, 1, 2].map(|n| {
            let owed = ended.owes[n].then(|| registry.owe(n, told)).flatten();
            let programs = n == INT && registry.int.is_programs();
            let needed =
                registry.any(|server| server.takes[n] && (!programs || server.stop.takes_any()));
            let loops = if n == INT {
                registry.held_int
            } else {
                registry.held
            };
            let back = (!needed && !loops).then(|| registry.each()[n].give_back());
            owed.or(back.flatten())
        });
        if registry.servers.is_empty()
            && let Some(stop) = registry.stop_watcher.take()
        {
            stop.store(true, Ordering::SeqCst);
        }
        // Before it is sent on: ours kept the note of another run or loop off.
        registry.note_on_top();
        drop(state);
        pass_on(late);
    }

    pub(super) fn stop_robots(ago: Duration) {
        let state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        for server in state.iter().flat_map(|registry| registry.servers.values()) {
            if matches!(server.stop, Stop::Robot(..)) && server.began.elapsed() >= ago {
                server.stop.fire("the program ends");
            }
        }
    }

    pub(super) fn gives_back() -> bool {
        let state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        state.as_ref().is_some_and(|registry| {
            registry.any(|server| match &server.stop {
                Stop::Robot(trigger, given_back) => {
                    trigger.reason().is_some() && !given_back.is_cancelled()
                }
                _ => false,
            })
        })
    }

    pub(super) fn hold(held: bool) {
        let mut state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        mind_forks();
        let registry = state.get_or_insert_with(Registry::default);
        if registry.runs == 0 {
            registry.note_no_more();
        }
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
            // Each only where it would end the process: a program's language has a handler for SIGINT.
            registry.held_int = registry.int.take(false);
            registry.term.take(false);
            registry.hup.take(false);
        } else {
            let [int, term, hup] =
                [0, 1, 2].map(|n| registry.any(|s| s.stop.takes_any() && s.takes[n]));
            if int {
                registry.int.take(true);
            }
            if term {
                registry.term.take(true);
            }
            if hup {
                registry.hup.take_unless_ignored();
            }
        }
        // Before it is sent on: ours kept the note of another run or loop off.
        registry.note_on_top();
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
        if signal == libc::SIGINT {
            registry.note_no_more();
        }
        match signal {
            libc::SIGINT => registry.held_int = registry.int.take(true),
            libc::SIGTERM => _ = registry.term.take(true),
            libc::SIGHUP => _ = registry.hup.take(true),
            _ => {}
        }
    }

    /// When the last SIGINT came that [`note`] saw and nobody has asked for, or 0.
    static NOTED_AT: AtomicI64 = AtomicI64::new(0);
    /// The same, and nobody takes it.
    static LAST_AT: AtomicI64 = AtomicI64::new(0);
    /// When ours heard of the SIGINT that it now sends on, or 0.
    static SENT_ON: AtomicI64 = AtomicI64::new(0);
    static SENT_AT: AtomicI64 = AtomicI64::new(0);
    /// The handlers that [`note`] was ever put over. Each has a native function of its own, which
    /// always hands on to it: a library calls or puts back the one that it found, and the system may
    /// have begun to call one before another took its place.
    static UNDER: [(AtomicUsize, AtomicBool); PLACES] =
        [const { (AtomicUsize::new(libc::SIG_DFL), AtomicBool::new(false)) }; PLACES];

    const PLACES: usize = 8;

    /// A handler that the system tells more than the signal.
    type Informed = extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void);

    extern "C" fn note<const PLACE: usize>(signal: libc::c_int) {
        note_and_hand_on(PLACE, signal, std::ptr::null_mut(), std::ptr::null_mut());
    }

    extern "C" fn note_informed<const PLACE: usize>(
        signal: libc::c_int,
        info: *mut libc::siginfo_t,
        context: *mut libc::c_void,
    ) {
        note_and_hand_on(PLACE, signal, info, context);
    }

    fn notes() -> [[libc::sighandler_t; 2]; PLACES] {
        macro_rules! at {
            ($($place:literal)*) => {
                [$([
                    note::<$place> as extern "C" fn(libc::c_int) as usize,
                    note_informed::<$place> as Informed as usize,
                ]),*]
            };
        }
        at!(0 1 2 3 4 5 6 7)
    }

    fn is_note(handler: libc::sighandler_t) -> bool {
        notes().as_flattened().contains(&handler)
    }

    /// What lies under a note, installed as that was.
    fn under_note(mut note: libc::sigaction) -> libc::sigaction {
        let place = notes()
            .iter()
            .position(|notes| notes.contains(&note.sa_sigaction));
        if let Some(place) = place {
            note.sa_sigaction = UNDER[place].0.load(Ordering::SeqCst);
        }
        note
    }

    /// The function that hands on to `handler`, called as the system would call that. The registry's
    /// lock is held. `None` when the places are used up: then nothing lies over it.
    fn note_over(handler: libc::sighandler_t, informed: bool) -> Option<libc::sighandler_t> {
        let place = UNDER.iter().position(|(under, _)| {
            [handler, libc::SIG_DFL].contains(&under.load(Ordering::SeqCst))
        })?;
        UNDER[place].1.store(informed, Ordering::SeqCst);
        UNDER[place].0.store(handler, Ordering::SeqCst);
        Some(notes()[place][usize::from(informed)])
    }

    /// When the SIGINT came that is being handled: one that ours sent on, when that heard of it. It
    /// must not count for a later one, for that would end nothing that began since.
    fn came_at() -> i64 {
        let now = now_ns();
        match SENT_ON.swap(0, Ordering::SeqCst) {
            at if at != 0 && now < SENT_AT.load(Ordering::SeqCst) + SENT_NS => at,
            _ => now,
        }
    }

    const SENT_NS: i64 = 200_000_000;

    /// The threads that are inside [`note`], which of [`UNDER`] each has called, by bit, and since
    /// when. A handler that leaves by `siglongjmp` never comes back there: a mark is void after
    /// [`ROUND_NS`].
    static INSIDE: [(AtomicUsize, AtomicUsize, AtomicI64); 8] =
        [const { (AtomicUsize::new(0), AtomicUsize::new(0), AtomicI64::new(0)) }; 8];

    const ROUND_NS: i64 = 100_000_000;

    /// Only what a signal handler may do: atomics, `clock_gettime` and `pthread_self`. `info` is null
    /// where the caller has none.
    fn note_and_hand_on(
        place: usize,
        signal: libc::c_int,
        info: *mut libc::siginfo_t,
        context: *mut libc::c_void,
    ) {
        let errno = errno();
        // SAFETY: plain libc calls; `errno` is this thread's own.
        let (kept, me) = unsafe { (*errno, libc::pthread_self() as usize) };
        let (order, now) = (Ordering::SeqCst, now_ns());
        let marked = INSIDE.iter().find(|(thread, ..)| thread.load(order) == me);
        let begins = marked.is_none_or(|(.., since)| now > since.load(order) + ROUND_NS);
        if begins {
            let at = came_at();
            NOTED_AT.store(at, order);
            LAST_AT.fetch_max(at, order);
        }
        let inside = marked.or_else(|| {
            let mut all = INSIDE.iter();
            all.find(|(thread, ..)| thread.compare_exchange(0, me, order, order).is_ok())
        });
        if let (true, Some((_, called, since))) = (begins, inside) {
            called.store(0, order);
            since.store(now, order);
        }
        let called = inside.map_or(0, |(_, called, _)| called.load(order));
        // A library that put its own over this one again has them call each other: each once.
        let next = (0..=place).rev().find(|at| called & (1 << at) == 0);
        if let Some(next) = next {
            if let Some((_, called, _)) = inside {
                called.fetch_or(1 << next, order);
            }
            let handler = UNDER[next].0.load(order);
            // SAFETY: the address of a handler that was installed as one with or without these
            // arguments. One that reads `info` finds the signal there, and no sender.
            unsafe {
                if UNDER[next].1.load(order) {
                    let mut alone: libc::siginfo_t = std::mem::zeroed();
                    alone.si_signo = signal;
                    let info = if info.is_null() { &raw mut alone } else { info };
                    std::mem::transmute::<usize, Informed>(handler)(signal, info, context);
                } else {
                    std::mem::transmute::<usize, extern "C" fn(libc::c_int)>(handler)(signal);
                }
            }
        }
        if let (true, Some((thread, ..))) = (begins, inside) {
            // It may be another thread's by now.
            let _ = thread.compare_exchange(me, 0, order, order);
        }
        // SAFETY: as above.
        unsafe { *errno = kept };
    }

    fn errno() -> *mut libc::c_int {
        // SAFETY: it only says where this thread's `errno` is.
        unsafe {
            #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
            return libc::__error();
            #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "freebsd")))]
            return libc::__errno_location();
        }
    }

    pub(super) fn note_for_a_run(begins: bool) {
        let mut state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        mind_forks();
        let registry = state.get_or_insert_with(Registry::default);
        if begins {
            registry.runs += 1;
            return;
        }
        // In a forked child it is none already.
        registry.runs = registry.runs.saturating_sub(1);
        if registry.runs == 0 && !registry.held {
            registry.note_no_more();
        }
    }

    pub(super) fn keep_the_native<R>(set: impl FnOnce() -> R) -> R {
        let none = [libc::SIG_DFL, libc::SIG_IGN];
        let kept = sigaction(libc::SIGINT, std::ptr::null());
        let done = set();
        let there = sigaction(libc::SIGINT, std::ptr::null()).sa_sigaction;
        if !none.contains(&there) && there != ours() {
            // Ours, for a loop or a run, goes under it.
            if !none.contains(&kept.sa_sigaction) && kept.sa_sigaction != ours() {
                replace(libc::SIGINT, &kept, |current| current == there);
            }
        }
        last_noted();
        done
    }

    pub(super) fn interrupts_by_default() -> bool {
        let state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        let there = sigaction(libc::SIGINT, std::ptr::null()).sa_sigaction;
        // Another serve may have taken it already.
        let taken = state
            .as_ref()
            .is_some_and(|registry| registry.int.saved.is_some() && !registry.int.is_programs());
        there == libc::SIG_DFL || (there == ours() && taken)
    }

    /// When the last SIGINT came that [`note`] saw, by [`now_ns`]. Lays it first, over a handler that
    /// was set since.
    pub(super) fn last_noted() -> i64 {
        let mut state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(registry) = state.as_mut() {
            registry.note_on_top();
        }
        LAST_AT.load(Ordering::SeqCst)
    }

    pub(super) fn note_interrupts() -> Option<Duration> {
        let mut state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        if !state.as_mut()?.note_on_top() {
            return None;
        }
        match NOTED_AT.swap(0, Ordering::SeqCst) {
            0 => None,
            at => Some(Duration::from_nanos((now_ns() - at).max(0).unsigned_abs())),
        }
    }

    pub(super) fn end_at_next() {
        let mut state = STATE.lock().unwrap_or_else(|err| err.into_inner());
        let Some(registry) = state.as_mut().filter(|registry| registry.held) else {
            return;
        };
        for taken in [&mut registry.int, &mut registry.term, &mut registry.hup] {
            let none = |seen: &AtomicUsize| {
                let (from, to) = (Ordering::SeqCst, Ordering::SeqCst);
                seen.compare_exchange(0, 1, from, to).is_ok()
            };
            if taken.saved.is_some() && none(taken.seen) {
                taken.acted = 1;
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
            // The loop sends the signal on itself.
            match server.stop {
                Stop::Serve(_) => {
                    let sigint = signal == NAMES[INT];
                    server.interrupted.fetch_or(sigint, Ordering::SeqCst);
                    server.stop.fire(signal);
                }
                Stop::Robot(..) => _ = server.stop.fire("robot loop"),
                Stop::Run(_) => {}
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
