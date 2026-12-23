use super::super::enter_run;
use super::*;
use crate::ext::CancelToken;

/// The program's own handler, installed over whatever is there.
fn install_programs() -> libc::sigaction {
    sigaction(libc::SIGINT, &action(programs()))
}

/// The signals the program's own handler had.
static PROGRAMS: AtomicUsize = AtomicUsize::new(0);

fn programs() -> libc::sighandler_t {
    extern "C" fn handler(_: libc::c_int) {
        PROGRAMS.fetch_add(1, Ordering::SeqCst);
    }
    handler as extern "C" fn(libc::c_int) as usize
}

fn current() -> libc::sighandler_t {
    sigaction(libc::SIGINT, std::ptr::null()).sa_sigaction
}

#[tokio::test]
async fn a_signal_received_before_the_watcher_starts_is_delivered() {
    let trigger = crate::lifecycle::ShutdownTrigger::new();
    let mut registry = Registry::default();
    registry.servers.insert(
        1,
        Server {
            stop: Stop::Serve(trigger.clone()),
            interrupted: Arc::new(AtomicBool::new(false)),
            sigint: false,
            sigterm: true,
            sighup: false,
        },
    );
    *STATE.lock().unwrap() = Some(registry);
    SIGTERMS.store(1, Ordering::SeqCst);
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    let watcher = std::thread::spawn(move || watch(&flag));
    trigger.cancelled().await;
    stop.store(true, Ordering::SeqCst);
    watcher.join().unwrap();
    assert_eq!(trigger.reason().as_deref(), Some("sigterm"));
}

#[test]
fn a_programs_handler_from_before_a_run_keeps_the_signal() {
    install_programs();
    assert!(enter_run(CancelToken::new()).is_none());
    assert_eq!(current(), programs());
}

#[test]
fn a_programs_handler_from_during_a_run_outlives_it() {
    let run = enter_run(CancelToken::new());
    assert_eq!(current(), ours());
    install_programs();
    assert!(enter_run(CancelToken::new()).is_none(), "a later run");
    drop(run);
    assert_eq!(current(), programs());
}

#[test]
fn a_programs_handler_a_serve_took_goes_back_with_the_serve_and_keeps_runs_out() {
    let enter_serve = || super::super::enter(crate::lifecycle::ShutdownTrigger::new());
    let before = enter_run(CancelToken::new());
    install_programs();
    let serves = [enter_serve(), enter_serve()];
    assert!(enter_run(CancelToken::new()).is_none(), "a run beside it");
    for serve in serves {
        assert_eq!(current(), ours());
        drop(serve);
    }
    assert_eq!(current(), programs());
    drop(before);
    assert_eq!(current(), programs());
}

#[test]
fn a_run_keeps_the_signal_after_a_serve_beside_it_ends() {
    let run = enter_run(CancelToken::new());
    drop(super::super::enter(crate::lifecycle::ShutdownTrigger::new()));
    assert_eq!(current(), ours());
    drop(run);
    assert_eq!(current(), libc::SIG_DFL);
}

#[test]
fn a_handler_installed_between_the_look_and_the_exchange_goes_back() {
    for (before, new) in [(libc::SIG_DFL, ours()), (ours(), libc::SIG_DFL)] {
        sigaction(libc::SIGINT, &action(before));
        let mut looks = 0;
        let replaced = replace(libc::SIGINT, &action(new), |found| {
            looks += 1;
            if looks == 1 {
                install_programs();
            }
            found == before
        });
        assert!(replaced.is_none() && looks == 2);
        assert_eq!(current(), programs());
    }
}

#[test]
fn runs_at_once_share_one_handler_until_the_last_ends() {
    let first = enter_run(CancelToken::new());
    let second = enter_run(CancelToken::new());
    drop(first);
    assert_eq!(current(), ours());
    drop(second);
    assert_eq!(current(), libc::SIG_DFL);
}

#[test]
fn our_handler_put_back_after_the_run_yields_to_the_default() {
    let run = enter_run(CancelToken::new());
    let displaced = install_programs();
    drop(run);
    sigaction(libc::SIGINT, &displaced);
    assert_eq!(current(), ours());
    assert_eq!(INTERRUPTS.load(Ordering::SeqCst), AT_REST);
    let next = enter_run(CancelToken::new());
    assert_eq!(INTERRUPTS.load(Ordering::SeqCst), 0);
    drop(next);
    assert_eq!(current(), libc::SIG_DFL);
}

#[test]
fn a_signal_nothing_acted_on_goes_to_the_programs_handler_and_one_acted_on_does_not() {
    install_programs();
    for (acted, had) in [(false, 1), (true, 1)] {
        // A stop flag in place keeps a watcher from starting and acting first.
        *STATE.lock().unwrap() = Some(Registry {
            stop_watcher: Some(Arc::default()),
            ..Registry::default()
        });
        let trigger = crate::lifecycle::ShutdownTrigger::new();
        let serve = super::super::enter(trigger.clone());
        // SAFETY: a plain libc call; the handler in place is ours.
        unsafe { libc::raise(libc::SIGINT) };
        if acted {
            act();
        }
        // The thread that ends the serve blocks the signal, as a program's worker threads may.
        let ending = std::thread::spawn(move || {
            // SAFETY: plain libc calls on a set they fill.
            unsafe {
                let mut blocked: libc::sigset_t = std::mem::zeroed();
                libc::sigfillset(&mut blocked);
                libc::pthread_sigmask(libc::SIG_BLOCK, &blocked, std::ptr::null_mut());
            }
            drop(serve);
        });
        ending.join().unwrap();
        while PROGRAMS.load(Ordering::SeqCst) < had {
            std::thread::yield_now();
        }
        assert_eq!(trigger.reason().is_some(), acted);
        assert_eq!(PROGRAMS.load(Ordering::SeqCst), had, "acted on: {acted}");
    }
}

#[test]
fn a_serve_leaves_the_signals_to_a_robot_loop_and_is_stopped_by_it() {
    let before = crate::lifecycle::ShutdownTrigger::new();
    let _before = super::super::enter(before.clone());
    install_programs();
    hold(true);
    assert_eq!(current(), programs());
    let during = crate::lifecycle::ShutdownTrigger::new();
    let during_scope = super::super::enter(during.clone());
    assert_eq!(current(), programs(), "a serve that starts meanwhile");
    stop_serves("sigint");
    assert!(during_scope.interrupted());
    for stopped in [&before, &during] {
        assert_eq!(stopped.reason().as_deref(), Some("sigint"));
    }
    hold(false);
    assert_eq!(
        current(),
        ours(),
        "the loop is over, and the serves are not"
    );
}

#[test]
fn a_signal_from_just_before_a_robot_loop_still_stops_the_serve() {
    install_programs();
    // A stop flag in place keeps a watcher from starting and acting first.
    *STATE.lock().unwrap() = Some(Registry {
        stop_watcher: Some(Arc::default()),
        ..Registry::default()
    });
    let trigger = crate::lifecycle::ShutdownTrigger::new();
    let _serve = super::super::enter(trigger.clone());
    // SAFETY: a plain libc call; the handler in place is ours.
    unsafe { libc::raise(libc::SIGINT) };
    hold(true);
    assert_eq!(trigger.reason().as_deref(), Some("sigint"));
    assert_eq!(PROGRAMS.load(Ordering::SeqCst), 0, "it went to the serve");
}

#[test]
fn a_robot_loop_keeps_its_signals_when_a_serve_and_a_run_beside_it_end() {
    let of = |signal| sigaction(signal, std::ptr::null()).sa_sigaction;
    hold(true);
    let run = enter_run(CancelToken::new());
    take_for_loops(libc::SIGINT);
    drop(super::super::enter(crate::lifecycle::ShutdownTrigger::new()));
    drop(run);
    for signal in [libc::SIGTERM, libc::SIGHUP, libc::SIGINT] {
        assert_eq!(taken(), None);
        for _ in 0..2 {
            // SAFETY: a plain libc call; the handler in place is ours.
            unsafe { libc::raise(signal) };
        }
        assert_eq!(taken(), Some(signal), "and the process lives on");
    }
    hold(false);
    for signal in [libc::SIGTERM, libc::SIGHUP, libc::SIGINT] {
        assert_eq!(of(signal), libc::SIG_DFL);
    }
}

#[test]
fn a_run_on_a_robot_ends_by_sighup_and_leaves_it_to_a_program_that_ignores_it() {
    let of = || sigaction(libc::SIGHUP, std::ptr::null()).sa_sigaction;
    // A stop flag in place keeps a watcher from starting and acting first.
    *STATE.lock().unwrap() = Some(Registry {
        stop_watcher: Some(Arc::default()),
        ..Registry::default()
    });
    sigaction(libc::SIGHUP, &action(programs()));
    let trigger = crate::lifecycle::ShutdownTrigger::new();
    let run = super::super::enter_robot(trigger.clone());
    // SAFETY: a plain libc call; the handler in place is ours.
    unsafe { libc::raise(libc::SIGHUP) };
    act();
    assert_eq!(trigger.reason().as_deref(), Some("sighup"));
    drop(run);
    assert_eq!(of(), programs());
    super::super::pass_on("sighup");
    while PROGRAMS.load(Ordering::SeqCst) == 0 {
        std::thread::yield_now();
    }

    sigaction(libc::SIGHUP, &action(libc::SIG_IGN));
    let run = super::super::enter_robot(crate::lifecycle::ShutdownTrigger::new());
    assert_eq!(of(), libc::SIG_IGN);
    drop(run);
    assert_eq!(of(), libc::SIG_IGN);
    sigaction(libc::SIGHUP, &action(libc::SIG_DFL));
}

#[test]
fn a_handler_put_over_a_run_s_still_reaches_the_programs_once_the_run_is_over() {
    static OVER: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn over(signal: libc::c_int) {
        OVER.fetch_add(1, Ordering::SeqCst);
        on_signal(signal);
    }
    let robot = || super::super::enter_robot(crate::lifecycle::ShutdownTrigger::new());
    let mut had = 0;
    for beside in [false, true] {
        UNDER_INT.store(libc::SIG_DFL, Ordering::SeqCst);
        install_programs();
        let run = robot();
        sigaction(
            libc::SIGINT,
            &action(over as extern "C" fn(libc::c_int) as usize),
        );
        let second = beside.then(robot);
        drop(run);
        drop(second);
        for held in [false, false, true] {
            hold(held);
            // SAFETY: a plain libc call; the handler in place is the one above.
            unsafe { libc::raise(libc::SIGINT) };
            had += 1;
            let heard = [&OVER, &PROGRAMS].map(|count| count.load(Ordering::SeqCst));
            assert_eq!(heard, [had, had], "a run beside it: {beside}");
        }
        hold(false);
    }
    sigaction(libc::SIGINT, &action(libc::SIG_DFL));
}
