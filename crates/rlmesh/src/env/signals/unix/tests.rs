use super::super::enter_run;
use super::*;
use std::sync::atomic::AtomicI32;

use crate::ext::CancelToken;
use tokio_util::sync::CancellationToken;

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
            interrupted: Arc::default(),
            began: std::time::Instant::now(),
            takes: [false, true, false],
            owes: [false; 3],
        },
    );
    *STATE.lock().unwrap() = Some(registry);
    TERMINATIONS.store(1, Ordering::SeqCst);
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
            serve.end(acted);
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
    assert!(is_note(current()));
    let during = crate::lifecycle::ShutdownTrigger::new();
    let during_scope = super::super::enter(during.clone());
    assert!(is_note(current()), "a serve that starts meanwhile");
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
    let run = super::super::enter_robot(trigger.clone(), Default::default());
    // SAFETY: a plain libc call; the handler in place is ours.
    unsafe { libc::raise(libc::SIGHUP) };
    act();
    assert_eq!(trigger.reason().as_deref(), Some("sighup"));
    drop(run);
    assert_eq!(of(), programs());
    while PROGRAMS.load(Ordering::SeqCst) == 0 {
        std::thread::yield_now();
    }

    sigaction(libc::SIGHUP, &action(libc::SIG_IGN));
    let run =
        super::super::enter_robot(crate::lifecycle::ShutdownTrigger::new(), Default::default());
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
    let robot =
        || super::super::enter_robot(crate::lifecycle::ShutdownTrigger::new(), Default::default());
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

/// How a child process that runs `body` ends: by this signal, or `None` when it returns.
fn ended_by(body: impl FnOnce()) -> Option<libc::c_int> {
    // SAFETY: the child runs `body` alone and leaves without unwinding into the test harness.
    let status = unsafe {
        let child = libc::fork();
        if child == 0 {
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body));
            libc::_exit(if ran.is_ok() { 0 } else { 101 });
        }
        let mut status = 0;
        libc::waitpid(child, &mut status, 0);
        status
    };
    if libc::WIFSIGNALED(status) {
        return Some(libc::WTERMSIG(status));
    }
    assert_eq!(libc::WEXITSTATUS(status), 0, "the child's own assertion");
    None
}

/// A stop flag in place keeps a watcher from starting and acting first.
fn without_a_watcher() {
    *STATE.lock().unwrap() = Some(Registry {
        stop_watcher: Some(Arc::default()),
        ..Registry::default()
    });
}

fn raise(signal: libc::c_int) {
    // SAFETY: a plain libc call; the handler in place is ours or the program's.
    unsafe { libc::raise(signal) };
}

fn robot() -> (super::super::SignalScope, crate::lifecycle::ShutdownTrigger) {
    let trigger = crate::lifecycle::ShutdownTrigger::new();
    (
        super::super::enter_robot(trigger.clone(), Default::default()),
        trigger,
    )
}

/// The kernel may hand a signal of the process to any thread.
fn until_the_program_had(count: usize) {
    while PROGRAMS.load(Ordering::SeqCst) < count {
        std::thread::yield_now();
    }
    assert_eq!(PROGRAMS.load(Ordering::SeqCst), count);
}

const ALL: [libc::c_int; 3] = [libc::SIGINT, libc::SIGTERM, libc::SIGHUP];

#[test]
fn a_call_of_ours_under_way_as_it_is_given_back_sends_its_signal_on_once() {
    for (n, signal) in ALL.into_iter().enumerate() {
        for held in [false, true] {
            without_a_watcher();
            sigaction(signal, &action(programs()));
            let give_back: Box<dyn FnOnce()> = if held {
                hold(true);
                take_for_loops(signal);
                Box::new(|| hold(false))
            } else {
                let (run, _) = robot();
                Box::new(|| drop(run))
            };
            assert_eq!(sigaction(signal, std::ptr::null()).sa_sigaction, ours());
            give_back();
            let had = n * 2 + usize::from(held);
            assert_eq!(PROGRAMS.load(Ordering::SeqCst), had);
            on_signal(signal);
            until_the_program_had(had + 1);
            on_signal(signal);
            assert_eq!(PROGRAMS.load(Ordering::SeqCst), had + 1, "{signal} {held}");
        }
        sigaction(signal, &action(libc::SIG_DFL));
        let ended = ended_by(|| {
            hold(true);
            take_for_loops(signal);
            hold(false);
            on_signal(signal);
        });
        assert_eq!(ended, Some(signal), "nobody else handles it");
    }
}

#[test]
fn a_call_of_ours_under_way_is_not_lost_to_a_handler_that_was_put_over_ours() {
    for (had, signal) in ALL.into_iter().enumerate() {
        for taken_again in [true, false] {
            without_a_watcher();
            hold(true);
            take_for_loops(signal);
            // As Python's own: it does not call ours.
            sigaction(signal, &action(programs()));
            if taken_again {
                take_for_loops(signal);
            }
            hold(false);
            on_signal(signal);
            until_the_program_had(had * 2 + if taken_again { 1 } else { 2 });
            sigaction(signal, &action(libc::SIG_DFL));
        }
    }
}

#[test]
fn a_call_of_ours_under_way_as_it_is_given_back_and_taken_again_counts_for_the_next() {
    for signal in ALL {
        let ended = ended_by(|| {
            without_a_watcher();
            drop(robot());
            let (run, trigger) = robot();
            heard(signal, AT_REST);
            assert!(trigger.reason().is_none());
            act();
            assert!(
                trigger.reason().is_some(),
                "the run ends, and the process does not"
            );
            std::mem::forget(run);
        });
        assert_eq!(ended, None);
        let ended = ended_by(|| {
            without_a_watcher();
            drop(robot());
            hold(true);
            take_for_loops(signal);
            heard(signal, AT_REST);
            assert_eq!(taken(), Some(signal));
        });
        assert_eq!(ended, None);
    }
}

#[test]
fn every_signal_that_came_together_is_told_or_handed_on() {
    without_a_watcher();
    hold(true);
    for signal in [libc::SIGTERM, libc::SIGHUP] {
        sigaction(signal, &action(programs()));
        take_for_loops(signal);
        raise(signal);
    }
    assert_eq!(taken(), Some(libc::SIGTERM));
    hold(false);
    until_the_program_had(1);
}

#[test]
fn a_loop_whose_parts_are_safe_ends_by_a_signal_that_came_before_it_said_so_or_after() {
    let ends = |before: bool| {
        ended_by(move || {
            hold(true);
            if before {
                raise(libc::SIGTERM);
            }
            end_at_next();
            assert_eq!(taken(), before.then_some(libc::SIGTERM));
            raise(libc::SIGTERM);
        })
    };
    assert_eq!([true, false].map(ends), [Some(libc::SIGTERM); 2]);
}

#[test]
fn an_interrupt_that_a_runs_outcome_does_not_tell_of_goes_to_whoever_had_it_before() {
    let run = |outcome: Result<(), &'static str>| {
        ended_by(move || {
            without_a_watcher();
            let token = CancelToken::new();
            let told = |err: &&str| *err == "cancelled";
            let ran = crate::binding::interruptible(&token, told, || {
                raise(libc::SIGINT);
                act();
                outcome
            });
            assert!(token.take() && ran == Err("cancelled"));
        })
    };
    assert_eq!(run(Ok(())), Some(libc::SIGINT));
    assert_eq!(run(Err("no such environment")), Some(libc::SIGINT));
    assert_eq!(run(Err("cancelled")), None, "its outcome says so");
}

#[test]
fn an_interrupt_of_a_run_that_panics_ends_the_process() {
    let ended = ended_by(|| {
        without_a_watcher();
        let _ = std::panic::catch_unwind(|| {
            let run = || -> Result<(), ()> {
                raise(libc::SIGINT);
                act();
                panic!("the run")
            };
            crate::binding::interruptible(&CancelToken::new(), |()| true, run)
        });
    });
    assert_eq!(ended, Some(libc::SIGINT));
}

#[test]
fn signals_of_every_kind_in_one_moment_are_all_sent_on() {
    let take_all = || {
        without_a_watcher();
        let (run, _) = robot();
        ALL.into_iter().for_each(raise);
        act();
        run.end(true);
    };
    assert_eq!(ended_by(take_all), Some(libc::SIGTERM), "by default");
    for signal in ALL {
        sigaction(signal, &action(programs()));
    }
    take_all();
    until_the_program_had(3);
}

#[test]
fn runs_at_once_send_a_signal_on_once_when_the_last_has_ended() {
    for signal in ALL {
        let ends = |told: bool| {
            ended_by(move || {
                without_a_watcher();
                let (first, _) = robot();
                let (second, _) = robot();
                raise(signal);
                act();
                let (later, heard) = robot();
                assert!(heard.reason().is_some(), "it began while they were ending");
                first.end(told);
                let (last, heard) = robot();
                assert!(heard.reason().is_some());
                second.end(told);
                later.end(told);
                // Only here, for the others were still giving their robots back.
                last.end(told);
                assert!(told && signal == libc::SIGINT, "it lives on");
            })
        };
        assert_eq!(ends(false), Some(signal));
        assert_eq!(ends(true), (signal != libc::SIGINT).then_some(signal));
    }
    install_programs();
    without_a_watcher();
    let runs = [robot().0, robot().0];
    raise(libc::SIGINT);
    act();
    for run in runs {
        assert_eq!(PROGRAMS.load(Ordering::SeqCst), 0);
        run.end(true);
    }
    until_the_program_had(1);
}

#[test]
fn a_run_that_begins_beside_a_serve_that_a_signal_stops_takes_the_next_one_as_its_first() {
    let ended = ended_by(|| {
        without_a_watcher();
        let serve = super::super::enter(crate::lifecycle::ShutdownTrigger::new());
        raise(libc::SIGTERM);
        act();
        let (run, trigger) = robot();
        assert!(trigger.reason().is_none());
        raise(libc::SIGTERM);
        act();
        assert_eq!(trigger.reason().as_deref(), Some("sigterm"));
        std::mem::forget((serve, run));
    });
    assert_eq!(ended, None);
}

#[test]
fn a_run_that_ends_beside_a_robot_loop_leaves_its_signal_to_the_loop() {
    without_a_watcher();
    let runs = [robot().0, robot().0];
    raise(libc::SIGTERM);
    act();
    hold(true);
    assert_eq!(taken(), None);
    runs.into_iter().for_each(drop);
    while TERMINATIONS.load(Ordering::SeqCst) == 0 {
        std::thread::yield_now();
    }
    assert_eq!(TERMINATIONS.load(Ordering::SeqCst), 1);
    assert_eq!(taken(), Some(libc::SIGTERM));
    hold(false);
}

#[test]
fn a_run_that_begins_as_a_signal_waits_for_the_handler_to_go_back_sends_it_no_second_time() {
    sigaction(libc::SIGTERM, &action(programs()));
    without_a_watcher();
    let [first, second] = [robot().0, robot().0];
    raise(libc::SIGTERM);
    act();
    drop(first);
    let (later, heard) = robot();
    assert!(heard.reason().is_some());
    hold(true);
    until_the_program_had(1);
    drop(second);
    drop(later);
    hold(false);
    assert_eq!(PROGRAMS.load(Ordering::SeqCst), 1);
    sigaction(libc::SIGTERM, &action(libc::SIG_DFL));
}

#[test]
fn a_sigterm_that_did_not_stop_the_serve_is_sent_on() {
    let ends = |before: Option<&'static str>| {
        ended_by(move || {
            without_a_watcher();
            let stopped = crate::lifecycle::ShutdownTrigger::new();
            stopped.trigger("local shutdown");
            // One that had stopped already does not count when another is stopped by it.
            let _stopped = super::super::enter_with(stopped, true);
            let trigger = crate::lifecycle::ShutdownTrigger::new();
            let serves = [true, false].map(|int| super::super::enter_with(trigger.clone(), int));
            if let Some(before) = before {
                trigger.trigger(before);
            }
            raise(libc::SIGTERM);
            act();
            drop(serves);
        })
    };
    assert_eq!(ends(None), None, "it did what it asks for");
    assert_eq!(ends(Some("local shutdown")), Some(libc::SIGTERM));
    assert_eq!(ends(Some("sigint")), Some(libc::SIGTERM));
}

#[test]
fn a_forked_child_ends_by_a_signal_and_hears_of_those_for_a_run_of_its_own() {
    let stopped = crate::lifecycle::ShutdownTrigger::new();
    let serve = super::super::enter(stopped.clone());
    let run = robot();
    for signal in ALL {
        assert_eq!(ended_by(|| raise(signal)), Some(signal));
        let ended = ended_by(|| {
            let (own, trigger) = robot();
            raise(signal);
            while trigger.reason().is_none() {
                std::thread::yield_now();
            }
            std::mem::forget(own);
        });
        assert_eq!(ended, None, "it hears of it");
    }
    assert!(stopped.reason().is_none() && run.1.reason().is_none());
    raise(libc::SIGTERM);
    act();
    assert!(stopped.reason().is_some(), "the parent's are as before");
    std::mem::forget((serve, run));
}

#[test]
fn a_forked_child_has_the_programs_handler_from_before_and_none_of_the_parents_signals() {
    install_programs();
    without_a_watcher();
    let (run, _) = robot();
    raise(libc::SIGINT);
    let ended = ended_by(|| {
        assert_eq!(current(), programs());
        assert_eq!(
            PROGRAMS.load(Ordering::SeqCst),
            0,
            "that one was the parent's"
        );
        raise(libc::SIGINT);
        assert_eq!(PROGRAMS.load(Ordering::SeqCst), 1);
    });
    assert_eq!(ended, None);
    act();
    drop(run);
    until_the_program_had(1);
}

#[test]
fn the_end_of_the_process_waits_for_a_robot_that_is_being_given_back() {
    without_a_watcher();
    let (trigger, back) = (
        crate::lifecycle::ShutdownTrigger::new(),
        CancellationToken::new(),
    );
    let run = super::super::enter_robot(trigger.clone(), back.clone());
    let wait = |stops| super::super::wait_for_the_robots(Duration::from_secs(60), stops);
    wait(None);
    super::super::wait_for_the_robots(Duration::ZERO, Some(Duration::from_secs(3600)));
    assert!(trigger.reason().is_none());
    let begun = std::sync::Barrier::new(2);
    std::thread::scope(|threads| {
        threads.spawn(|| {
            begun.wait();
            back.cancel();
        });
        begun.wait();
        wait(Some(Duration::ZERO));
        assert!(back.is_cancelled() && trigger.reason().is_some());
    });
    drop(run);
}

#[test]
fn an_interrupt_is_noted_for_a_run_in_another_thread_and_the_programs_handler_comes_back() {
    install_programs();
    without_a_watcher();
    let robot =
        || super::super::enter_robot(crate::lifecycle::ShutdownTrigger::new(), Default::default());
    let noted = super::super::note_for_a_run();
    assert!(note_interrupts().is_none());
    raise(libc::SIGINT);
    assert!(note_interrupts().is_some());
    assert_eq!(PROGRAMS.swap(0, Ordering::SeqCst), 1);
    let run = robot();
    raise(libc::SIGINT);
    assert!(run.end(false), "nothing had looked yet as it ended");
    until_the_program_had(1);
    assert!(!robot().end(false));
    assert!(is_note(current()), "it closes, or is set up");
    assert!(note_interrupts().is_some());
    hold(true);
    hold(false);
    assert!(is_note(current()), "a loop beside it is over");
    let main_threads = robot();
    drop(noted);
    drop(main_threads);
    assert_eq!(current(), programs());
    assert!(note_interrupts().is_none());
    sigaction(libc::SIGINT, &action(libc::SIG_DFL));
}

#[test]
fn an_interrupt_is_noted_for_the_loops_and_left_to_the_programs_handler() {
    install_programs();
    without_a_watcher();
    assert!(note_interrupts().is_none());
    assert_eq!(current(), programs(), "no loop drives");
    hold(true);
    for came in 1..3 {
        assert!(note_interrupts().is_none());
        assert!(is_note(current()));
        raise(libc::SIGINT);
        assert_eq!(PROGRAMS.load(Ordering::SeqCst), came);
        assert!(note_interrupts().is_some());
        // As Python does with each new handler.
        install_programs();
        raise(libc::SIGINT);
        assert_eq!(PROGRAMS.swap(came, Ordering::SeqCst), came + 1);
    }
    assert!(note_interrupts().is_none());
    hold(false);
    assert_eq!(current(), programs());
    sigaction(libc::SIGINT, &action(libc::SIG_DFL));
}

/// As drivers and ROS clients do: each calls the handler that was there before it.
mod library {
    use super::*;

    static BEFORE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
    static INFORMED: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
    pub(super) static RAN: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
    pub(super) static SENDER: AtomicI32 = AtomicI32::new(0);

    fn before(n: usize, signal: libc::c_int, info: *mut libc::siginfo_t, of: *mut libc::c_void) {
        RAN[n].fetch_add(1, Ordering::SeqCst);
        let handler = BEFORE[n].load(Ordering::SeqCst);
        // SAFETY: the address of the handler that was there before, called by its flags.
        unsafe {
            if INFORMED[n].load(Ordering::SeqCst) {
                std::mem::transmute::<usize, Informed>(handler)(signal, info, of);
            } else {
                std::mem::transmute::<usize, extern "C" fn(libc::c_int)>(handler)(signal);
            }
            *errno() = 5;
        }
    }

    extern "C" fn plain(signal: libc::c_int) {
        before(0, signal, std::ptr::null_mut(), std::ptr::null_mut());
    }

    extern "C" fn informed(signal: libc::c_int, info: *mut libc::siginfo_t, of: *mut libc::c_void) {
        // SAFETY: the system's, or handed on.
        SENDER.store(unsafe { (*info).si_pid() }, Ordering::SeqCst);
        before(1, signal, info, of);
    }

    /// 0 is a plain one, 1 one with extended information.
    pub(super) fn install(n: usize) -> usize {
        let mut new = action(
            [
                plain as extern "C" fn(libc::c_int) as usize,
                informed as Informed as usize,
            ][n],
        );
        if n == 1 {
            new.sa_flags = libc::SA_SIGINFO;
        }
        let there = sigaction(libc::SIGINT, &new);
        INFORMED[n].store(there.sa_flags & libc::SA_SIGINFO != 0, Ordering::SeqCst);
        BEFORE[n].store(there.sa_sigaction, Ordering::SeqCst);
        new.sa_sigaction
    }
}

#[test]
fn the_note_lies_over_every_handler_and_each_runs_once() {
    use library::{RAN, SENDER, install};
    // What lies on SIGINT before the loop, and what is put there while it drives: 0 and 1 are the
    // library's, 2 is the program's language's, which calls nobody.
    let orders: [(&[usize], &[usize]); 8] = [
        (&[], &[0]),
        (&[], &[1]),
        (&[0], &[]),
        (&[1], &[]),
        (&[], &[0, 1]),
        (&[1], &[2]),
        (&[1], &[2, 0]),
        (&[], &[1, 2]),
    ];
    for (first, later) in orders {
        let ended = ended_by(|| {
            install_programs();
            without_a_watcher();
            let mut calls = [0, 0];
            let mut put = |n: &usize| match n {
                2 => {
                    install_programs();
                    calls = [0, 0];
                }
                n => {
                    install(*n);
                    calls[*n] = 1;
                }
            };
            first.iter().for_each(&mut put);
            hold(true);
            assert!(note_interrupts().is_none());
            for n in later {
                put(n);
                assert!(note_interrupts().is_none());
                assert!(is_note(current()));
            }
            let ran = || [&RAN[0], &RAN[1], &PROGRAMS].map(|ran| ran.swap(0, Ordering::SeqCst));
            for _ in 0..2 {
                raise(libc::SIGINT);
                assert_eq!(ran(), [calls[0], calls[1], 1], "{first:?} {later:?}");
                assert!(note_interrupts().is_some());
            }
            if calls[1] == 1 {
                // SAFETY: a plain libc call.
                assert_eq!(SENDER.load(Ordering::SeqCst), unsafe { libc::getpid() });
            }
            hold(false);
            assert!(!is_note(current()));
            raise(libc::SIGINT);
            assert_eq!(ran(), [calls[0], calls[1], 1], "over: {first:?} {later:?}");
        });
        assert_eq!(ended, None, "{first:?} {later:?}");
    }
}

#[test]
fn a_call_of_the_note_that_begins_as_another_takes_its_place_hands_on() {
    let ended = ended_by(|| {
        install_programs();
        without_a_watcher();
        hold(true);
        assert!(note_interrupts().is_none());
        let begun = |place: libc::sighandler_t| {
            // SAFETY: the note's function, which the system had begun to call.
            unsafe { std::mem::transmute::<usize, extern "C" fn(libc::c_int)>(place)(libc::SIGINT) }
        };
        let place = current();
        // As the language's `signal` does, before the note is put back.
        install_programs();
        begun(place);
        assert_eq!(PROGRAMS.load(Ordering::SeqCst), 1);
        assert!(note_interrupts().is_some());
        hold(false);
        assert_eq!(current(), programs());
        begun(place);
        assert_eq!(PROGRAMS.load(Ordering::SeqCst), 2);
    });
    assert_eq!(ended, None);
}

#[test]
fn a_library_that_puts_back_the_place_it_found_is_not_called_any_more() {
    let ended = ended_by(|| {
        install_programs();
        without_a_watcher();
        // Over the note, and over ours while a run is there.
        for runs in [false, true] {
            let noted = super::super::note_for_a_run();
            note_interrupts();
            let run =
                runs.then(|| super::super::enter_robot(Default::default(), Default::default()));
            let there = sigaction(libc::SIGINT, std::ptr::null());
            library::install(0);
            note_interrupts();
            sigaction(libc::SIGINT, &there);
            raise(libc::SIGINT);
            act();
            drop(run);
            until_the_program_had(1);
            assert_eq!(library::RAN[0].load(Ordering::SeqCst), 0);
            drop(noted);
            assert_eq!(current(), programs());
            PROGRAMS.store(0, Ordering::SeqCst);
        }
    });
    assert_eq!(ended, None);
}

#[test]
fn a_serve_that_waits_for_an_interrupt_and_the_loops_guard_both_hear_of_it() {
    install_programs();
    without_a_watcher();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("runtime");
    hold(true);
    for guard_first in [false, true] {
        let heard = runtime.block_on(async {
            // One from before is not its own.
            assert!(note_interrupts().is_none());
            raise(libc::SIGINT);
            let mut serve = std::pin::pin!(super::super::interrupted());
            assert!(note_interrupts().is_some());
            assert!(futures::poll!(serve.as_mut()).is_pending());
            raise(libc::SIGINT);
            let before = guard_first.then(note_interrupts).flatten();
            serve.await;
            before.or_else(note_interrupts)
        });
        assert!(heard.is_some());
    }
    hold(false);
    assert_eq!(current(), programs());
    sigaction(libc::SIGINT, &action(libc::SIG_DFL));
}

#[test]
fn a_second_serve_takes_an_interrupt_with_the_default_action_too() {
    use super::super::{enter_with, interrupts_by_default};
    without_a_watcher();
    let serves = [(); 2].map(|()| {
        assert!(interrupts_by_default());
        let trigger = crate::lifecycle::ShutdownTrigger::new();
        (enter_with(trigger.clone(), true), trigger)
    });
    raise(libc::SIGINT);
    act();
    assert!(
        serves
            .iter()
            .all(|(_, trigger)| trigger.reason().as_deref() == Some("sigint"))
    );
    drop(serves);
    assert_eq!(current(), libc::SIG_DFL);
    install_programs();
    assert!(!interrupts_by_default());
    sigaction(libc::SIGINT, &action(libc::SIG_DFL));
}

#[test]
fn a_run_beside_a_library_sends_its_interrupt_on_once_and_as_of_when_it_came() {
    let ended = ended_by(|| {
        install_programs();
        without_a_watcher();
        for n in [0, 1] {
            // The run's own handler lies over the note, and the library's over that.
            let noted = super::super::note_for_a_run();
            note_interrupts();
            let run = super::super::enter_robot(Default::default(), Default::default());
            library::install(n);
            assert!(note_interrupts().is_none());
            raise(libc::SIGINT);
            assert_eq!(PROGRAMS.load(Ordering::SeqCst), 0);
            assert!(note_interrupts().is_some());
            act();
            let ended = now_ns();
            drop(run);
            until_the_program_had(1);
            assert!(LAST_AT.load(Ordering::SeqCst) < ended);
            drop(noted);
            raise(libc::SIGINT);
            until_the_program_had(2);
            PROGRAMS.store(0, Ordering::SeqCst);
        }
    });
    assert_eq!(ended, None);
}

#[test]
fn an_interrupt_after_one_that_was_sent_on_to_the_program_alone_has_its_own_time() {
    let ended = ended_by(|| {
        install_programs();
        without_a_watcher();
        for run_again in [false, true] {
            let run = super::super::enter_robot(Default::default(), Default::default());
            raise(libc::SIGINT);
            act();
            // Nothing is there that would note it.
            drop(run);
            until_the_program_had(1);
            assert_ne!(SENT_ON.load(Ordering::SeqCst), 0);
            let began = now_ns();
            if run_again {
                let run = super::super::enter_robot(Default::default(), Default::default());
                SENT_AT.store(0, Ordering::SeqCst);
                raise(libc::SIGINT);
                assert!(HEARD_AT.load(Ordering::SeqCst) > began);
                act();
                drop(run);
                until_the_program_had(2);
            } else {
                hold(true);
                note_interrupts();
                raise(libc::SIGINT);
                assert!(LAST_AT.load(Ordering::SeqCst) > began);
                hold(false);
            }
            PROGRAMS.store(0, Ordering::SeqCst);
        }
    });
    assert_eq!(ended, None);
}

#[test]
fn a_run_that_is_set_up_beside_another_hears_of_the_interrupt_that_ends_that_one() {
    let ended = ended_by(|| {
        install_programs();
        without_a_watcher();
        let first = super::super::enter_robot(Default::default(), Default::default());
        // Ours lies over it, so there is nothing to note it yet.
        let second = super::super::note_for_a_run();
        assert!(note_interrupts().is_none());
        assert_eq!(current(), ours());
        let began = now_ns();
        raise(libc::SIGINT);
        act();
        drop(first);
        until_the_program_had(1);
        assert!(note_interrupts().is_some());
        assert!(LAST_AT.load(Ordering::SeqCst) > began);
        drop(second);
        assert_eq!(current(), programs());
    });
    assert_eq!(ended, None);
}

#[test]
fn a_note_that_a_library_lies_over_stays_and_hands_on() {
    let ended = ended_by(|| {
        install_programs();
        without_a_watcher();
        hold(true);
        assert!(note_interrupts().is_none());
        let theirs = library::install(1);
        hold(false);
        assert_eq!(current(), theirs);
        for came in 1..3 {
            raise(libc::SIGINT);
            let ran = [&library::RAN[1], &PROGRAMS].map(|ran| ran.load(Ordering::SeqCst));
            assert_eq!(ran, [came, came]);
        }
    });
    assert_eq!(ended, None);
}

#[test]
fn an_ignored_interrupt_stays_ignored_and_one_with_the_default_action_is_the_loops() {
    let ended = ended_by(|| {
        without_a_watcher();
        for (handler, takes) in [(libc::SIG_IGN, None), (libc::SIG_DFL, Some(libc::SIGINT))] {
            sigaction(libc::SIGINT, &action(handler));
            hold(true);
            assert!(note_interrupts().is_none());
            raise(libc::SIGINT);
            assert!(note_interrupts().is_none());
            assert_eq!(taken(), takes);
            end_at_next();
        }
        raise(libc::SIGINT);
    });
    assert_eq!(ended, Some(libc::SIGINT), "the second one ends it at once");
}

#[test]
fn a_new_handler_of_the_language_leaves_that_of_a_library_and_the_note_in_place() {
    let ended = ended_by(|| {
        install_programs();
        without_a_watcher();
        library::install(1);
        for held in [false, true] {
            hold(held);
            note_interrupts();
            let there = current();
            keep_the_native(|| {
                install_programs();
                raise(libc::SIGINT);
            });
            assert_eq!(current(), there);
            raise(libc::SIGINT);
            let ran = [&library::RAN[1], &PROGRAMS].map(|ran| ran.swap(0, Ordering::SeqCst));
            assert_eq!(ran, [1, 2]);
        }
        // Over ours it goes, for a block of the main thread's own.
        hold(true);
        take_for_loops(libc::SIGINT);
        assert_eq!(current(), ours());
        keep_the_native(install_programs);
        assert!(is_note(current()));
        // Where the program had none, the language's stays.
        hold(false);
        sigaction(libc::SIGINT, &action(libc::SIG_DFL));
        keep_the_native(install_programs);
        assert_eq!(current(), programs());
    });
    assert_eq!(ended, None);
}

#[test]
fn the_note_keeps_errno_and_ends_a_circle_for_each_thread_by_itself() {
    let ended = ended_by(|| {
        install_programs();
        without_a_watcher();
        hold(true);
        assert!(note_interrupts().is_none());
        library::install(0);
        assert!(note_interrupts().is_none());
        std::thread::scope(|threads| {
            for _ in 0..4 {
                threads.spawn(|| {
                    for _ in 0..200 {
                        // SAFETY: this thread's own `errno`.
                        unsafe { *errno() = 77 };
                        note::<1>(libc::SIGINT);
                        assert_eq!(unsafe { *errno() }, 77);
                    }
                });
            }
        });
        let ran = [&library::RAN[0], &PROGRAMS].map(|ran| ran.load(Ordering::SeqCst));
        assert_eq!(ran, [800, 800]);
    });
    assert_eq!(ended, None);
}

#[test]
fn a_library_that_asks_who_sent_it_is_told_the_signal_where_nobody_knows() {
    use library::{RAN, SENDER, install};
    // A second library over ours beside a run that ends, and one that puts its own there twice.
    for (beside_a_run, still_noted) in [(true, true), (true, false), (false, true)] {
        let ended = ended_by(|| {
            install_programs();
            without_a_watcher();
            install(1);
            let noted = super::super::note_for_a_run();
            note_interrupts();
            if beside_a_run {
                let run = super::super::enter_robot(Default::default(), Default::default());
                install(0);
                drop(run);
            } else {
                install(0);
                note_interrupts();
                install(0);
            }
            note_interrupts();
            let _noted = still_noted.then_some(noted);
            for _ in 0..2 {
                raise(libc::SIGINT);
                let ran = [&RAN[0], &RAN[1], &PROGRAMS].map(|ran| ran.swap(0, Ordering::SeqCst));
                assert_eq!(ran, [1, 1, 1]);
                assert_eq!(SENDER.load(Ordering::SeqCst), 0);
                assert_eq!(note_interrupts().is_some(), still_noted);
            }
        });
        assert_eq!(ended, None, "{beside_a_run} {still_noted}");
    }
}

#[test]
fn a_handler_that_never_came_back_hides_no_later_interrupt() {
    let ended = ended_by(|| {
        install_programs();
        without_a_watcher();
        hold(true);
        note_interrupts();
        // SAFETY: a plain libc call.
        let me = unsafe { libc::pthread_self() } as usize;
        // As `siglongjmp` out of the handler below leaves it.
        INSIDE[0].0.store(me, Ordering::SeqCst);
        INSIDE[0].1.store(usize::MAX, Ordering::SeqCst);
        INSIDE[0].2.store(now_ns() - ROUND_NS - 1, Ordering::SeqCst);
        for n in 1..=2 {
            raise(libc::SIGINT);
            assert_eq!(PROGRAMS.load(Ordering::SeqCst), n);
            assert!(note_interrupts().is_some());
            assert_eq!(INSIDE[0].0.load(Ordering::SeqCst), 0);
        }
    });
    assert_eq!(ended, None);
}

#[test]
fn a_call_of_ours_that_counts_only_after_the_run_is_noted_with_its_own_time() {
    let ended = ended_by(|| {
        install_programs();
        without_a_watcher();
        let first = super::super::enter_robot(Default::default(), Default::default());
        raise(libc::SIGINT);
        act();
        drop(first);
        until_the_program_had(1);
        let _noted = super::super::note_for_a_run();
        note_interrupts();
        let second = super::super::enter_robot(Default::default(), Default::default());
        let began = now_ns();
        drop(second);
        // The system had begun to call it before the run ended.
        on_signal(libc::SIGINT);
        until_the_program_had(2);
        assert!(LAST_AT.load(Ordering::SeqCst) > began);
    });
    assert_eq!(ended, None);
}
