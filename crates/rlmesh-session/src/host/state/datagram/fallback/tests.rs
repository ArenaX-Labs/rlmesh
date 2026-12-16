use super::*;

const SECOND: i64 = 1_000_000_000;
const DOWN_BROKEN: &str = "its chunks sent over UDP reach the board no more";
const UP_BROKEN: &str = "its samples sent over UDP reach the host no more";

fn ns(d: Duration) -> i64 {
    nanos(d)
}

fn host(sent: u64, probes: u64, samples: u64) -> PathCounts {
    PathCounts {
        sent,
        probes,
        samples,
    }
}

fn board(sent: u64, received: u64) -> DatagramStats {
    DatagramStats {
        active: true,
        sent,
        received,
        ..DatagramStats::default()
    }
}

fn seen(host: PathCounts, board: DatagramStats) -> Seen {
    Seen {
        active: true,
        healthy: true,
        host,
        board: Some(board),
        probe_age: None,
    }
}

fn probing(age: Duration) -> Seen {
    Seen {
        active: false,
        healthy: true,
        host: PathCounts::default(),
        board: Some(board(0, 0)),
        probe_age: Some(age),
    }
}

fn on_path(now_ns: i64) -> Fallback {
    let mut fallback = Fallback::new(now_ns);
    fallback.routed(now_ns, PathCounts::default(), Some(board(0, 0)), true);
    fallback
}

fn fell(verdict: Verdict) -> Fall {
    match verdict {
        Verdict::FallBack(fall) => fall,
        other => panic!("expected a fallback, got {other:?}"),
    }
}

fn board_gives_up(fallback: &mut Fallback, fallbacks: u32, now_ns: i64) -> Fall {
    let mut seen = seen(PathCounts::default(), board(0, 0));
    seen.board = seen.board.map(|b| DatagramStats { fallbacks, ..b });
    fell(fallback.judge(&seen, false, now_ns))
}

#[test]
fn chunks_unanswered_for_enough_sends_and_enough_silence_break_the_path() {
    let deadline = ns(BROKEN_AFTER);
    let mut fallback = on_path(0);
    let sent = seen(host(BROKEN_SENT, 0, 0), board(0, 0));
    assert_eq!(fallback.judge(&sent, false, deadline - 1), Verdict::Stay);
    let fall = fell(fallback.judge(&sent, false, deadline));
    assert_eq!(fall.why, DOWN_BROKEN);
    assert!(!fall.by_board);
    assert_eq!(fall.retry, RETRY_FIRST);
}

#[test]
fn too_few_unanswered_sends_never_break_the_path() {
    let mut fallback = on_path(0);
    let sent = seen(host(BROKEN_SENT - 1, 0, 0), board(0, 0));
    assert_eq!(
        fallback.judge(&sent, false, ns(BROKEN_AFTER)),
        Verdict::Stay
    );
    assert_eq!(
        fallback.judge(&sent, false, ns(BROKEN_AFTER) * 10),
        Verdict::Stay
    );
}

#[test]
fn samples_unanswered_for_enough_sends_and_enough_silence_break_the_path() {
    let deadline = ns(BROKEN_AFTER);
    let mut fallback = on_path(0);
    let sent = seen(host(0, 0, 0), board(BROKEN_SENT, 0));
    assert_eq!(fallback.judge(&sent, false, deadline - 1), Verdict::Stay);
    assert_eq!(fell(fallback.judge(&sent, false, deadline)).why, UP_BROKEN);
}

#[test]
fn an_answered_send_starts_the_silence_over() {
    let mut fallback = on_path(0);
    assert_eq!(
        fallback.judge(&seen(host(3, 0, 0), board(0, 1)), false, SECOND),
        Verdict::Stay
    );
    let later = seen(host(3 + BROKEN_SENT, 0, 0), board(0, 1));
    assert_eq!(
        fallback.judge(&later, false, SECOND + ns(BROKEN_AFTER) - 1),
        Verdict::Stay
    );
    assert_eq!(
        fell(fallback.judge(&later, false, SECOND + ns(BROKEN_AFTER))).why,
        DOWN_BROKEN
    );
}

#[test]
fn a_counter_that_went_back_starts_the_silence_over() {
    let mut fallback = Fallback::new(0);
    fallback.routed(0, PathCounts::default(), Some(board(10, 0)), true);
    assert_eq!(
        fallback.judge(&seen(host(0, 0, 0), board(2, 0)), false, SECOND),
        Verdict::Stay
    );
    let later = seen(host(0, 0, 0), board(2 + BROKEN_SENT, 0));
    assert_eq!(
        fallback.judge(&later, false, SECOND + ns(BROKEN_AFTER) - 1),
        Verdict::Stay
    );
    assert_eq!(
        fell(fallback.judge(&later, false, SECOND + ns(BROKEN_AFTER))).why,
        UP_BROKEN
    );
}

#[test]
fn probes_are_not_unanswered_samples() {
    let late = ns(BROKEN_AFTER) * 5;
    let mut fallback = on_path(0);
    let probes_only = seen(host(0, 5, 0), board(5, 0));
    assert_eq!(fallback.judge(&probes_only, false, late), Verdict::Stay);
    let short = seen(host(0, 5, 0), board(5 + BROKEN_SENT - 1, 0));
    assert_eq!(fallback.judge(&short, false, late), Verdict::Stay);
    let broken = seen(host(0, 5, 0), board(5 + BROKEN_SENT, 0));
    assert_eq!(fell(fallback.judge(&broken, false, late)).why, UP_BROKEN);
}

#[test]
fn an_unhealthy_link_or_a_silent_board_marks_the_path_again() {
    let mut fallback = on_path(0);
    let sent = seen(host(10, 0, 0), board(0, 0));
    let unhealthy = Seen {
        healthy: false,
        ..sent
    };
    assert_eq!(fallback.judge(&unhealthy, false, 5 * SECOND), Verdict::Stay);
    let no_board = Seen {
        board: None,
        ..sent
    };
    assert_eq!(fallback.judge(&no_board, false, 6 * SECOND), Verdict::Stay);
    let resent = seen(host(10 + BROKEN_SENT, 0, 0), board(0, 0));
    let deadline = 6 * SECOND + ns(BROKEN_AFTER);
    assert_eq!(fallback.judge(&resent, false, deadline - 1), Verdict::Stay);
    assert_eq!(
        fell(fallback.judge(&resent, false, deadline)).why,
        DOWN_BROKEN
    );
}

#[test]
fn a_strict_session_never_falls_back() {
    let mut fallback = on_path(0);
    let sent = seen(host(BROKEN_SENT, 0, 0), board(0, 0));
    let deadline = ns(BROKEN_AFTER);
    assert_eq!(
        fallback.judge(&sent, true, deadline),
        Verdict::Strict(DOWN_BROKEN)
    );
    assert_eq!(fallback.judge(&sent, true, deadline * 5), Verdict::Stay);
    let resent = seen(host(2 * BROKEN_SENT, 0, 0), board(0, 0));
    assert_eq!(
        fallback.judge(&resent, true, deadline * 2 - 1),
        Verdict::Stay
    );
    assert_eq!(
        fallback.judge(&resent, true, deadline * 2),
        Verdict::Strict(DOWN_BROKEN)
    );
    let time = fallback.time(deadline * 2);
    assert_eq!((time.fallbacks, time.session), (0, Duration::ZERO));
}

#[test]
fn the_board_giving_the_path_up_moves_it_back_at_once() {
    let mut fallback = on_path(0);
    let fall = board_gives_up(&mut fallback, 1, 1);
    assert_eq!(fall.why, "the board gave it up");
    assert!(fall.by_board);
    let again = seen(PathCounts::default(), board(0, 0));
    let again = Seen {
        board: again.board.map(|b| DatagramStats { fallbacks: 1, ..b }),
        ..again
    };
    assert_eq!(fallback.judge(&again, false, 2), Verdict::Stay);
}

#[test]
fn the_path_is_tried_again_only_when_healthy_probed_and_due() {
    let mut fallback = on_path(0);
    let fallen_at = 2 * SECOND;
    let fall = board_gives_up(&mut fallback, 1, fallen_at);
    let due = fallen_at + ns(fall.retry);
    let fresh = probing(Duration::from_secs(1));
    assert_eq!(fallback.judge(&fresh, false, due - 1), Verdict::Stay);
    let unhealthy = Seen {
        healthy: false,
        ..fresh
    };
    assert_eq!(fallback.judge(&unhealthy, false, due), Verdict::Stay);
    let never = Seen {
        probe_age: None,
        ..fresh
    };
    assert_eq!(fallback.judge(&never, false, due), Verdict::Stay);
    let stale = probing(PROBING + Duration::from_nanos(1));
    assert_eq!(fallback.judge(&stale, false, due), Verdict::Stay);
    let Verdict::Return(time) = fallback.judge(&probing(PROBING), false, due) else {
        panic!("expected a return");
    };
    assert_eq!((time.fallbacks, time.returns), (1, 1));
    assert_eq!(fallback.judge(&fresh, false, due + SECOND), Verdict::Stay);
}

#[test]
fn the_retry_doubles_up_to_its_cap_and_resets_after_a_stable_spell() {
    let mut fallback = on_path(0);
    let mut now = 0;
    let mut retries = Vec::new();
    for fallbacks in 1..=7 {
        now += SECOND;
        let fall = board_gives_up(&mut fallback, fallbacks, now);
        retries.push(fall.retry.as_secs());
        now += ns(fall.retry);
        assert!(matches!(
            fallback.judge(&probing(Duration::ZERO), false, now),
            Verdict::Return(_)
        ));
    }
    assert_eq!(retries, [5, 10, 20, 40, 80, 120, 120]);

    let quiet = seen(PathCounts::default(), board(0, 0));
    let back = now;
    assert_eq!(
        fallback.judge(&quiet, false, back + ns(STABLE) - 1),
        Verdict::Stay
    );
    assert_eq!(
        board_gives_up(&mut fallback, 8, back + ns(STABLE) - 1).retry,
        RETRY_MAX
    );
    now = back + ns(STABLE) - 1 + ns(RETRY_MAX);
    assert!(matches!(
        fallback.judge(&probing(Duration::ZERO), false, now),
        Verdict::Return(_)
    ));
    assert_eq!(
        fallback.judge(&quiet, false, now + ns(STABLE)),
        Verdict::Stay
    );
    assert_eq!(
        board_gives_up(&mut fallback, 9, now + ns(STABLE)).retry,
        RETRY_FIRST
    );
}

#[test]
fn time_on_each_path_adds_up_across_switches() {
    let mut fallback = Fallback::new(0);
    fallback.routed(SECOND, PathCounts::default(), None, false);
    assert_eq!(fallback.time(SECOND).session, Duration::from_secs(1));
    fallback.routed(SECOND, PathCounts::default(), None, true);
    fallback.routed(2 * SECOND, PathCounts::default(), None, true);
    let fall = board_gives_up(&mut fallback, 1, 4 * SECOND);
    assert_eq!(
        fall.time,
        PathTime {
            datagram: Duration::from_secs(3),
            session: Duration::from_secs(1),
            fallbacks: 1,
            returns: 0,
        }
    );
    let Verdict::Return(time) = fallback.judge(&probing(Duration::ZERO), false, 10 * SECOND) else {
        panic!("expected a return");
    };
    assert_eq!(
        time,
        PathTime {
            datagram: Duration::from_secs(3),
            session: Duration::from_secs(7),
            fallbacks: 1,
            returns: 1,
        }
    );
    let time = fallback.time(12 * SECOND);
    assert_eq!(time.datagram, Duration::from_secs(5));
    assert_eq!(time.datagram + time.session, Duration::from_secs(12));
}
