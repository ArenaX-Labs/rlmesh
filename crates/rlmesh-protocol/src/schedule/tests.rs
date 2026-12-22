use super::*;

const MS: i64 = 1_000_000;

#[test]
fn slots_falling_while_busy_are_skipped_never_replayed() {
    let mut s = StartSchedule::new(100.0);
    assert_eq!(s.next_start(0), 0);
    s.start(0);
    assert_eq!(s.pending(20 * MS), Some(Duration::from_millis(20)));
    assert!(s.finish(35 * MS).is_none());
    assert_eq!(s.stats().skipped(SkipReason::Busy), 3);
    assert_eq!(s.next_start(35 * MS), 40 * MS, "the next slot ahead");
    s.start(40 * MS);
    s.finish(41 * MS);
    assert_eq!(s.next_start(41 * MS), 50 * MS);
    assert_eq!(s.stats().skipped(SkipReason::Busy), 3);
    assert_eq!((s.stats().starts, s.stats().completions), (2, 2));
    assert_eq!(s.stats().latency_max, Some(Duration::from_millis(35)));
    s.shadowed();
    s.shadowed();
    assert_eq!(s.stats().shadow_predictions, 2);
}

#[test]
fn drift_is_judged_from_one_window_after_the_first_start() {
    let mut s = StartSchedule::new(10.0);
    let mut now = s.next_start(0);
    s.start(now);
    assert!(s.finish(MS).is_none());
    now = s.next_start(MS);
    while now < 1_000 * MS {
        assert!(s.skip(now, SkipReason::Decode).is_none(), "at {now}");
        now = s.next_start(now);
    }
    assert!(matches!(
        s.skip(now, SkipReason::Decode),
        Some(RunEvent::RateDrift {
            drifting: true,
            cause: "decode",
            ..
        })
    ));
}

#[test]
fn skipped_slots_keep_their_reason_and_a_late_start_counts_busy() {
    let mut s = StartSchedule::new(100.0);
    s.start(0);
    s.finish(0);
    s.skip(MS, SkipReason::Waiting);
    assert_eq!(s.next_start(MS), 10 * MS);
    s.skip(10 * MS, SkipReason::NoLease);
    s.start(45 * MS);
    s.finish(46 * MS);
    let stats = s.stats();
    assert_eq!(stats.skipped(SkipReason::Waiting), 1);
    assert_eq!(stats.skipped(SkipReason::NoLease), 1);
    assert_eq!(stats.skipped(SkipReason::Busy), 2);
    assert_eq!(s.next_start(46 * MS), 50 * MS);
}

#[test]
fn the_first_start_waits_for_no_slot_and_begins_the_grid() {
    let mut s = StartSchedule::new(1.0);
    assert_eq!(s.next_start(0), 0);
    let mut now = 0;
    while now < 1_230 * MS {
        s.skip(now, SkipReason::Waiting);
        now = s.next_start(now);
    }
    assert_eq!(now, 1_230 * MS, "tried again every 10 ms");
    assert_eq!(s.stats().skipped(SkipReason::Waiting), 2, "once per period");
    s.start(now);
    s.finish(now + MS);
    assert_eq!(s.next_start(now + MS), 2_230 * MS);
    assert_eq!(s.stats().skipped(SkipReason::Busy), 0);
}

#[test]
fn a_slow_model_drifts_once_then_recovers_once() {
    let mut s = StartSchedule::new(20.0);
    let mut events = Vec::new();
    let mut now = s.next_start(0);
    while now < 2_000 * MS {
        s.start(now);
        events.extend(s.finish(now + 5 * MS));
        now = s.next_start(now + 5 * MS);
    }
    assert!(events.is_empty(), "{events:?}");
    while now < 5_000 * MS {
        s.start(now);
        events.extend(s.finish(now + 80 * MS));
        now = s.next_start(now + 80 * MS);
    }
    while now < 8_000 * MS {
        s.start(now);
        events.extend(s.finish(now + 5 * MS));
        now = s.next_start(now + 5 * MS);
    }
    let drift: Vec<(bool, &str)> = events
        .iter()
        .map(|e| match e {
            RunEvent::RateDrift {
                drifting, cause, ..
            } => (*drifting, *cause),
            RunEvent::InferencePending { .. } => (false, "pending"),
            RunEvent::RobotHeld { .. }
            | RunEvent::ClockRefused { .. }
            | RunEvent::WaitingToArm { .. }
            | RunEvent::Shadowing { .. }
            | RunEvent::Commanding { .. }
            | RunEvent::InputLost { .. }
            | RunEvent::Parked { .. }
            | RunEvent::HandedBack { .. }
            | RunEvent::Rebound { .. } => (false, "other"),
        })
        .collect();
    assert_eq!(drift.len(), 2, "one event per transition: {events:?}");
    assert_eq!(drift[0], (true, "busy"));
    assert!(!drift[1].0);
    assert!(!s.stats().drifting);
}

#[test]
fn silent_intervals_count_and_warming_is_not_drift() {
    let mut s = StartSchedule::new(10.0);
    let mut now = s.next_start(0);
    while now < 3_000 * MS {
        assert!(s.skip(now, SkipReason::Waiting).is_none());
        now = s.next_start(now);
    }
    while now < 5_000 * MS {
        s.start(now);
        assert!(s.finish(now + MS).is_none());
        now = s.next_start(now + MS);
    }
    let mut events = Vec::new();
    while now < 7_000 * MS {
        events.extend(s.skip(now, SkipReason::StaleInput));
        now = s.next_start(now);
    }
    assert!(matches!(
        events.as_slice(),
        [RunEvent::RateDrift {
            drifting: true,
            cause: "stale_input",
            ..
        }]
    ));
}

fn ages(
    offset: i64,
    publish_phase: i64,
    jitter: impl Fn(i64) -> i64,
    from: i64,
) -> impl Iterator<Item = i64> {
    (from..).map(move |k| {
        let start = k * 10 * MS + offset;
        let mut j = (start - publish_phase).div_euclid(10 * MS) + 1;
        while j * 10 * MS + publish_phase + jitter(j) > start {
            j -= 1;
        }
        start - (j * 10 * MS + publish_phase + jitter(j))
    })
}

#[test]
fn a_start_just_before_each_sample_moves_to_just_after_it() {
    let mut align = PhaseAlign::new(0, 10 * MS);
    for age in ages(0, 400_000, |_| 0, 1).take(PhaseAlign::FIRST) {
        assert_eq!(age, 9_600_000);
        align.record(age);
    }
    let change = align.update();
    assert_eq!(change, 1_400_000, "later, the short way");
    for age in ages(align.offset_ns, 400_000, |_| 0, 100).take(PhaseAlign::WINDOW) {
        assert_eq!(age, MS, "one margin old");
        align.record(age);
    }
    assert_eq!(align.update(), 0, "aligned: nothing to correct");
}

#[test]
fn jitter_is_ignored_and_slow_drift_is_followed() {
    let mut align = PhaseAlign::new(0, 10 * MS);
    let jitter = |j: i64| if j % 2 == 0 { 500_000 } else { -500_000 };
    for age in ages(0, 3 * MS, jitter, 1).take(PhaseAlign::WINDOW) {
        align.record(age);
    }
    align.update();
    let mut worst = 0;
    for round in 0..50 {
        let phase = 3 * MS + round * 20_000;
        let from = 1000 + round * 100;
        for age in ages(align.offset_ns, phase, jitter, from).take(PhaseAlign::WINDOW) {
            worst = worst.max(age);
            align.record(age);
        }
        align.update();
    }
    assert!(worst < 3 * MS, "ages stay near the margin, worst {worst}");
}

#[test]
fn a_correction_inside_the_deadband_is_ignored() {
    for (age, change) in [(950_001, 0), (950_000, 50_000)] {
        let mut align = PhaseAlign::new(0, 10 * MS);
        for _ in 0..PhaseAlign::FIRST {
            align.record(age);
        }
        assert_eq!(align.update(), change, "{age}");
        assert_eq!(align.offset_ns, change, "{age}");
    }
}

#[test]
fn nothing_moves_before_a_window_is_full() {
    let mut align = PhaseAlign::new(0, 10 * MS);
    for _ in 0..PhaseAlign::FIRST - 1 {
        align.record(9 * MS);
    }
    assert_eq!(align.update(), 0);
    assert_eq!(align.offset_ns, 0);
}

#[test]
fn a_far_phase_is_reached_by_starting_earlier() {
    let mut align = PhaseAlign::new(0, 10 * MS);
    for _ in 0..PhaseAlign::FIRST {
        align.record(4 * MS);
    }
    assert_eq!(align.update(), -3 * MS);
    let mut align = PhaseAlign::new(0, 10 * MS);
    for _ in 0..PhaseAlign::FIRST {
        align.record(7_500_000);
    }
    assert_eq!(align.update(), -5 * MS);
}

#[test]
fn a_publisher_that_jumps_later_is_followed_within_a_few_starts() {
    let mut align = PhaseAlign::new(0, 10 * MS);
    for age in ages(0, 8 * MS, |_| 0, 1).take(PhaseAlign::FIRST) {
        align.record(age);
    }
    assert_eq!(align.update(), -MS, "2 ms old: 1 ms earlier");
    let mut moved = 0;
    for (n, age) in ages(align.offset_ns, 10 * MS, |_| 0, 100)
        .take(PhaseAlign::LATE)
        .enumerate()
    {
        assert_eq!(age, 9 * MS);
        align.record(age);
        moved = align.update();
        if n + 1 < PhaseAlign::LATE {
            assert_eq!(moved, 0);
        }
    }
    assert_eq!(moved, 2 * MS, "later, in full, after a few starts");
    for age in ages(align.offset_ns, 10 * MS, |_| 0, 200).take(PhaseAlign::WINDOW) {
        assert_eq!(age, MS);
    }
}
