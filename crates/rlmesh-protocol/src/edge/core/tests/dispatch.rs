use super::*;

#[test]
fn a_chunk_without_dt_takes_the_bindings_action_grid() {
    let mut f = Fixture::new();
    let cmd = f.ch("cmd");
    Fixture::run(
        &mut f.auth,
        "controller",
        Command::DeclareBinding {
            fingerprint: Fingerprint::from(7),
            revision: 2,
            table_json: "{}".into(),
            channels: vec![cmd],
            replan_hz: 0.0,
            contracts: Vec::new(),
            grids: vec![crate::wire::ActionGrid {
                channel: cmd,
                dt: Duration::from_millis(10),
                chunk: 0,
            }],
        },
    );
    let lease = f.grant("controller", 0);
    f.publish(0);
    let mut chunk = f.chunk("controller", &lease, 1, 0, 5);
    chunk.dt_ns = 0;
    f.accept(chunk, 0).expect("accept");
    let first = f.tick(9 * MS).action.expect("due");
    assert_eq!((first.index, first.dt_ns), (0, 10 * MS));
    assert_eq!(f.tick(10 * MS).action.expect("due").index, 1);

    Fixture::run(
        &mut f.auth,
        "controller",
        Command::DeclareBinding {
            fingerprint: Fingerprint::from(8),
            revision: 3,
            table_json: "{}".into(),
            channels: vec![cmd],
            replan_hz: 0.0,
            contracts: Vec::new(),
            grids: Vec::new(),
        },
    );
    let lease = f.grant("controller", 11 * MS);
    f.publish(11 * MS);
    let mut chunk = f.chunk("controller", &lease, 1, 11 * MS, 5);
    chunk.dt_ns = 0;
    f.accept(chunk, 11 * MS).expect("accept");
    assert_eq!(f.tick(12 * MS).action.expect("due").dt_ns, MS);
}

#[test]
fn clock_conversion_never_extends_a_deadline_and_transit_is_checked() {
    let mut f = Fixture::new();
    let session_now = 1_000 * MS;
    let lease = f.grant("controller", session_now);
    f.mapping = Some((1_000 * MS, 2 * MS as u64));
    f.publish(session_now);
    let mut chunk = f.chunk("controller", &lease, 1, session_now, 100);
    chunk.valid_until_ns = session_now + 30 * MS;
    chunk.publish_ns = 0;
    f.accept(chunk, 0).expect("accept");
    assert_eq!(f.tick(25 * MS).mode, EdgeMode::Driving);
    let tick = f.tick(27 * MS);
    assert_eq!(
        tick.mode,
        EdgeMode::Hold,
        "void after the conservative deadline"
    );

    let mut stale = f.chunk("controller", &lease, 2, session_now, 10);
    stale.publish_ns = -197 * MS;
    assert_eq!(
        f.accept(stale, 0),
        Err(Rejection::TooOld),
        "197 + 2 + 2 > 200"
    );
    let mut fresh = f.chunk("controller", &lease, 3, session_now, 10);
    fresh.publish_ns = -195 * MS;
    f.accept(fresh, 0).expect("195 + 4 <= 200");

    assert_eq!(
        f.accept(f.chunk("controller", &lease, 4, session_now, 10), 99 * MS),
        Err(Rejection::LeaseExpired)
    );

    let mut f = Fixture::new();
    let lease = f.grant("controller", 0);
    f.mapping = Some((0, 51 * MS as u64));
    f.publish(0);
    assert_eq!(
        f.accept(f.chunk("controller", &lease, 1, 0, 10), 0),
        Err(Rejection::ClockUncertain)
    );
    f.mapping = None;
    f.publish(0);
    assert_eq!(
        f.accept(f.chunk("controller", &lease, 2, 0, 10), 0),
        Err(Rejection::NoClockMapping)
    );
    assert_eq!(
        f.tick(0).mode,
        EdgeMode::Idle,
        "untimed and nothing applied"
    );
}

fn at_error(path: &str, error_ms: u64) -> (Fixture, Result<SpliceOutcome, Rejection>) {
    let mut f = Fixture::with(EdgeConfig::default(), true, &[path], None);
    let lease = f.grant_with("controller", path, &[], 0);
    f.mapping = Some((0, error_ms * MS as u64));
    f.publish(0);
    let chunk = f.chunk_for(path, "controller", &lease, 1, 0, 10, 0.0);
    let outcome = f.accept(chunk, 0);
    (f, outcome)
}

#[test]
fn a_chunk_is_judged_against_its_parts_clock_bound() {
    let (f, outcome) = at_error("cmd", 20);
    outcome.expect("20 ms under the default 50 ms");
    assert_eq!(f.edge.clock_refused(), None);

    let (f, outcome) = at_error("tight", 20);
    assert_eq!(outcome, Err(Rejection::ClockUncertain));
    let refused = f.edge.clock_refused().expect("explained");
    assert_eq!(
        (refused.error_ns, refused.bound_ns),
        (20 * MS as u64, 5 * MS as u64)
    );
    assert_eq!(f.edge.stats().clock_refused.as_ref(), Some(refused));
}

#[test]
fn a_group_takes_its_strictest_members_clock_bound() {
    let mut f = Fixture::with(
        EdgeConfig::default(),
        true,
        &["mixed", "mixed/strict"],
        None,
    );
    let lease = f.grant_with("controller", "mixed", &[], 0);
    f.mapping = Some((0, 20 * MS as u64));
    f.publish(0);
    let chunk = f.chunk_for("mixed", "controller", &lease, 1, 0, 10, 0.0);
    assert_eq!(f.accept(chunk, 0), Err(Rejection::ClockUncertain));
    let snapshot = f.snapshot.as_ref().expect("published");
    let channel = lease.channel;
    assert_eq!(
        snapshot.clock_refusal(channel, &pid("controller")).as_ref(),
        f.edge.clock_refused(),
        "the authority state judges as the edge does"
    );
}

#[test]
fn a_passing_judgement_clears_the_refusal() {
    let (mut f, outcome) = at_error("tight", 20);
    assert_eq!(outcome, Err(Rejection::ClockUncertain));
    let lease = f.snapshot.as_ref().expect("published").leases[0].clone();
    f.mapping = Some((0, MS as u64));
    f.publish(0);
    let chunk = f.chunk_for("tight", "controller", &lease, 2, 0, 10, 0.0);
    f.accept(chunk, 0).expect("back within the bound");
    assert_eq!(f.edge.clock_refused(), None);
}

#[test]
fn a_chunks_life_is_shortened_by_both_clocks_error() {
    let mut f = Fixture::with(EdgeConfig::default(), true, &["short"], None);
    let lease = f.grant_with("controller", "short", &[], 0);
    f.mapping = Some((0, 5 * MS as u64));
    f.publish(0);
    let mut chunk = f.chunk_for("short", "controller", &lease, 1, 0, 60, 0.0);
    chunk.valid_until_ns = 90 * MS;
    f.accept(chunk, 0).expect("accept");
    assert_eq!(f.tick(29 * MS).mode, EdgeMode::Driving);
    assert_eq!(f.tick(31 * MS).mode, EdgeMode::Hold);

    let mut f = Fixture::new();
    let lease = f.grant("controller", 0);
    f.mapping = Some((0, 10 * MS as u64));
    f.publish(0);
    let mut chunk = f.chunk("controller", &lease, 1, 0, 100);
    chunk.valid_until_ns = 50 * MS;
    f.accept(chunk, 0).expect("accept");
    assert_eq!(f.tick(29 * MS).mode, EdgeMode::Driving);
    assert_eq!(f.tick(31 * MS).mode, EdgeMode::Hold, "50 − 10 − 10");

    let mut f = Fixture::new();
    let lease = f.grant("controller", 0);
    f.mapping = Some((0, 40 * MS as u64));
    f.publish(0);
    let mut chunk = f.chunk("controller", &lease, 1, 0, 10);
    chunk.publish_ns = -121 * MS;
    assert_eq!(f.accept(chunk, 0), Err(Rejection::TooOld));
}

#[test]
fn a_holder_lost_before_the_host_noticed_parks_its_part_unreported() {
    let mut f = Fixture::new();
    let lease = f.grant("controller", 0);
    f.publish(0);
    f.accept(f.chunk("controller", &lease, 1, 0, 5), 0)
        .expect("accept");
    let ticks: Vec<EdgeTick> = (0..20).map(|t| f.tick(t * MS)).collect();
    assert_eq!(ticks.last().map(|t| t.mode), Some(EdgeMode::Safe));
    f.auth.participant_lost(&pid("controller"), 25 * MS);
    f.publish(25 * MS);
    let tick = f.tick(26 * MS);
    assert_eq!(tick.mode, EdgeMode::Safe);
    assert_eq!(tick.safe_behavior.as_deref(), Some("brake"));
    assert!(ticks.iter().chain([&tick]).all(|t| t.report.is_none()));
    assert_eq!(f.edge.stats().safe_reports, 0);
    let next = f.grant("operator", 30 * MS);
    f.publish(30 * MS);
    f.accept(f.chunk("operator", &next, 1, 30 * MS, 5), 30 * MS)
        .expect("accept");
    assert_eq!(f.tick(31 * MS).mode, EdgeMode::Driving);
}

#[test]
fn a_holder_the_host_lost_first_parks_its_part_as_a_release() {
    let mut f = Fixture::new();
    let lease = f.grant("controller", 0);
    f.publish(0);
    f.accept(f.chunk("controller", &lease, 1, 0, 5), 0)
        .expect("accept");
    assert_eq!(f.tick(0).mode, EdgeMode::Driving);
    f.auth.participant_lost(&pid("controller"), MS);
    f.publish(MS);
    let ticks: Vec<EdgeTick> = (1..20).map(|t| f.tick(t * MS)).collect();
    let last = ticks.last().expect("ticks");
    assert_eq!(last.mode, EdgeMode::Safe);
    assert_eq!(last.safe_behavior.as_deref(), Some("brake"));
    assert!(ticks.iter().all(|t| t.report.is_none()));
    assert_eq!(f.auth.mode(), Mode::Armed);
}

#[test]
fn a_dry_queue_holds_then_goes_safe_and_estop_is_immediate() {
    let mut f = Fixture::new();
    let lease = f.grant("controller", 0);
    f.publish(0);
    f.accept(f.chunk("controller", &lease, 1, 0, 5), 0)
        .expect("accept");
    let ticks: Vec<EdgeTick> = (0..20).map(|t| f.tick(t * MS)).collect();
    let count = |m| ticks.iter().filter(|t| t.mode == m).count();
    assert_eq!(count(EdgeMode::Driving), 5);
    assert_eq!(count(EdgeMode::Hold), 10, "hold_max is 10 ms");
    assert_eq!(count(EdgeMode::Safe), 5);
    assert!(ticks.iter().all(|t| t.report.is_none()), "not judged yet");
    let epoch = f.auth.epoch();
    f.auth.heartbeat(&pid("controller"), epoch, 10 * MS);
    f.publish(16 * MS);
    assert!(f.tick(20 * MS).report.is_none(), "from before the fall");
    f.auth.heartbeat(&pid("controller"), epoch, 21 * MS);
    f.publish(21 * MS);
    assert_eq!(f.tick(22 * MS).report, Some((epoch, SafeCause::QueueDry)));
    assert_eq!(f.edge.stats().safe_reports, 1);
    assert!(f.tick(23 * MS).report.is_none(), "reported once");

    let mut f = Fixture::new();
    let lease = f.grant("controller", 0);
    f.publish(0);
    f.accept(f.chunk("controller", &lease, 1, 0, 50), 0)
        .expect("accept");
    assert_eq!(f.tick(0).mode, EdgeMode::Driving);
    Fixture::run(
        &mut f.auth,
        "operator",
        Command::Estop {
            reason: "test".into(),
            code: ReasonCode::EstopRemote,
            origin: None,
            at_ns: 0,
        },
    );
    f.publish(MS);
    let tick = f.tick(MS);
    assert_eq!(tick.mode, EdgeMode::Estop);
    assert_eq!(tick.safe_behavior.as_deref(), Some("brake"));
    assert_eq!(tick.applied[0].applied.reason, ReasonCode::EstopRemote);
    assert!(tick.report.is_none(), "the host already knows");
    assert_eq!(
        f.accept(f.chunk("controller", &lease, 2, MS, 50), MS),
        Err(Rejection::Estop)
    );

    let mut f = Fixture::new();
    let lease = f.grant("controller", 0);
    f.publish(0);
    f.accept(f.chunk("controller", &lease, 1, 0, 50), 0)
        .expect("accept");
    assert_eq!(f.tick(0).mode, EdgeMode::Driving);
    f.edge.set_local_estop(Some(ReasonCode::EstopLocal));
    assert_eq!(
        f.accept(f.chunk("controller", &lease, 2, MS, 50), MS),
        Err(Rejection::Estop)
    );
    let tick = f.tick(MS);
    assert_eq!(
        (tick.mode, tick.applied[0].applied.reason),
        (EdgeMode::Estop, ReasonCode::EstopLocal)
    );
    assert_eq!(f.edge.queue_depth(), 0);
    f.edge.set_local_estop(None);
    assert_eq!(f.tick(2 * MS).mode, EdgeMode::Idle);
}

#[test]
fn the_applied_stream_shows_what_was_dispatched_each_tick() {
    let mut f = Fixture::new();
    let lease = f.grant("controller", 0);
    f.publish(0);
    let applied_id = f
        .auth
        .part(f.ch("cmd"))
        .and_then(|p| p.applied_channel)
        .expect("applied");
    let tick = f.tick(0);
    assert_eq!(tick.applied.len(), 1);
    assert_eq!(tick.applied[0].stream, applied_id);
    assert_eq!(tick.applied[0].applied, Applied::absent(EdgeMode::Idle));
    f.accept(f.chunk_for("cmd", "controller", &lease, 7, MS, 2, 0.5), MS)
        .expect("accept");
    let tick = f.tick(2 * MS);
    let sample = &tick.applied[0];
    assert_eq!(
        sample.applied,
        Applied {
            mode: EdgeMode::Driving,
            present: true,
            lease_token: lease.token,
            chunk_seq: 7,
            action_index: 1,
            reason: ReasonCode::Unspecified,
            made_safe: None,
        }
    );
    assert_eq!(&sample.value[..4], &0.5_f32.to_le_bytes());
    let tick = f.tick(4 * MS);
    assert_eq!(tick.applied[0].applied.mode, EdgeMode::Hold);
    assert!(tick.applied[0].applied.present);
    let tick = f.tick(20 * MS);
    assert_eq!(
        tick.applied[0].applied,
        Applied {
            reason: ReasonCode::QueueDry,
            ..Applied::absent(EdgeMode::Safe)
        }
    );
    assert!(tick.applied[0].value.is_empty());
}

#[test]
fn limits_and_the_binary_snap_apply_before_queueing() {
    let mut f = Fixture::with(EdgeConfig::default(), true, &["grip"], None);
    let lease = f.grant_with("controller", "grip", &[], 0);
    f.publish(0);
    f.accept(f.chunk_for("grip", "controller", &lease, 1, 0, 2, 0.8), 0)
        .expect("accept");
    let tick = f.tick(0);
    assert_eq!(
        &tick.action.expect("due").value[..4],
        &1.0_f32.to_le_bytes()
    );
    assert_eq!(&tick.applied[0].value[..4], &1.0_f32.to_le_bytes());
    assert_eq!(f.edge.stats().clamped, 2);
}

#[test]
fn a_ticked_session_runs_the_edge_on_session_ticks() {
    let mut f = Fixture::with(EdgeConfig::default(), true, &["cmd"], Some(MS as u64));
    let lease = f.grant("controller", 0);
    f.mapping = None;
    f.publish(0);
    let mut chunk = f.chunk("controller", &lease, 1, 1_000 * MS, 5);
    chunk.publish_ns = -10_000 * MS;
    f.accept(chunk, 1_000 * MS).expect("accept");
    assert_eq!(f.tick(1_002 * MS).mode, EdgeMode::Driving);
}

fn latched_for_two_seconds() -> (Fixture, Lease) {
    let mut f = Fixture::with(EdgeConfig::default(), true, &["latched"], None);
    let lease = f.grant_with("controller", "latched", &[], 0);
    f.publish(0);
    f.accept(
        f.chunk_for("latched", "controller", &lease, 1, 0, 1, 0.5),
        0,
    )
    .expect("accept");
    assert_eq!(f.tick(0).mode, EdgeMode::Driving);
    for t in (50..=2_000).step_by(50) {
        let now = t * MS;
        let renewed = f.grant_with("controller", "latched", &[], now);
        assert_eq!(renewed.token, lease.token);
        f.publish(now);
        let tick = f.tick(now);
        assert_eq!(tick.mode, EdgeMode::Driving, "at {t} ms");
        assert!(tick.action.is_some() && tick.safe_behavior.is_none());
        assert!(tick.report.is_none(), "at {t} ms");
    }
    (f, lease)
}

#[test]
fn a_latched_part_is_still_driving_after_two_seconds_of_silence() {
    let (f, _) = latched_for_two_seconds();
    let stats = f.edge.stats();
    assert_eq!(stats.accepted, 1, "one chunk, two seconds ago");
    assert_eq!(stats.safe_reports, 0, "no QUEUE_DRY");
    assert_eq!(stats.mode(EdgeMode::Hold).ticks, 0);
}

#[test]
fn a_latched_part_goes_safe_when_its_lease_is_released() {
    let (mut f, lease) = latched_for_two_seconds();
    let channel = f.ch("latched");
    Fixture::run(
        &mut f.auth,
        "controller",
        Command::ReleaseLease {
            channels: vec![channel],
            token: lease.token,
            to: None,
        },
    );
    f.publish(2_001 * MS);
    assert_eq!(f.tick(2_001 * MS).mode, EdgeMode::Hold);
    let tick = f.tick(2_011 * MS);
    assert_eq!(tick.mode, EdgeMode::Safe);
    assert_eq!(tick.safe_behavior.as_deref(), Some("brake"));
    assert!(tick.report.is_none(), "a release is the host's own");
}

#[test]
fn a_latched_part_goes_safe_when_its_lease_lapses() {
    let (mut f, _) = latched_for_two_seconds();
    let tick = f.tick(2_000 * MS + GRACE + MS);
    assert_eq!(tick.mode, EdgeMode::Safe, "safe at once, no hold");
    assert_eq!(tick.safe_behavior.as_deref(), Some("brake"));
    assert!(
        tick.report.is_none(),
        "the report waits to learn whether the holder is alive"
    );
}

#[cfg(feature = "std")]
#[test]
fn a_chunk_the_heap_has_no_room_for_counts_its_actions_as_no_memory() {
    let mut f = Fixture::new();
    let lease = f.grant("controller", 0);
    f.publish(0);
    let n = 1000;
    let chunk = f.chunk("controller", &lease, 1, 0, n);
    let room = n as usize * core::mem::size_of::<Bytes>();
    let outcome = crate::testing::failing_from(room, || f.accept(chunk, 0)).expect("dropped");
    assert_eq!(
        outcome,
        SpliceOutcome {
            no_memory: u64::from(n),
            ..SpliceOutcome::default()
        }
    );
    assert!(f.tick(MS).action.is_none(), "nothing queued");
    let chunk = f.chunk("controller", &lease, 2, 0, n);
    let outcome = f.accept(chunk, 0).expect("accepted");
    assert_eq!(outcome.no_memory, 0);
    assert!(f.tick(MS).action.is_some());
}

#[test]
fn a_computer_that_was_suspended_makes_its_part_safe_until_the_robot_is_re_armed() {
    let mut f = Fixture::new();
    let lease = f.grant("controller", 0);
    f.publish(0);
    f.accept(f.chunk("controller", &lease, 1, 0, 5), 0).unwrap();
    assert_eq!(f.tick(0).mode, EdgeMode::Driving);
    f.edge.woke();
    let woken = f.tick(MS);
    assert!(
        woken.safe_behavior.is_some() && woken.action.is_none(),
        "{woken:?}"
    );
    assert_eq!(woken.report.map(|(_, why)| why), Some(SafeCause::Suspended));
    f.accept(f.chunk("controller", &lease, 2, 2 * MS, 5), 2 * MS)
        .unwrap();
    let after = f.tick(2 * MS);
    assert!(
        after.action.is_none() && after.report.is_none(),
        "{after:?}"
    );
    assert_eq!(after.mode, EdgeMode::Safe);
}
