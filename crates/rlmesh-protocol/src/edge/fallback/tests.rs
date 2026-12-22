use alloc::sync::Arc;

use crate::wire::{ChannelId, InputRange, ParticipantId};
use bytes::Bytes;

use super::*;
use crate::edge::queue::{ChunkMeta, Splice};

const MS: i64 = 1_000_000;

fn splice(token: u64, t0: i64, n: u8, valid_until: i64) -> Splice {
    Splice {
        chunk: Arc::new(ChunkMeta {
            source: ParticipantId::new("controller").expect("id"),
            epoch: Epoch(1),
            lease_token: LeaseToken(token),
            seq: 1,
            based_on: vec![InputRange::one(ChannelId(1), 1)],
            receive_ns: 0,
            valid_until_ns: valid_until,
        }),
        t0_ns: t0,
        dt_ns: MS,
        replace_from_ns: t0,
        actions: (0..n).map(|i| Bytes::from(vec![i])).collect(),
    }
}

fn lease(member: usize, token: u64, expires: i64) -> LeaseView {
    LeaseView {
        member,
        token: LeaseToken(token),
        expires_ns: Some(expires),
    }
}

fn view(lease: Option<LeaseView>) -> Option<TickView> {
    Some(TickView {
        epoch: Epoch(1),
        mode: if lease.is_some() {
            Mode::Active
        } else {
            Mode::Armed
        },
        lease,
        reason: ReasonCode::Unspecified,
    })
}

fn held(token: u64) -> Option<TickView> {
    view(Some(lease(0, token, i64::MAX)))
}

fn ladder(hold_max: i64, hold_last: bool) -> (Fallback, Vec<ActionQueue>) {
    (
        Fallback::new(
            hold_max,
            vec![MemberLadder {
                hold_last,
                delivery: Delivery::EveryTick,
                latch: false,
            }],
        ),
        vec![ActionQueue::default()],
    )
}

fn latched(hold_max: i64) -> (Fallback, Vec<ActionQueue>) {
    (
        Fallback::new(
            hold_max,
            vec![MemberLadder {
                hold_last: true,
                delivery: Delivery::EveryTick,
                latch: true,
            }],
        ),
        vec![ActionQueue::default()],
    )
}

fn latched_for_two_seconds() -> (Fallback, Vec<ActionQueue>) {
    let (mut f, mut q) = latched(5 * MS);
    q[0].splice(splice(1, 0, 1, 3 * MS), 0);
    assert_eq!(f.tick(0, held(1), &mut q).mode, EdgeMode::Driving);
    for t in [MS, 10 * MS, 500 * MS, 2_000 * MS] {
        let d = f.tick(t, held(1), &mut q);
        assert_eq!(
            (d.mode, d.went_safe, d.run_safe),
            (EdgeMode::Driving, None, false),
            "at {t}"
        );
        assert_eq!(d.action.map(|a| a.index), Some(0), "at {t}");
    }
    (f, q)
}

#[test]
fn a_latched_target_outlives_its_chunk_while_the_lease_is_held() {
    let (f, _) = latched_for_two_seconds();
    let stats: alloc::collections::BTreeMap<_, _> = f.stats().into_iter().collect();
    assert_eq!(stats[&EdgeMode::Hold].ticks, 0, "never waits");
    assert_eq!(stats[&EdgeMode::Safe].entries, 0, "never dry");
}

#[test]
fn a_latched_part_follows_a_newer_target_and_latches_that() {
    let (mut f, mut q) = latched_for_two_seconds();
    let mut next = splice(1, 2_001 * MS, 1, i64::MAX);
    Arc::get_mut(&mut next.chunk).expect("unshared").seq = 2;
    q[0].splice(next, 2_001 * MS);
    let d = f.tick(2_001 * MS, held(1), &mut q);
    assert_eq!(d.action.map(|a| a.chunk.seq), Some(2));
    let d = f.tick(3_000 * MS, held(1), &mut q);
    assert_eq!(d.mode, EdgeMode::Driving);
    assert_eq!(d.action.map(|a| a.chunk.seq), Some(2));
}

#[test]
fn a_released_latch_holds_for_hold_max_from_the_release_then_runs_safe() {
    let (mut f, mut q) = latched_for_two_seconds();
    let d = f.tick(2_001 * MS, view(None), &mut q);
    assert_eq!((d.mode, d.action.is_some()), (EdgeMode::Hold, true));
    let d = f.tick(2_005 * MS, view(None), &mut q);
    assert_eq!(
        (d.mode, d.went_safe, d.run_safe),
        (EdgeMode::Safe, Some(SafeCause::Released), true)
    );
}

#[test]
fn a_lapsed_lease_takes_a_latch_safe_at_once() {
    let (mut f, mut q) = latched_for_two_seconds();
    let expiring = view(Some(lease(0, 1, 2_001 * MS)));
    assert_eq!(f.tick(2_001 * MS, expiring, &mut q).mode, EdgeMode::Driving);
    let d = f.tick(2_002 * MS, expiring, &mut q);
    assert_eq!(
        (d.mode, d.went_safe, d.run_safe),
        (EdgeMode::Safe, Some(SafeCause::LeaseLapsed), true)
    );
}

#[test]
fn a_new_holder_does_not_inherit_a_latch() {
    let (mut f, mut q) = latched_for_two_seconds();
    let d = f.tick(2_001 * MS, held(2), &mut q);
    assert_eq!(d.mode, EdgeMode::Hold, "held as any position part is");
    assert_eq!(d.action.map(|a| a.chunk.lease_token), Some(LeaseToken(1)));
}

#[test]
fn a_position_hold_repeats_the_last_target_then_goes_safe_until_a_new_epoch() {
    let (mut f, mut q) = ladder(5 * MS, true);
    assert_eq!(
        f.tick(0, held(1), &mut q).mode,
        EdgeMode::Idle,
        "nothing yet"
    );
    q[0].splice(splice(1, MS, 3, i64::MAX), 0);
    for t in 1..=3 {
        assert_eq!(f.tick(t * MS, held(1), &mut q).mode, EdgeMode::Driving);
    }
    for t in 4..9 {
        let d = f.tick(t * MS, held(1), &mut q);
        assert_eq!(d.mode, EdgeMode::Hold, "at {t} ms");
        assert_eq!(d.action.map(|a| a.index), Some(2));
        assert!(!d.run_safe);
    }
    let d = f.tick(9 * MS, held(1), &mut q);
    assert_eq!(
        (d.mode, d.went_safe),
        (EdgeMode::Safe, Some(SafeCause::QueueDry))
    );
    q[0].splice(splice(1, 10 * MS, 3, i64::MAX), 0);
    let d = f.tick(10 * MS, held(1), &mut q);
    assert_eq!(
        (d.mode, d.went_safe, d.run_safe),
        (EdgeMode::Safe, None, true)
    );
    let rearmed = Some(TickView {
        epoch: Epoch(2),
        mode: Mode::Active,
        lease: Some(lease(0, 3, i64::MAX)),
        reason: ReasonCode::FirstLease,
    });
    assert_eq!(f.tick(11 * MS, rearmed, &mut q).mode, EdgeMode::Idle);
    let stats: alloc::collections::BTreeMap<_, _> = f.stats().into_iter().collect();
    assert_eq!(stats[&EdgeMode::Hold].ticks, 5);
    assert_eq!(stats[&EdgeMode::Hold].time_ns, 5 * MS as u64);
    assert_eq!(stats[&EdgeMode::Safe].entries, 1);
    assert_eq!(stats[&EdgeMode::Driving].ticks, 3);
}

#[test]
fn a_non_position_hold_runs_the_safe_behaviour_instead_of_repeating() {
    let (mut f, mut q) = ladder(5 * MS, false);
    q[0].splice(splice(1, 0, 1, i64::MAX), 0);
    assert_eq!(f.tick(0, held(1), &mut q).mode, EdgeMode::Driving);
    let d = f.tick(MS, held(1), &mut q);
    assert_eq!(d.mode, EdgeMode::Hold);
    assert!(d.action.is_none() && d.run_safe);
}

#[test]
fn an_expired_target_is_held_only_by_a_position_part() {
    for (hold_last, repeats) in [(true, true), (false, false)] {
        let (mut f, mut q) = ladder(50 * MS, hold_last);
        q[0].splice(splice(1, 0, 10, 3 * MS), 0);
        for t in 0..3 {
            assert_eq!(f.tick(t * MS, held(1), &mut q).mode, EdgeMode::Driving);
        }
        let d = f.tick(4 * MS, held(1), &mut q);
        assert_eq!(d.mode, EdgeMode::Hold);
        assert_eq!(d.action.is_some(), repeats, "hold_last {hold_last}");
        assert_eq!(d.run_safe, !repeats);
        assert_eq!(f.tick(53 * MS, held(1), &mut q).mode, EdgeMode::Safe);
    }
}

#[test]
fn a_preempted_velocity_command_is_never_continued() {
    let (mut f, mut q) = ladder(20 * MS, false);
    q[0].splice(splice(1, 0, 100, i64::MAX), 0);
    assert_eq!(f.tick(0, held(1), &mut q).mode, EdgeMode::Driving);
    let d = f.tick(MS, held(2), &mut q);
    assert_eq!((d.mode, q[0].stats().fenced), (EdgeMode::Hold, 100));
    assert!(d.action.is_none() && d.run_safe);
    q[0].splice(splice(2, 2 * MS, 5, i64::MAX), 2 * MS);
    let d = f.tick(2 * MS, held(2), &mut q);
    assert_eq!(d.mode, EdgeMode::Driving);
    assert_eq!(d.action.map(|a| a.chunk.lease_token), Some(LeaseToken(2)));
    let (mut f, mut q) = ladder(20 * MS, true);
    q[0].splice(splice(1, 0, 100, i64::MAX), 0);
    f.tick(0, held(1), &mut q);
    let d = f.tick(MS, held(2), &mut q);
    assert_eq!(d.mode, EdgeMode::Hold);
    assert_eq!(d.action.map(|a| a.chunk.lease_token), Some(LeaseToken(1)));
}

#[test]
fn a_preempting_holders_wait_is_timed_from_its_own_first_action() {
    let (mut f, mut q) = ladder(20 * MS, true);
    q[0].splice(splice(1, 0, 1, i64::MAX), 0);
    assert_eq!(f.tick(0, held(1), &mut q).mode, EdgeMode::Driving);
    for t in [MS, 30 * MS, 60 * MS] {
        let d = f.tick(t, held(2), &mut q);
        assert_eq!((d.mode, d.went_safe), (EdgeMode::Hold, None), "at {t}");
    }
    q[0].splice(splice(2, 61 * MS, 1, i64::MAX), 61 * MS);
    assert_eq!(f.tick(61 * MS, held(2), &mut q).mode, EdgeMode::Driving);
    let d = f.tick(100 * MS, held(2), &mut q);
    assert_eq!(
        (d.mode, d.went_safe),
        (EdgeMode::Safe, Some(SafeCause::QueueDry))
    );
}

#[test]
fn after_a_stall_the_edge_acts_on_the_real_elapsed_time() {
    let (mut f, mut q) = ladder(100 * MS, true);
    q[0].splice(splice(1, 0, 2, i64::MAX), 0);
    assert_eq!(f.tick(MS, held(1), &mut q).mode, EdgeMode::Driving);
    let d = f.tick(500 * MS, held(1), &mut q);
    assert_eq!(
        (d.mode, d.went_safe),
        (EdgeMode::Safe, Some(SafeCause::QueueDry))
    );
}

#[test]
fn a_listening_edge_holds_through_what_it_has_not_taken_in_yet() {
    let (mut f, mut q) = ladder(100 * MS, true);
    q[0].splice(splice(1, 0, 2, i64::MAX), 0);
    assert_eq!(f.tick(MS, held(1), &mut q).mode, EdgeMode::Driving);
    f.set_listening(true);
    let d = f.tick(500 * MS, held(1), &mut q);
    assert_eq!((d.mode, d.went_safe), (EdgeMode::Hold, None));
    assert!(
        d.action.is_some(),
        "the last position target, as Hold gives"
    );
    f.set_listening(false);
    let d = f.tick(600 * MS, held(1), &mut q);
    assert_eq!(
        (d.mode, d.went_safe),
        (EdgeMode::Safe, Some(SafeCause::QueueDry))
    );

    let (mut f, mut q) = ladder(50 * MS, true);
    q[0].splice(splice(1, 0, 100, i64::MAX), 0);
    let expiring = view(Some(lease(0, 1, 20 * MS)));
    assert_eq!(f.tick(MS, expiring, &mut q).mode, EdgeMode::Driving);
    f.set_listening(true);
    let d = f.tick(21 * MS, expiring, &mut q);
    assert_eq!((d.mode, d.went_safe), (EdgeMode::Hold, None));
    let renewed = view(Some(lease(0, 1, 500 * MS)));
    assert_eq!(f.tick(22 * MS, renewed, &mut q).mode, EdgeMode::Driving);
    f.set_listening(false);
    let d = f.tick(501 * MS, renewed, &mut q);
    assert_eq!(
        (d.mode, d.went_safe),
        (EdgeMode::Safe, Some(SafeCause::LeaseLapsed))
    );
}

#[test]
fn estop_and_a_local_lease_lapse_fall_back_at_once() {
    let (mut f, mut q) = ladder(50 * MS, true);
    q[0].splice(splice(1, 0, 100, i64::MAX), 0);
    let expiring = view(Some(lease(0, 1, 20 * MS)));
    assert_eq!(f.tick(MS, expiring, &mut q).mode, EdgeMode::Driving);
    let d = f.tick(21 * MS, expiring, &mut q);
    assert_eq!(
        (d.mode, d.went_safe),
        (EdgeMode::Safe, Some(SafeCause::LeaseLapsed))
    );
    assert!(q[0].is_empty());

    let (mut f, mut q) = ladder(50 * MS, true);
    q[0].splice(splice(1, 0, 100, i64::MAX), 0);
    assert_eq!(f.tick(MS, expiring, &mut q).mode, EdgeMode::Driving);
    let estop = Some(TickView {
        epoch: Epoch(1),
        mode: Mode::Estop,
        lease: None,
        reason: ReasonCode::EstopRemote,
    });
    let d = f.tick(2 * MS, estop, &mut q);
    assert_eq!(
        (d.mode, d.went_safe, d.run_safe, d.reason),
        (EdgeMode::Estop, None, true, ReasonCode::EstopRemote)
    );
    assert!(q[0].is_empty(), "ESTOP drops the queue");
}

#[test]
fn a_local_latch_stops_with_no_host_view_and_clearing_it_leaves_the_host_in_charge() {
    let (mut f, mut q) = ladder(50 * MS, true);
    q[0].splice(splice(1, 0, 100, i64::MAX), 0);
    assert_eq!(f.tick(MS, held(1), &mut q).mode, EdgeMode::Driving);
    f.set_latch(Some(ReasonCode::EstopLocal));
    let d = f.tick(2 * MS, None, &mut q);
    assert_eq!(
        (d.mode, d.run_safe, d.reason),
        (EdgeMode::Estop, true, ReasonCode::EstopLocal)
    );
    assert!(q[0].is_empty());
    f.set_latch(None);
    assert_eq!(f.tick(3 * MS, None, &mut q).mode, EdgeMode::Idle);
    assert_eq!(f.tick(4 * MS, held(1), &mut q).mode, EdgeMode::Idle);
    q[0].splice(splice(1, 5 * MS, 100, i64::MAX), 0);
    assert_eq!(f.tick(5 * MS, held(1), &mut q).mode, EdgeMode::Idle);
    assert!(q[0].is_empty(), "the fence purges it");
    f.set_latch(Some(ReasonCode::EstopLocal));
    f.set_latch(None);
    q[0].splice(splice(1, 6 * MS, 100, i64::MAX), 0);
    assert_eq!(f.tick(6 * MS, held(1), &mut q).mode, EdgeMode::Idle);
    let rearmed = Some(TickView {
        epoch: Epoch(2),
        ..held(2).expect("view")
    });
    let mut next = splice(2, 7 * MS, 100, i64::MAX);
    Arc::get_mut(&mut next.chunk).expect("unshared").epoch = Epoch(2);
    q[0].splice(next, 0);
    assert_eq!(f.tick(7 * MS, rearmed, &mut q).mode, EdgeMode::Driving);

    let (mut f, mut q) = ladder(50 * MS, true);
    f.set_latch(Some(ReasonCode::EstopLocal));
    f.set_latch(None);
    let estop = Some(TickView {
        epoch: Epoch(1),
        mode: Mode::Estop,
        lease: None,
        reason: ReasonCode::EstopLocal,
    });
    assert_eq!(f.tick(MS, estop, &mut q).mode, EdgeMode::Estop);
    let mut next = splice(2, 7 * MS, 100, i64::MAX);
    Arc::get_mut(&mut next.chunk).expect("unshared").epoch = Epoch(2);
    q[0].splice(next, 0);
    assert_eq!(f.tick(7 * MS, rearmed, &mut q).mode, EdgeMode::Driving);
}

#[test]
fn an_untimeable_lease_idles_before_the_first_action_and_lapses_after() {
    let untimed = view(Some(LeaseView {
        member: 0,
        token: LeaseToken(1),
        expires_ns: None,
    }));
    let (mut f, mut q) = ladder(50 * MS, true);
    assert_eq!(f.tick(0, untimed, &mut q).mode, EdgeMode::Idle);
    q[0].splice(splice(1, 0, 10, i64::MAX), 0);
    assert_eq!(f.tick(MS, held(1), &mut q).mode, EdgeMode::Driving);
    assert_eq!(
        f.tick(2 * MS, untimed, &mut q).went_safe,
        Some(SafeCause::LeaseLapsed)
    );
}

#[test]
fn a_released_lease_holds_then_parks_safe_until_the_next_lease() {
    let (mut f, mut q) = ladder(5 * MS, true);
    q[0].splice(splice(1, 0, 3, i64::MAX), 0);
    assert_eq!(f.tick(0, held(1), &mut q).mode, EdgeMode::Driving);
    let d = f.tick(MS, view(None), &mut q);
    assert_eq!((d.mode, d.action.is_some()), (EdgeMode::Hold, true));
    assert!(q[0].is_empty(), "the released queue is purged");
    let d = f.tick(6 * MS, view(None), &mut q);
    assert_eq!(
        (d.mode, d.went_safe, d.run_safe),
        (EdgeMode::Safe, Some(SafeCause::Released), true)
    );
    assert!(!SafeCause::Released.needs_report());
    assert_eq!(f.tick(7 * MS, view(None), &mut q).mode, EdgeMode::Safe);
    assert_eq!(f.tick(8 * MS, held(2), &mut q).mode, EdgeMode::Idle);
    q[0].splice(splice(2, 9 * MS, 2, i64::MAX), 9 * MS);
    assert_eq!(f.tick(9 * MS, held(2), &mut q).mode, EdgeMode::Driving);
}

fn group() -> (Fallback, Vec<ActionQueue>) {
    (
        Fallback::new(
            10 * MS,
            vec![
                MemberLadder {
                    hold_last: true,
                    delivery: Delivery::EveryTick,
                    latch: false,
                },
                MemberLadder {
                    hold_last: false,
                    delivery: Delivery::Once,
                    latch: false,
                },
            ],
        ),
        vec![ActionQueue::default(), ActionQueue::new(Delivery::Once)],
    )
}

#[test]
fn only_the_leased_member_dispatches_and_a_handover_waits_for_the_robot() {
    let (mut f, mut q) = group();
    q[0].splice(splice(1, 0, 50, i64::MAX), 0);
    q[1].splice(splice(1, 0, 50, i64::MAX), 0);
    let d = f.tick(0, view(Some(lease(0, 1, i64::MAX))), &mut q);
    assert_eq!((d.mode, d.member), (EdgeMode::Driving, Some(0)));
    assert!(q[1].is_empty(), "the inactive member is purged");
    q[1].splice(splice(2, MS, 50, i64::MAX), MS);
    let at_1 = view(Some(lease(1, 2, i64::MAX)));
    let d = f.tick(MS, at_1, &mut q);
    assert_eq!(d.handover, Some(Handover { from: 0, to: 1 }));
    assert_eq!(
        (d.mode, d.action.is_some(), d.run_safe),
        (EdgeMode::Hold, false, false)
    );
    assert!(q[0].is_empty());
    let d = f.tick(2 * MS, at_1, &mut q);
    assert_eq!(
        (d.mode, d.handover),
        (EdgeMode::Hold, None),
        "announced once"
    );
    f.handover_done();
    let d = f.tick(3 * MS, at_1, &mut q);
    assert_eq!((d.mode, d.member), (EdgeMode::Driving, Some(1)));
    let at_0 = view(Some(lease(0, 3, i64::MAX)));
    assert!(f.tick(4 * MS, at_0, &mut q).handover.is_some());
    assert_eq!(f.tick(13 * MS, at_0, &mut q).mode, EdgeMode::Hold);
    let d = f.tick(14 * MS, at_0, &mut q);
    assert_eq!(
        (d.mode, d.went_safe),
        (EdgeMode::Safe, Some(SafeCause::HandoverTimeout))
    );
    assert!(SafeCause::HandoverTimeout.needs_report());
}

#[test]
fn a_group_that_loses_its_member_holds_on_it_then_runs_safe() {
    let (mut f, mut q) = group();
    assert_eq!(
        f.tick(0, view(None), &mut q).mode,
        EdgeMode::Idle,
        "never driven"
    );
    q[0].splice(splice(1, 0, 2, i64::MAX), 0);
    f.tick(0, view(Some(lease(0, 1, i64::MAX))), &mut q);
    let d = f.tick(MS, view(None), &mut q);
    assert_eq!(
        (d.mode, d.member, d.action.is_some()),
        (EdgeMode::Hold, Some(0), true)
    );
    assert_eq!(f.tick(12 * MS, view(None), &mut q).mode, EdgeMode::Safe);
}

/// A velocity ladder that has just dispatched.
fn driving() -> (Fallback, Vec<ActionQueue>) {
    let (mut f, mut queues) = ladder(10, false);
    queues[0].splice(splice(1, 0, 5, 1000), 0);
    assert!(f.tick(0, held(1), &mut queues).action.is_some());
    (f, queues)
}

fn ran_safe(decision: &Decision) -> bool {
    decision.mode == EdgeMode::Safe && decision.run_safe && decision.action.is_none()
}

fn quiet(decision: &Decision) -> bool {
    decision.mode == EdgeMode::Idle && !decision.run_safe && decision.action.is_none()
}

#[test]
fn a_stop_cleared_between_two_ticks_runs_the_safe_behaviour_once_before_idling() {
    let (mut f, mut queues) = driving();
    f.set_latch(Some(ReasonCode::EstopLocal));
    f.set_latch(None);
    let first = f.tick(1, held(1), &mut queues);
    assert!(ran_safe(&first), "{first:?}");
    assert_eq!(first.reason, ReasonCode::EstopLocal);
    assert_eq!((first.member, first.went_safe), (Some(0), None));
    assert!(quiet(&f.tick(2, held(1), &mut queues)));
}

#[test]
fn a_lost_view_runs_the_safe_behaviour_once_before_idling() {
    let (mut f, mut queues) = driving();
    assert!(ran_safe(&f.tick(1, None, &mut queues)));
    assert!(quiet(&f.tick(2, None, &mut queues)));
}

#[test]
fn a_command_stands_until_a_safe_behaviour_follows_it() {
    let (mut idle, mut queues) = ladder(10, false);
    assert_eq!(idle.standing(), None);
    assert!(quiet(&idle.tick(0, held(1), &mut queues)));
    assert_eq!(idle.standing(), None);

    let (mut f, mut queues) = driving();
    assert_eq!(f.standing(), Some(0));
    assert!(ran_safe(&f.tick(1, None, &mut queues)));
    assert_eq!((f.standing(), f.driven()), (None, Some(0)));

    let (mut next, mut queues) = ladder(10, false);
    next.owe_safe(0);
    assert_eq!(next.standing(), Some(0), "the ladder before it drove");
    assert!(ran_safe(&next.tick(0, None, &mut queues)));
    assert_eq!(next.standing(), None);
}

#[test]
fn a_ladder_that_replaces_another_runs_the_safe_behaviour_before_what_is_queued() {
    let (old, _) = driving();
    let (mut f, mut queues) = ladder(10, false);
    f.owe_safe(old.driven().expect("it drove"));
    queues[0].splice(splice(1, 0, 5, 1000), 0);
    let first = f.tick(0, held(1), &mut queues);
    assert!(ran_safe(&first), "{first:?}");
    assert_eq!(first.reason, ReasonCode::HostLost);
    assert_eq!(f.driven(), Some(0), "a third ladder would owe it too");
    let next = f.tick(1, held(1), &mut queues);
    assert_eq!(next.mode, EdgeMode::Driving, "{next:?}");
}

#[test]
fn an_owed_stop_yields_to_an_e_stop_and_is_spent_by_it() {
    let (mut f, mut queues) = ladder(10, false);
    f.owe_safe(0);
    f.set_latch(Some(ReasonCode::EstopSignal));
    let stopped = f.tick(0, None, &mut queues);
    assert_eq!((stopped.mode, stopped.run_safe), (EdgeMode::Estop, true));
    f.set_latch(None);
    assert!(quiet(&f.tick(1, None, &mut queues)));
}

#[test]
fn an_owed_stop_is_given_though_a_cleared_stop_and_a_safe_host_wait_too() {
    let (mut f, mut queues) = ladder(10, false);
    f.owe_safe(0);
    f.set_latch(Some(ReasonCode::EstopLocal));
    f.set_latch(None);
    let host_safe = held(1).map(|v| TickView {
        mode: Mode::Safe,
        ..v
    });
    assert!(ran_safe(&f.tick(0, host_safe, &mut queues)));
}

#[test]
fn a_retired_ladder_never_dispatches_and_runs_the_safe_behaviour_once_if_it_drove() {
    let (mut f, mut queues) = driving();
    assert_eq!(f.retire(), Some(0));
    assert!(ran_safe(&f.tick(1, held(1), &mut queues)));
    for now in 2..4 {
        queues[0].splice(splice(1, now, 5, 1000), now);
        assert!(quiet(&f.tick(now, held(1), &mut queues)));
    }
    f.set_latch(Some(ReasonCode::EstopLocal));
    assert_eq!(f.tick(4, held(1), &mut queues).mode, EdgeMode::Estop);

    let (mut idle, mut queues) = ladder(10, false);
    assert_eq!(idle.retire(), None);
    queues[0].splice(splice(1, 0, 5, 1000), 0);
    assert!(quiet(&idle.tick(0, held(1), &mut queues)));
}

#[test]
fn a_group_left_idle_by_a_handover_runs_the_safe_behaviour_once() {
    for commanded in [false, true] {
        let (mut f, mut queues) = group();
        queues[0].splice(splice(1, 0, 5, 1000), 0);
        let first = view(Some(lease(0, 1, i64::MAX)));
        assert!(f.tick(0, first, &mut queues).action.is_some());
        let second = view(Some(lease(1, 2, i64::MAX)));
        assert!(f.tick(1, second, &mut queues).handover.is_some());
        f.handover_done();
        if commanded {
            queues[1].splice(splice(2, 2, 5, 1000), 2);
            assert!(f.tick(2, second, &mut queues).action.is_some());
        } else {
            assert!(ran_safe(&f.tick(2, second, &mut queues)));
            assert!(quiet(&f.tick(3, second, &mut queues)));
        }
    }
}
