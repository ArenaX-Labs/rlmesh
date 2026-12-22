use super::*;
use crate::wire::ChannelId;

const MS: i64 = 1_000_000;

fn meta(token: u64, seq: u64, valid_until_ns: i64) -> Arc<ChunkMeta> {
    Arc::new(ChunkMeta {
        source: ParticipantId::new(if token == 1 { "controller" } else { "operator" }).expect("id"),
        epoch: Epoch(1),
        lease_token: LeaseToken(token),
        seq,
        based_on: vec![InputRange::one(ChannelId(1), seq)],
        receive_ns: 0,
        valid_until_ns,
    })
}

fn splice(token: u64, seq: u64, t0: i64, n: u8, replace_from: i64, tag: u8) -> Splice {
    Splice {
        chunk: meta(token, seq, i64::MAX),
        t0_ns: t0,
        dt_ns: MS,
        replace_from_ns: replace_from,
        actions: (0..n)
            .map(|i| Bytes::from(vec![tag.wrapping_add(i)]))
            .collect(),
    }
}

fn tag(due: &Due) -> u8 {
    due.action.value[0]
}

fn tags(q: &mut ActionQueue, ticks: core::ops::Range<i64>) -> Vec<u8> {
    ticks
        .filter_map(|t| q.due(t * MS).map(|d| tag(&d)))
        .collect()
}

#[test]
fn a_splice_keeps_the_committed_prefix_and_replaces_after_replace_from() {
    let mut q = ActionQueue::default();
    q.splice(splice(1, 1, 0, 10, 0, 0), 0);
    let o = q.splice(splice(1, 2, 3 * MS, 10, 5 * MS, 100), 0);
    assert_eq!((o.replaced, o.kept_committed, o.queued), (5, 2, 8), "{o:?}");
    assert_eq!(
        tags(&mut q, 0..13),
        vec![0, 1, 2, 3, 4, 102, 103, 104, 105, 106, 107, 108, 109]
    );
}

#[test]
fn a_late_prefix_is_dropped_never_shifted_forward() {
    let mut q = ActionQueue::default();
    let o = q.splice(splice(1, 1, 0, 10, 0, 0), 7 * MS + MS / 2);
    assert_eq!((o.dropped_past, o.queued), (7, 3));
    let due = q.due(7 * MS + MS / 2).expect("due");
    assert_eq!(
        (due.action.index, tag(&due)),
        (7, 7),
        "the action of now's slot"
    );
}

#[test]
fn a_gap_is_dry_and_the_chunk_prefix_fills_uncovered_slots() {
    let mut q = ActionQueue::default();
    q.splice(splice(1, 1, 0, 3, 0, 0), 0);
    q.splice(splice(1, 2, 6 * MS, 3, 4 * MS, 50), 0);
    assert_eq!(q.due(2 * MS).map(|d| tag(&d)), Some(2));
    assert!(q.due(4 * MS).is_none(), "a gap is dry");
    assert_eq!(q.due(6 * MS).map(|d| tag(&d)), Some(50));
    let mut q = ActionQueue::default();
    q.splice(splice(1, 1, 0, 2, 0, 0), 0);
    let o = q.splice(splice(1, 2, 0, 6, 4 * MS, 10), 0);
    assert_eq!((o.kept_committed, o.queued), (2, 4));
    assert_eq!(tags(&mut q, 0..6), vec![0, 1, 12, 13, 14, 15]);
}

#[test]
fn a_sub_slot_gap_between_chunk_grids_is_bridged() {
    let mut q = ActionQueue::default();
    q.splice(splice(1, 1, 0, 3, 0, 0), 0);
    q.splice(
        splice(1, 2, 3 * MS + 4 * MS / 10, 3, 2 * MS + MS / 2, 10),
        0,
    );
    assert_eq!(q.due(3 * MS + MS / 10).map(|d| tag(&d)), Some(2));
    assert_eq!(q.due(3 * MS + 5 * MS / 10).map(|d| tag(&d)), Some(10));
    let mut q = ActionQueue::default();
    q.splice(splice(1, 1, 0, 3, 0, 0), 0);
    q.splice(splice(1, 2, 4 * MS, 3, 3 * MS, 10), 0);
    assert!(q.due(3 * MS + MS / 2).is_none());
}

#[test]
fn actions_expire_at_valid_until_and_missed_slots_are_counted() {
    let mut q = ActionQueue::default();
    let mut s = splice(1, 1, 0, 10, 0, 0);
    s.chunk = meta(1, 1, 3 * MS + MS / 2);
    let o = q.splice(s, 0);
    assert_eq!((o.queued, o.dropped_void), (4, 6));
    assert!(q.due(0).is_some());
    assert_eq!(q.due(2 * MS).map(|d| d.action.index), Some(2));
    assert!(q.due(3 * MS + 6 * MS / 10).is_none());
    let stats = q.stats();
    assert_eq!((stats.skipped, stats.expired), (1, 1), "{stats:?}");
}

#[test]
fn a_new_token_or_epoch_fences_the_old_queue() {
    let mut q = ActionQueue::default();
    q.splice(splice(1, 1, 0, 10, 0, 0), 0);
    assert_eq!(q.fence(Epoch(1), LeaseToken(2)), 10);
    q.splice(splice(1, 2, 0, 10, 0, 0), 0);
    let o = q.splice(splice(2, 1, 5 * MS, 5, 5 * MS, 0), 0);
    assert_eq!((o.fenced, o.queued), (10, 5));
    assert_eq!(q.stats().fenced, 20);
    assert_eq!(
        q.due(5 * MS).map(|d| d.action.chunk.lease_token),
        Some(LeaseToken(2))
    );
    assert_eq!(
        q.fence(Epoch(2), LeaseToken(2)),
        5,
        "a new epoch fences too"
    );
}

#[test]
fn delta_actions_are_delivered_once_and_a_replan_never_redelivers_a_slot() {
    let mut q = ActionQueue::new(Delivery::Once);
    q.splice(splice(1, 1, 0, 4, 0, 0), 0);
    let firsts: Vec<bool> = [0, MS / 3, 2 * MS / 3]
        .iter()
        .map(|t| q.due(*t).expect("due").first)
        .collect();
    assert_eq!(firsts, vec![true, false, false]);
    let o = q.splice(splice(1, 2, 0, 4, 0, 100), MS / 2);
    assert_eq!((o.kept_committed, o.replaced, o.queued), (1, 3, 3), "{o:?}");
    assert!(!q.due(MS / 2 + 1).expect("due").first);
    let d = q.due(MS).expect("slot 1");
    assert_eq!((tag(&d), d.first), (101, true));
    let d = q.due(3 * MS).expect("slot 3");
    assert_eq!((tag(&d), d.first), (103, true));
    assert_eq!(q.stats().skipped, 1);
    let mut q = ActionQueue::new(Delivery::Once);
    q.splice(splice(1, 1, 0, 1, 0, 0), 0);
    q.splice(splice(1, 2, MS + MS / 2, 1, MS, 10), 0);
    assert!(q.due(0).is_some());
    assert!(q.due(MS + MS / 4).is_none());
}

#[test]
fn an_obsolete_chunk_is_a_no_op_not_a_gap() {
    let mut q = ActionQueue::default();
    q.splice(splice(1, 1, 0, 10, 0, 0), 0);
    let o = q.splice(splice(1, 2, 0, 5, 0, 100), 5 * MS + MS / 2);
    assert_eq!((o.dropped_past, o.replaced, o.queued), (5, 0, 0), "{o:?}");
    assert_eq!(tags(&mut q, 6..8), vec![6, 7]);
    let mut void = splice(1, 3, 8 * MS, 5, 0, 100);
    void.chunk = meta(1, 3, 8 * MS);
    let o = q.splice(void, 7 * MS);
    assert_eq!((o.dropped_void, o.replaced), (5, 0));
    assert_eq!(tags(&mut q, 8..10), vec![8, 9]);
    let mut q = ActionQueue::default();
    q.splice(splice(1, 1, 0, 10, 0, 0), 0);
    let o = q.splice(splice(1, 2, 2 * MS, 5, 0, 100), 4 * MS + MS / 2);
    assert_eq!((o.dropped_past, o.queued), (2, 3), "{o:?}");
    assert_eq!(
        tags(&mut q, 4..10),
        vec![102, 103, 104],
        "the new plan from 4 ms"
    );
}

#[test]
fn an_absolute_action_already_applied_is_still_replaced_from_replace_from() {
    let mut q = ActionQueue::default();
    q.splice(splice(1, 1, 0, 1, 0, 0), 0);
    assert!(q.due(10_000).expect("due").first);
    let o = q.splice(splice(1, 2, MS - 5_000, 1, MS - 5_000, 50), 100_000);
    assert_eq!((o.queued, o.kept_committed), (1, 0), "{o:?}");
    assert_eq!(q.due(MS).map(|d| tag(&d)), Some(50));
}

/// Every slot of a run of delta chunks delivers one step, however each chunk's start falls
/// between the slots, and a chunk of absolute targets plays at the times it was given.
#[test]
fn deltas_lose_no_step_where_one_chunk_meets_the_next() {
    const TICK: i64 = MS / 10;
    for replan in [1, 2, 4] {
        for start in [-4, -2, -1, 0, 1, 2, 4] {
            let mut q = ActionQueue::new(Delivery::Once);
            let mut given = Vec::new();
            for now in 0..40 * MS / TICK {
                let now = now * TICK;
                let slot = now.div_euclid(MS);
                let early = if slot == 0 { 0 } else { start * TICK };
                if (now - early).rem_euclid(replan * MS) == 0 {
                    q.splice(splice(1, 1, now, 8, now, 0), now);
                }
                if let Some(due) = q.due(now).filter(|due| due.first) {
                    given.push(due.action.slot_ns);
                }
            }
            let gaps: Vec<i64> = given.windows(2).map(|w| w[1] - w[0]).collect();
            assert!(
                given.len() >= 39 && gaps.iter().all(|gap| *gap == MS),
                "replan {replan}, {start} tenths off: {gaps:?}"
            );
        }
    }
    let mut q = ActionQueue::default();
    q.splice(splice(1, 1, 0, 1, 0, 0), 0);
    assert!(q.due(0).is_some());
    q.splice(splice(1, 2, MS - TICK, 1, MS - TICK, 50), MS / 2);
    assert_eq!(q.due(MS - TICK).map(|d| tag(&d)), Some(50));
}

#[test]
fn a_delta_chunk_after_a_pause_starts_on_the_old_grid_within_half_a_slot() {
    let mut q = ActionQueue::new(Delivery::Once);
    q.splice(splice(1, 1, 0, 1, 0, 0), 0);
    assert!(q.due(0).is_some());
    for (t0, slot) in [
        (100 * MS + 4 * MS / 10, 100 * MS),
        (200 * MS + 6 * MS / 10, 201 * MS),
    ] {
        let o = q.splice(splice(1, 2, t0, 2, t0, 10), t0);
        assert_eq!((o.queued, o.dropped_past), (2, 0), "{o:?}");
        let due = q.due(slot.max(t0)).expect("due");
        assert_eq!((due.action.slot_ns, due.first), (slot, true));
    }
}
