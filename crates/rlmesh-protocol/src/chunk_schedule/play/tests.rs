use super::*;

fn lane(queued: u32, step: u64, next_observed: Option<u64>) -> LaneView {
    LaneView {
        queued,
        step,
        next_observed,
        rolling: false,
        cap: None,
    }
}

fn plan(count: u32, observe_at: &[u32], plan_every: u32) -> Option<PlayPlan> {
    Some(PlayPlan {
        count,
        observe_at: observe_at.to_vec(),
        plan_every,
    })
}

#[test]
fn a_play_runs_the_queue_and_carries_the_ticks_a_predict_reads() {
    assert_eq!(
        plan_play(&[lane(16, 0, Some(16))], 1024, 1),
        plan(16, &[], 0)
    );
    assert_eq!(
        plan_play(&[lane(16, 32, Some(46))], 1024, 1),
        plan(16, &[13], 0)
    );
    assert_eq!(plan_play(&[lane(16, 32, None)], 1024, 1), plan(16, &[], 0));
    assert_eq!(plan_play(&[lane(3, 5, Some(5))], 1024, 1), plan(3, &[], 0));
}

#[test]
fn the_shortest_queue_and_the_size_limit_bound_a_play() {
    let lanes = [lane(8, 4, Some(12)), lane(5, 2, Some(6)), lane(9, 0, None)];
    assert_eq!(plan_play(&lanes, 1024, 1), plan(5, &[3], 0));
    assert_eq!(plan_play(&lanes, 2, 1), plan(2, &[], 0));
    assert_eq!(
        plan_play(&[lane(0, 0, None), lane(4, 0, None)], 1024, 1),
        None
    );
    assert_eq!(plan_play(&[], 1024, 1), None);
}

#[test]
fn a_roll_is_played_alone_and_never_planned() {
    let mut rolling = lane(4, 0, Some(4));
    rolling.rolling = true;
    assert_eq!(
        plan_play(&[lane(6, 3, None), rolling], 1024, 1),
        plan(1, &[], 0)
    );
    assert_eq!(plan_play(&[rolling], 1024, 16), plan(1, &[], 0));
}

#[test]
fn a_play_never_runs_past_a_step_cap() {
    let mut capped = lane(16, 10, Some(26));
    capped.cap = Some(14);
    assert_eq!(plan_play(&[capped], 1024, 1), plan(4, &[], 0));
    capped.cap = Some(10);
    assert_eq!(plan_play(&[capped], 1024, 1), None);
    capped.cap = Some(40);
    assert_eq!(plan_play(&[capped], 1024, 1), plan(16, &[], 0));
}

#[test]
fn a_chunking_env_gets_whole_chunks_from_its_boundaries() {
    assert_eq!(
        plan_play(&[lane(32, 16, Some(48))], 1024, 16),
        plan(32, &[], 16)
    );
    assert_eq!(
        plan_play(&[lane(32, 16, Some(46))], 20, 16),
        plan(16, &[], 16)
    );
    assert_eq!(plan_play(&[lane(32, 8, None)], 1024, 16), None);
    assert_eq!(plan_play(&[lane(8, 16, None)], 1024, 16), None);
    let mut capped = lane(32, 512, Some(544));
    capped.cap = Some(520);
    assert_eq!(plan_play(&[capped], 1024, 16), plan(8, &[], 16));
    capped.cap = Some(536);
    assert_eq!(plan_play(&[capped], 1024, 16), plan(24, &[], 16));
}

#[test]
fn a_reply_budget_gives_at_least_one_tick() {
    assert_eq!(ticks_within(16 << 20, 150_528), 111);
    assert_eq!(ticks_within(16 << 20, 64 << 20), 1);
    assert_eq!(ticks_within(16 << 20, 0), 1024);
    assert_eq!(ticks_within(16 << 20, 10), 1024);
}

const MIB: u64 = 1 << 20;

fn sizes(frame_bytes: u64, action_bytes: u64) -> PlaySizes {
    PlaySizes {
        reply_budget: 16 * MIB,
        request_budget: 16 * MIB,
        tick_bytes: 96,
        frame_bytes,
        observe_every: false,
        action_bytes,
        render_every: 0,
        render_bytes: 0,
    }
}

#[test]
fn a_play_counts_the_observations_it_must_carry_even_when_sparse() {
    let lanes = [lane(16, 32, Some(46))];
    assert_eq!(
        fit_play(&lanes, 1024, 1, &sizes(MIB, 4)),
        plan(16, &[13], 0)
    );
    assert_eq!(
        fit_play(&lanes, 1024, 1, &sizes(10 * MIB, 4)),
        plan(14, &[], 0),
        "two 10 MiB frames are over 16 MiB: the play ends on the tick the predict reads"
    );
    assert_eq!(
        fit_play(&lanes, 1024, 1, &sizes(20 * MIB, 4)),
        plan(1, &[], 0)
    );
}

#[test]
fn a_play_carries_no_more_actions_than_one_request_holds() {
    let lanes = [lane(16, 0, Some(16))];
    assert_eq!(
        fit_play(&lanes, 1024, 1, &sizes(64, 5 * MIB)),
        plan(3, &[], 0)
    );
    assert_eq!(
        fit_play(&lanes, 1024, 4, &sizes(64, 5 * MIB)),
        None,
        "an env that chunks itself in 4s gets whole chunks or none"
    );
    assert_eq!(
        fit_play(&lanes, 1024, 4, &sizes(64, 4 * MIB)),
        plan(4, &[], 4)
    );
}

#[test]
fn renders_and_every_lane_count_toward_a_play_s_replies() {
    let lanes = [lane(16, 0, Some(16)), lane(16, 0, Some(16))];
    let mut rendering = sizes(64, 4);
    rendering.render_every = 1;
    rendering.render_bytes = 2 * MIB;
    assert_eq!(fit_play(&lanes, 1024, 1, &rendering), plan(6, &[], 0));
    let mut wide = sizes(64, 4);
    wide.tick_bytes = 2 * MIB;
    wide.observe_every = true;
    assert_eq!(fit_play(&lanes, 1024, 1, &wide), plan(7, &[], 0));
}
