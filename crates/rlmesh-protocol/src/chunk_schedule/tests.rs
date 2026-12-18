use super::*;

type Issued = (u64, u64, u64);

/// Every predict issued over an episode of `length` steps whose chunks all arrive at once with
/// `horizon` actions: `(start, observed, issued at step)`.
fn episode(horizon: u32, delay: u32, length: u64) -> Vec<Issued> {
    let mut lane = ChunkSchedule::new(horizon, delay, 1, None).unwrap().lane();
    let mut issued = Vec::new();
    for step in 0..length {
        assert_eq!(lane.step(), step);
        while lane.due() {
            let plan = lane.issue();
            issued.push((plan.start, plan.observed, step));
            assert_eq!(lane.receive(u64::from(horizon)), Some(plan));
        }
        lane.advance();
    }
    issued
}

#[test]
fn each_chunk_is_computed_from_the_observation_delay_steps_before_its_start() {
    let table: &[(u32, u32, u64, &[Issued])] = &[
        (1, 0, 3, &[(0, 0, 0), (1, 1, 1), (2, 2, 2)]),
        (1, 1, 3, &[(0, 0, 0), (1, 0, 0), (2, 1, 1), (3, 2, 2)]),
        (3, 0, 7, &[(0, 0, 0), (3, 3, 3), (6, 6, 6)]),
        (3, 1, 7, &[(0, 0, 0), (3, 2, 2), (6, 5, 5)]),
        (3, 2, 7, &[(0, 0, 0), (3, 1, 1), (6, 4, 4)]),
        (3, 3, 7, &[(0, 0, 0), (3, 0, 0), (6, 3, 3), (9, 6, 6)]),
        (4, 2, 9, &[(0, 0, 0), (4, 2, 2), (8, 6, 6)]),
        (4, 3, 9, &[(0, 0, 0), (4, 1, 1), (8, 5, 5)]),
        (3, 2, 5, &[(0, 0, 0), (3, 1, 1), (6, 4, 4)]),
    ];
    for &(horizon, delay, length, expected) in table {
        assert_eq!(
            episode(horizon, delay, length),
            expected,
            "H={horizon} d={delay} length={length}"
        );
    }
}

#[test]
fn only_the_first_chunk_of_an_episode_has_no_delay() {
    for (horizon, delay) in [(3, 1), (3, 3), (5, 2)] {
        let delays: Vec<u64> = episode(horizon, delay, 20)
            .into_iter()
            .map(|(start, observed, _)| start - observed)
            .collect();
        assert_eq!(delays[0], 0);
        assert!(delays[1..].iter().all(|&d| d == u64::from(delay)));
    }
}

#[test]
fn an_episode_ending_mid_chunk_drops_the_chunk_in_inference_and_starts_over() {
    let mut lane = LaneChunks::new(2);
    lane.issue();
    lane.receive(3);
    lane.advance();
    assert!(lane.due());
    assert_eq!(
        lane.issue(),
        ChunkPlan {
            start: 3,
            observed: 1
        }
    );
    lane.advance();
    lane.restart();
    assert_eq!(lane.in_flight(), None);
    assert_eq!(
        lane.receive(3),
        None,
        "the dropped chunk's arrival is discarded"
    );
    assert_eq!(lane.step(), 0);
    assert!(lane.due());
    assert_eq!(
        lane.issue(),
        ChunkPlan {
            start: 0,
            observed: 0
        }
    );
}

#[test]
fn a_late_issue_is_computed_from_the_newest_observation() {
    let mut lane = LaneChunks::new(2);
    lane.issue();
    lane.receive(4);
    for _ in 0..3 {
        lane.advance();
    }
    assert_eq!(
        lane.issue(),
        ChunkPlan {
            start: 4,
            observed: 3
        }
    );
}

#[test]
fn a_chunk_shorter_than_the_delay_plans_the_next_from_its_own_start() {
    let mut lane = LaneChunks::new(3);
    lane.issue();
    lane.receive(2);
    assert!(lane.due());
    assert_eq!(
        lane.issue(),
        ChunkPlan {
            start: 2,
            observed: 0
        }
    );
}

#[test]
fn a_latency_up_to_replan_every_is_accepted_and_one_past_it_is_refused() {
    assert_eq!(ChunkSchedule::new(1, 0, 1, None).unwrap().latency(), 0);
    assert_eq!(ChunkSchedule::new(4, 4, 1, None).unwrap().latency(), 4);
    let refused = ChunkSchedule::new(4, 5, 1, None).unwrap_err();
    assert_eq!(
        refused.problems,
        vec![ScheduleProblem::LatencyBeyondReplan {
            latency: 5,
            replan_every: 4,
            replan_at_latency_fits: true,
        }]
    );
    assert!(
        refused
            .to_string()
            .starts_with("latency=5 ticks exceeds replan_every=4 ticks")
    );
    assert!(refused.to_string().ends_with("or replan_every=5 or more"));
}

#[test]
fn a_latency_refusal_suggests_only_a_cadence_the_schedule_would_accept() {
    for (env_chunk, model_chunk) in [(1, Some(4)), (2, None)] {
        let refused = ChunkSchedule::new(4, 5, env_chunk, model_chunk).unwrap_err();
        assert!(
            refused
                .to_string()
                .ends_with("use a latency of at most 4 ticks"),
            "{refused}"
        );
    }
    let refused = ChunkSchedule::new(1, MAX_REPLAN_EVERY + 1, 1, None).unwrap_err();
    assert!(!refused.to_string().contains("or more"), "{refused}");
}

#[test]
fn replan_every_must_be_a_multiple_of_the_env_chunk() {
    assert!(ChunkSchedule::new(32, 0, 16, None).is_ok());
    let refused = ChunkSchedule::new(24, 0, 16, None).unwrap_err();
    assert_eq!(
        refused.problems,
        vec![ScheduleProblem::ReplanNotEnvChunkMultiple {
            replan_every: 24,
            env_chunk: 16
        }]
    );
    let message = refused.to_string();
    assert!(message.contains("replan_every=24") && message.contains("chunk of 16"));
}

#[test]
fn the_model_chunk_must_cover_replan_every() {
    assert!(ChunkSchedule::new(8, 0, 1, Some(8)).is_ok());
    assert!(ChunkSchedule::new(8, 0, 1, None).is_ok());
    let refused = ChunkSchedule::new(8, 0, 1, Some(4)).unwrap_err();
    assert_eq!(
        refused.to_string(),
        "replan_every=8 ticks exceeds the model's chunk of 4 actions: it cannot produce that \
         many actions per predict; replan every 4 ticks or fewer"
    );
}

#[test]
fn every_broken_rule_is_named_at_once() {
    let refused = ChunkSchedule::new(0, 3, 0, None).unwrap_err();
    assert_eq!(
        refused.problems,
        vec![
            ScheduleProblem::ReplanEveryZero,
            ScheduleProblem::EnvChunkZero,
            ScheduleProblem::LatencyBeyondReplan {
                latency: 3,
                replan_every: 0,
                replan_at_latency_fits: false,
            },
        ]
    );
    assert_eq!(
        ChunkSchedule::new(MAX_REPLAN_EVERY + 1, 0, 1, None)
            .unwrap_err()
            .problems,
        vec![ScheduleProblem::ReplanEveryTooLarge {
            replan_every: MAX_REPLAN_EVERY + 1
        }]
    );
}

#[test]
fn a_model_that_reads_history_refuses_a_latency_equal_to_replan_every() {
    let schedule = ChunkSchedule::new(4, 4, 1, None).unwrap();
    assert_eq!(schedule.for_route(false), Ok(schedule));
    assert_eq!(
        schedule.for_route(true).unwrap_err().problems,
        vec![ScheduleProblem::LatencyRereadsReset {
            latency: 4,
            replan_every: 4
        }]
    );
    let below = ChunkSchedule::new(4, 3, 1, None).unwrap();
    assert_eq!(below.for_route(true), Ok(below));
}

#[test]
fn the_schedule_gives_each_chunk_its_request_observation_and_effect() {
    let schedule = ChunkSchedule::new(8, 2, 1, Some(16)).unwrap();
    let timings: Vec<(u64, u64, u64, u32)> = (0..3)
        .map(|index| {
            let chunk = schedule.chunk(index).unwrap();
            (
                chunk.requested,
                chunk.observed,
                chunk.effective,
                chunk.head_lost,
            )
        })
        .collect();
    assert_eq!(timings, vec![(0, 0, 0, 0), (6, 6, 8, 0), (14, 14, 16, 0)]);
    assert_eq!(schedule.chunk(0).unwrap().latency(), 0);
    assert_eq!(schedule.chunk(5).unwrap().latency(), 2);
    assert_eq!(schedule.head_lost(8, 11), 3);
}

#[test]
fn a_lane_follows_the_schedule_chunk_for_chunk() {
    for (replan_every, latency) in [(1, 0), (1, 1), (3, 0), (3, 2), (3, 3), (4, 3), (8, 2)] {
        let schedule = ChunkSchedule::new(replan_every, latency, 1, None).unwrap();
        let issued = episode(replan_every, latency, 40);
        for (index, &(start, observed, at)) in issued.iter().enumerate() {
            let chunk = schedule.chunk(index as u64).unwrap();
            assert_eq!(
                (start, observed, at),
                (chunk.effective, chunk.observed, chunk.requested),
                "R={replan_every} L={latency} chunk {index}"
            );
        }
    }
}

#[test]
fn the_synchronous_schedule_predicts_every_tick_from_its_own_observation() {
    let schedule = ChunkSchedule::synchronous();
    assert_eq!(schedule, ChunkSchedule::new(1, 0, 1, None).unwrap());
    assert_eq!(episode(1, 0, 3), vec![(0, 0, 0), (1, 1, 1), (2, 2, 2)]);
}

#[test]
fn a_chunk_beyond_the_last_tick_is_none_and_a_late_head_loses_at_most_the_chunk() {
    let schedule = ChunkSchedule::new(2, 1, 1, Some(4)).unwrap();
    assert_eq!(schedule.chunk(1_u64 << 63), None);
    let last = schedule.chunk((1_u64 << 63) - 1).unwrap();
    assert_eq!(
        (last.effective, last.observed),
        (u64::MAX - 1, u64::MAX - 2)
    );
    assert_eq!(schedule.head_lost(8, 11), 3);
    assert_eq!(schedule.head_lost(8, 18), 4);
    assert_eq!(schedule.head_lost(8, u64::MAX), 4);
    let undeclared = ChunkSchedule::new(3, 0, 1, None).unwrap();
    assert_eq!(undeclared.head_lost(0, 10), 3);
}

#[test]
fn a_lanes_first_chunk_is_cut_to_join_the_groups_next_replan() {
    let schedule = |every, latency, chunk| ChunkSchedule::new(every, latency, 1, chunk).unwrap();
    type Row = (u32, u32, Option<u32>, u64, bool, u64, u64);
    let table: &[Row] = &[
        (4, 0, None, 7, false, 8, 8),
        (4, 0, None, 8, false, 8, 12),
        (4, 0, None, 0, true, 8, 4),
        (4, 2, None, 7, false, 8, 12),
        (4, 2, None, 6, false, 8, 8),
        (4, 2, None, 6, true, 8, 12),
        (4, 1, None, 7, true, 8, 12),
        (4, 1, None, 7, false, 8, 8),
        (3, 2, None, 5, false, 3, 6),
        (3, 2, None, 5, false, 5, 9),
        (4, 2, None, 7, false, 2, 8),
        (3, 2, None, 5, true, 3, 8),
        (4, 1, None, 6, true, 4, 8),
        (16, 2, Some(16), 15, false, 64, 16),
        (16, 2, Some(16), 14, false, 64, 16),
        (16, 2, Some(16), 13, false, 64, 16),
        (16, 2, Some(32), 15, false, 64, 32),
        (16, 2, Some(32), 15, false, 16, 16),
        (16, 16, Some(16), 3, false, 64, 16),
    ];
    for &(every, latency, chunk, reset, history, frames, end) in table {
        assert_eq!(
            schedule(every, latency, chunk).first_chunk_end(reset, history, frames),
            end,
            "R {every}, d {latency}, chunk {chunk:?}, reset {reset}, history {history}, \
             frames {frames}"
        );
    }
}

#[test]
fn a_lane_that_could_not_reach_the_groups_replan_joins_at_the_next() {
    let delayed = ChunkSchedule::new(4, 2, 1, None).unwrap();
    assert_eq!(delayed.lane_chunk_end(3, 0, true, 4), 7);
    assert_eq!(delayed.lane_chunk_end(3, 4, true, 4), 8);
    assert_eq!(delayed.lane_chunk_end(3, 5, true, 4), 12);
    assert_eq!(delayed.lane_chunk_end(3, 0, false, 4), 4);
}

#[test]
fn a_lane_names_its_next_chunk() {
    let mut lane = ChunkSchedule::new(4, 1, 1, None).unwrap().lane();
    assert_eq!(
        lane.next(),
        ChunkPlan {
            start: 0,
            observed: 0
        }
    );
    lane.issue();
    lane.receive(4);
    assert_eq!(
        lane.next(),
        ChunkPlan {
            start: 4,
            observed: 3
        }
    );
}
