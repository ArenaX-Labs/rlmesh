use super::*;

type Issued = (u64, u64, u64);

/// Every predict issued over an episode of `length` steps whose chunks all arrive at once with
/// `horizon` actions: `(start, observed, issued at step)`.
fn episode(horizon: u32, delay: u32, length: u64) -> Vec<Issued> {
    let delay = check_inference_delay(u64::from(delay), horizon).unwrap();
    let mut lane = LaneChunks::new(delay);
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
fn a_delay_up_to_the_horizon_is_accepted_and_one_past_it_is_refused() {
    assert_eq!(check_inference_delay(0, 1), Ok(0));
    assert_eq!(check_inference_delay(4, 4), Ok(4));
    let refused = check_inference_delay(5, 4).unwrap_err();
    assert_eq!(
        refused,
        DelayBeyondHorizon {
            inference_delay: 5,
            execution_horizon: 4
        }
    );
    let message = refused.to_string();
    assert!(message.starts_with("inference_delay=5 exceeds execution_horizon=4"));
    assert!(check_inference_delay(u64::MAX, 1024).is_err());
}
