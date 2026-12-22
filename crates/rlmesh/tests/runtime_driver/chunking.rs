use super::*;

#[tokio::test]
async fn a_history_route_sees_every_env_step_exactly_once_in_order() {
    let expected: [Vec<LedgerEntry>; 4] = [
        vec![
            (vec![], (0, 1)),
            (vec![(1, 1), (2, 2), (3, 3)], (4, 4)),
            (vec![(5, 5), (6, 6), (7, 7)], (8, 8)),
        ],
        vec![
            (vec![], (0, 1)),
            (vec![(1, 1), (2, 2)], (3, 3)),
            (vec![(4, 4), (5, 5), (6, 6)], (7, 7)),
        ],
        vec![
            (vec![], (0, 1)),
            (vec![(1, 1)], (2, 2)),
            (vec![(3, 3), (4, 4), (5, 5)], (6, 6)),
        ],
        vec![
            (vec![], (0, 1)),
            (vec![], (1, 1)),
            (vec![(2, 2), (3, 3), (4, 4)], (5, 5)),
        ],
    ];
    for (delay, expected) in (0u32..).zip(expected) {
        let env = TestEnv {
            terminal_after: 9,
            ..Default::default()
        };
        let model = TestModel {
            replay_frames: 3 + delay as usize,
            wants_history: true,
            ..Default::default()
        };
        let report = new_driver(
            one_episode_spec(),
            env.clone(),
            model.clone(),
            Arc::new(RecordingHooks::default()),
        )
        .with_schedule(
            rlmesh::binding::runtime::ChunkSchedule::new(4, delay, 1, None)
                .expect("a valid schedule"),
        )
        .run()
        .await
        .unwrap();
        assert_eq!(report.total_episodes, 1);
        assert_eq!(report.total_steps, 9);

        let ledger = model.ledger.lock().unwrap().clone();
        assert_eq!(ledger, expected, "delay {delay}");
        let union = delivered_steps(&ledger);
        let last = *union.last().unwrap();
        assert_eq!(union, (0..=last).collect::<Vec<_>>(), "delay {delay}");
        assert_eq!(last, [8, 7, 6, 5][delay as usize], "delay {delay}");
        assert_eq!(model.predicts.load(Ordering::SeqCst), 3, "delay {delay}");
        let delays = report
            .telemetry
            .rows
            .iter()
            .find(|row| row.metric.name == "chunk.delay");
        match delays {
            None => assert_eq!(delay, 0, "a delayed run records each chunk's delay"),
            Some(row) => {
                assert_eq!(row.count, 3, "delay {delay}");
                let expected = f64::from(delay) * 2.0 / 3.0;
                assert!((row.avg - expected).abs() < 1e-9, "delay {delay}: {row:?}");
            }
        }
    }
}

#[tokio::test]
async fn a_delayed_chunk_across_a_reset_delivers_the_reset_observation_once() {
    let env = TestEnv {
        terminal_after: 3,
        ..Default::default()
    };
    let model = TestModel {
        replay_frames: 4,
        wants_history: true,
        predict_delay: Some(Duration::from_millis(20)),
        ..Default::default()
    };
    let mut spec = one_episode_spec();
    spec.max_episodes = Some(2);
    let report = new_driver(
        spec,
        env.clone(),
        model.clone(),
        Arc::new(RecordingHooks::default()),
    )
    .with_schedule(
        rlmesh::binding::runtime::ChunkSchedule::new(3, 2, 1, None).expect("a valid schedule"),
    )
    .run()
    .await
    .unwrap();
    assert_eq!(report.total_episodes, 2);
    assert_eq!(report.total_steps, 6);

    let episodes = ledger_per_episode(&model);
    assert_eq!(episodes.len(), 2);
    assert_ne!(episodes[0].0, episodes[1].0);
    assert_eq!(episodes[0].1, vec![(vec![], (0, 1)), (vec![], (1, 1))]);
    assert_eq!(episodes[1].1, vec![(vec![], (3, 1)), (vec![], (4, 1))]);
    assert_eq!(delivered_steps(&episodes[0].1), vec![0, 1]);
    assert_eq!(delivered_steps(&episodes[1].1), vec![3, 4]);
}

#[tokio::test]
async fn a_delayed_chunk_across_a_next_step_roll_delivers_the_terminal_step_once() {
    let env = VectorTestEnv::new(vec![3]);
    let model = TestModel {
        replay_frames: 4,
        wants_history: true,
        predict_delay: Some(Duration::from_millis(20)),
        ..Default::default()
    };
    let report = new_driver(
        vector_spec(1, 2),
        env.clone(),
        model.clone(),
        Arc::new(RecordingHooks::default()),
    )
    .with_schedule(
        rlmesh::binding::runtime::ChunkSchedule::new(3, 2, 1, None).expect("a valid schedule"),
    )
    .run()
    .await
    .unwrap();
    assert_eq!(report.total_episodes, 2);

    let episodes = ledger_per_episode(&model);
    assert_eq!(episodes.len(), 2);
    assert_ne!(episodes[0].0, episodes[1].0);
    assert_eq!(
        episodes[0].1,
        vec![(vec![], (0, 0)), (vec![], (1, 0)), (vec![(2, 0)], (3, 0))]
    );
    assert_eq!(delivered_steps(&episodes[0].1), vec![0, 1, 2, 3]);
    assert_eq!(
        episodes[1].1,
        vec![(vec![], (4, 0)), (vec![], (5, 0))],
        "the new episode plans on its reset observation at step 4, then its next chunk at 5"
    );
}

#[tokio::test]
async fn a_route_without_history_carries_no_rows_and_no_step() {
    let model = TestModel {
        replay_frames: 3,
        ..Default::default()
    };
    new_driver(
        one_episode_spec(),
        TestEnv {
            terminal_after: 9,
            ..Default::default()
        },
        model.clone(),
        Arc::new(RecordingHooks::default()),
    )
    .run()
    .await
    .unwrap();
    let ledger = model.ledger.lock().unwrap().clone();
    assert!(!ledger.is_empty());
    for (rows, own) in ledger {
        assert!(rows.is_empty());
        assert_eq!(own.0, -1, "no step stamped without history");
    }
}

fn played_alone(lane: u8, length: usize, chunk: usize) -> Vec<u8> {
    played_delayed_alone(lane, length, chunk, 0)
}

fn played_delayed_alone(lane: u8, length: usize, chunk: usize, delay: usize) -> Vec<u8> {
    let mut played: Vec<u8> = Vec::new();
    let mut start = 0;
    while start < length {
        let step = if start == 0 { 0 } else { start - delay };
        let last = step.checked_sub(1).map_or(0, |previous| played[previous]);
        let observed = lane
            .wrapping_mul(50)
            .wrapping_add((step as u8).wrapping_mul(7))
            .wrapping_add(last);
        for offset in 0..chunk.min(length - start) {
            played.push(observed.wrapping_add((start - step + offset) as u8));
        }
        start += chunk;
    }
    played
}

/// What lane `lane` plays in an episode of `length` steps that reset on group tick `reset`, in a
/// vector whose lanes keep in phase: its first chunk is cut to end on the group's next replan
/// tick it can reach, and every later one ends on the group's next replan.
fn played_in_phase(
    lane: u8,
    length: usize,
    (chunk, frames): (usize, usize),
    delay: usize,
    reset: u64,
    history: bool,
) -> Vec<u8> {
    let schedule =
        rlmesh::binding::runtime::ChunkSchedule::new(chunk as u32, delay as u32, 1, None)
            .expect("a valid schedule");
    let mut runs = (schedule.first_chunk_end(reset, history, frames as u64) - reset) as usize;
    runs = runs.min(frames);
    let mut played: Vec<u8> = Vec::new();
    let (mut start, mut previous) = (0, 0);
    while start < length {
        let step = if start == 0 {
            0
        } else {
            start.saturating_sub(delay).max(previous)
        };
        let last = step.checked_sub(1).map_or(0, |before| played[before]);
        let observed = lane
            .wrapping_mul(50)
            .wrapping_add((step as u8).wrapping_mul(7))
            .wrapping_add(last);
        for offset in 0..runs.min(length - start) {
            played.push(observed.wrapping_add((start - step + offset) as u8));
        }
        previous = start;
        start += runs;
        let head = start - start.saturating_sub(delay).max(previous);
        runs = (chunk - (reset as usize + start) % chunk).min(frames - head);
    }
    played
}

/// Asserts every complete episode of every lane of `env` played its in-phase schedule; a lane's
/// episode of `length` steps resets one roll tick after the one before it ended.
fn assert_lanes_play_in_phase(
    env: &EchoVectorEnv,
    lengths: &[usize],
    chunk: (usize, usize),
    delay: usize,
) {
    assert_lanes_play_in_phase_reading(env, lengths, chunk, delay, false);
}

/// [`assert_lanes_play_in_phase`] for a model that reads observation history when `history`.
fn assert_lanes_play_in_phase_reading(
    env: &EchoVectorEnv,
    lengths: &[usize],
    chunk: (usize, usize),
    delay: usize,
    history: bool,
) {
    for (lane, &length) in lengths.iter().enumerate() {
        let mut complete = 0;
        for (index, episode) in env.lane_played(lane).into_iter().enumerate() {
            if episode.len() != length {
                continue;
            }
            complete += 1;
            let reset = (index * (length + 1)) as u64;
            assert_eq!(
                episode,
                played_in_phase(lane as u8, length, chunk, delay, reset, history),
                "lane {lane}, episode {index}, delay {delay}"
            );
        }
        assert!(complete >= 2, "lane {lane} rolled at least once");
    }
}

#[tokio::test]
async fn a_lockstep_vectors_lanes_replan_together_and_a_reset_lane_joins_at_the_next_replan() {
    let lengths = [4, 7, 5];
    let chunk = 3;
    let env = EchoVectorEnv::new(0, lengths.to_vec());
    let model = EchoModel {
        chunk,
        ..Default::default()
    };
    echo_run(env.clone(), model.clone(), 12).await;
    assert_lanes_play_in_phase(&env, &lengths, (chunk, chunk), 0);
    let rows = model.rows.lock().unwrap().clone();
    let together = rows.iter().filter(|&&rows| rows == lengths.len()).count();
    assert!(
        together >= 4,
        "the lanes still replan together long after their episodes drift apart: {rows:?}"
    );
}

fn assert_each_episode_plans_on_its_own_observations(
    env: &EchoVectorEnv,
    lane: usize,
    length: usize,
    chunk: usize,
) {
    let episodes = env.lane_played(lane);
    let complete: Vec<&Vec<u8>> = episodes.iter().filter(|e| e.len() == length).collect();
    assert!(
        complete.len() >= 3,
        "lane {lane} rolled at least twice: {episodes:?}"
    );
    let reset_observation = (lane as u8).wrapping_mul(50);
    for (index, episode) in complete.iter().enumerate() {
        assert_eq!(
            episode[0], reset_observation,
            "lane {lane}, episode {index}: its first action comes from a plan on its own reset \
             observation, not the rest of a chunk planned on the previous episode's final one: \
             {episodes:?}"
        );
        assert_eq!(
            **episode,
            played_alone(lane as u8, length, chunk),
            "lane {lane}, episode {index}"
        );
    }
}

#[tokio::test]
async fn a_single_lane_next_step_route_replans_on_each_new_episode() {
    let (length, chunk) = (4, 3);
    let env = EchoVectorEnv::new(0, vec![length]);
    let model = EchoModel {
        chunk,
        ..Default::default()
    };
    echo_run(env.clone(), model, 4).await;
    assert_each_episode_plans_on_its_own_observations(&env, 0, length, chunk);
}

#[tokio::test]
async fn a_lane_endpoint_replans_each_lane_on_its_new_episode() {
    let (lengths, chunk) = ([4, 5], 3);
    let env = EchoVectorEnv::new(0, lengths.to_vec());
    let model = EchoModel {
        chunk,
        ..Default::default()
    };
    echo_run_with(env.clone(), model.clone(), 8, true).await;
    assert!(
        model.rows.lock().unwrap().iter().all(|&rows| rows == 1),
        "a lane endpoint predicts one lane at a time"
    );
    for (lane, &length) in lengths.iter().enumerate() {
        assert_each_episode_plans_on_its_own_observations(&env, lane, length, chunk);
    }
}

#[tokio::test]
async fn a_lockstep_vector_shows_each_episode_every_step_once_in_order() {
    let model = EchoModel {
        chunk: 3,
        wants_history: true,
        ..Default::default()
    };
    echo_run(EchoVectorEnv::new(0, vec![4, 7, 5]), model.clone(), 12).await;

    let shown = model.shown.lock().unwrap().clone();
    let mut episodes: Vec<(String, Vec<i64>)> = Vec::new();
    for (episode, step, byte) in shown {
        match episodes.iter_mut().find(|(id, _)| *id == episode) {
            Some((_, steps)) => steps.push(step),
            None => {
                assert!(
                    [0, 50, 100].contains(&byte),
                    "episode {episode} is first shown its reset observation, got {byte}"
                );
                episodes.push((episode, vec![step]));
            }
        }
    }
    assert!(episodes.len() >= 6);
    for (episode, steps) in episodes {
        let first = steps[0];
        let consecutive: Vec<i64> = (first..first + steps.len() as i64).collect();
        assert_eq!(steps, consecutive, "episode {episode}");
    }
}

#[tokio::test]
async fn a_delayed_lockstep_vectors_lanes_replan_together() {
    let lengths = [4, 7, 5];
    let chunk = 3;
    for delay in 1..=3 {
        let env = EchoVectorEnv::new(0, lengths.to_vec());
        let model = EchoModel {
            chunk,
            ..Default::default()
        };
        echo_run_delayed(env.clone(), model.clone(), 12, false, delay as u32).await;
        assert_lanes_play_in_phase(&env, &lengths, (chunk, chunk + delay), delay);
        let rows = model.rows.lock().unwrap().clone();
        assert!(
            rows.iter().filter(|&&rows| rows == lengths.len()).count() >= 4,
            "delay {delay}: the lanes replan together: {rows:?}"
        );
    }
}

#[tokio::test]
async fn a_delayed_history_lane_whose_first_chunk_cannot_reach_the_replan_joins_at_the_next() {
    let lengths = [4, 7, 5];
    let chunk = 4;
    let delay = 2;
    let env = EchoVectorEnv::new(0, lengths.to_vec());
    let model = EchoModel {
        chunk,
        wants_history: true,
        ..Default::default()
    };
    let clock = (chunk as u32, delay as u32);
    echo_run_scheduled(env.clone(), model.clone(), 12, false, clock).await;
    let schedule = rlmesh::binding::runtime::ChunkSchedule::new(clock.0, clock.1, 1, None).unwrap();
    assert!(
        (0..8).any(|reset| !schedule.first_chunk_end(reset, true, 4).is_multiple_of(4)),
        "a chunk of 4 falls short of the replan after some reset"
    );
    assert_lanes_play_in_phase_reading(&env, &lengths, (chunk, chunk), delay, true);
    let mut shown: std::collections::BTreeMap<String, Vec<i64>> = Default::default();
    for (episode, step, _) in model.shown.lock().unwrap().iter() {
        shown.entry(episode.clone()).or_default().push(*step);
    }
    for (episode, steps) in shown {
        let mut seen = steps.clone();
        seen.dedup();
        assert_eq!(
            seen, steps,
            "episode {episode} is shown no step twice: {steps:?}"
        );
        assert!(steps.windows(2).all(|pair| pair[0] < pair[1]), "{steps:?}");
    }
}

#[tokio::test]
async fn a_delayed_lane_endpoint_plays_what_each_lane_would_play_alone() {
    let (lengths, chunk, delay) = ([4, 5], 3, 2);
    let env = EchoVectorEnv::new(0, lengths.to_vec());
    let model = EchoModel {
        chunk,
        ..Default::default()
    };
    echo_run_delayed(env.clone(), model, 8, true, delay as u32).await;
    for (lane, &length) in lengths.iter().enumerate() {
        let complete: Vec<Vec<u8>> = env
            .lane_played(lane)
            .into_iter()
            .filter(|episode| episode.len() == length)
            .collect();
        assert!(complete.len() >= 2, "lane {lane} rolled at least once");
        for episode in complete {
            assert_eq!(
                episode,
                played_delayed_alone(lane as u8, length, chunk, delay),
                "lane {lane}"
            );
        }
    }
}

#[tokio::test]
async fn a_delayed_lockstep_vector_shows_each_episode_every_step_once_in_order() {
    let model = EchoModel {
        chunk: 3,
        wants_history: true,
        ..Default::default()
    };
    echo_run_delayed(
        EchoVectorEnv::new(0, vec![4, 7, 5]),
        model.clone(),
        12,
        false,
        2,
    )
    .await;
    let shown = model.shown.lock().unwrap().clone();
    let mut episodes: Vec<(String, Vec<i64>)> = Vec::new();
    for (episode, step, _) in shown {
        match episodes.iter_mut().find(|(id, _)| *id == episode) {
            Some((_, steps)) => steps.push(step),
            None => episodes.push((episode, vec![step])),
        }
    }
    assert!(episodes.len() >= 6);
    for (episode, steps) in episodes {
        let first = steps[0];
        let consecutive: Vec<i64> = (first..first + steps.len() as i64).collect();
        assert_eq!(steps, consecutive, "episode {episode}");
    }
}

#[tokio::test]
async fn an_inference_delay_overlaps_predict_with_replay_and_keeps_the_ledger() {
    let env = TestEnv {
        terminal_after: 6,
        ..Default::default()
    };
    let model = TestModel {
        replay_frames: 4,
        predict_delay: Some(Duration::from_millis(20)),
        ..Default::default()
    };
    let hooks = Arc::new(RecordingHooks::default());
    let spec = one_episode_spec();

    let report = new_driver(spec, env.clone(), model.clone(), hooks.clone())
        .with_schedule(
            rlmesh::binding::runtime::ChunkSchedule::new(3, 2, 1, None).expect("a valid schedule"),
        )
        .run()
        .await
        .unwrap();

    assert_eq!(report.total_steps, 6, "env advanced a full 6-step episode");
    assert_eq!(report.total_episodes, 1);
    assert_eq!(
        env.step_count.load(Ordering::SeqCst),
        6,
        "env stepped every step, replay or not",
    );
    assert_eq!(
        hooks.emitted_observations.lock().unwrap().len(),
        6,
        "observation emitted every step, including replay steps",
    );
    assert_eq!(hooks.actions.load(Ordering::SeqCst), 6);
    let predicts = model.predicts.load(Ordering::SeqCst);
    assert!(
        (2..=3).contains(&predicts),
        "expected 2 chunk predicts (+ at most 1 speculative tail), got {predicts}",
    );
}

#[tokio::test]
async fn an_inference_delay_discards_the_chunk_in_flight_across_episode_boundaries() {
    let env = TestEnv {
        terminal_after: 3,
        ..Default::default()
    };
    let model = TestModel {
        replay_frames: 4,
        predict_delay: Some(Duration::from_millis(20)),
        ..Default::default()
    };
    let hooks = Arc::new(RecordingHooks::default());
    let mut spec = one_episode_spec();
    spec.max_episodes = Some(2);

    let report = new_driver(spec, env.clone(), model.clone(), hooks.clone())
        .with_schedule(
            rlmesh::binding::runtime::ChunkSchedule::new(3, 2, 1, None).expect("a valid schedule"),
        )
        .run()
        .await
        .unwrap();

    assert_eq!(report.total_episodes, 2);
    assert_eq!(report.total_steps, 6);
    let seen = model.seen_observations.lock().unwrap();
    assert!(
        seen.len() >= 2,
        "at least one fresh plan per episode, got {}",
        seen.len()
    );
}

#[tokio::test]
async fn a_leftover_chunk_frame_never_crosses_an_episode_boundary() {
    let env = TestEnv {
        terminal_after: 1,
        ..Default::default()
    };
    let model = TestModel {
        replay_frames: 2,
        ..Default::default()
    };
    let hooks = Arc::new(RecordingHooks::default());
    let mut spec = one_episode_spec();
    spec.max_episodes = Some(3);

    let report = new_driver(spec, env, model.clone(), hooks)
        .run()
        .await
        .unwrap();

    assert_eq!(report.total_episodes, 3);
    assert_eq!(report.total_steps, 3);
    let ledger = model.ledger.lock().expect("ledger poisoned").clone();
    assert_eq!(ledger, vec![(vec![], (-1, 1)); 3]);
}

#[tokio::test]
async fn a_leftover_chunk_frame_never_crosses_a_next_step_autoreset() {
    let env = VectorTestEnv::new(vec![1]);
    let model = TestModel {
        replay_frames: 2,
        ..Default::default()
    };
    let hooks = Arc::new(RecordingHooks::default());

    let report = new_driver(vector_spec(1, 3), env, model.clone(), hooks)
        .run()
        .await
        .unwrap();

    assert_eq!(report.total_episodes, 3);
    let lifecycle = model
        .lifecycle
        .lock()
        .expect("lifecycle lock poisoned")
        .clone();
    let mut planned: Vec<(String, usize)> = Vec::new();
    for (_, ids) in lifecycle.iter().filter(|(call, _)| *call == "predict") {
        let id = ids.join(",");
        match planned.last_mut() {
            Some((last, count)) if *last == id => *count += 1,
            _ => planned.push((id, 1)),
        }
    }
    let counts: Vec<usize> = planned.iter().map(|(_, count)| *count).collect();
    assert_eq!(
        counts,
        [2, 2, 1],
        "each episode plans on its reset observation, and again on the final one the env rolls \
         past; none acts on a frame planned in the episode before: {lifecycle:?}"
    );
}

/// Answers call `n` (from 1) with the chunk `10n, 10n + 1, ...` on every row, and records the
/// observation bytes each call read.
#[derive(Clone, Default)]
struct CallModel {
    chunk: usize,
    calls: Arc<Mutex<Vec<Vec<u8>>>>,
}

#[async_trait]
impl rlmesh::binding::model::ModelHandler for CallModel {
    async fn predict(
        &mut self,
        observation: rlmesh::binding::model::ModelObservation,
    ) -> rlmesh::Result<Vec<SpaceValue>> {
        Ok(self.predict_chunked(observation).await?.actions)
    }

    async fn predict_chunked(
        &mut self,
        observation: rlmesh::binding::model::ModelObservation,
    ) -> rlmesh::Result<rlmesh::binding::model::PredictFrames> {
        let read = observation
            .observation
            .as_ref()
            .and_then(|leaves| leaves.first())
            .expect("an observation leaf")
            .to_vec();
        let mut calls = self.calls.lock().expect("call recorder poisoned");
        calls.push(read);
        let base = 10 * calls.len() as u8;
        let frame = |offset: usize| vec![action(base + offset as u8); observation.num_envs];
        Ok(rlmesh::binding::model::PredictFrames {
            actions: frame(0),
            replay: (1..self.chunk).map(frame).collect(),
        })
    }
}

#[tokio::test]
async fn a_delay_equal_to_the_horizon_predicts_twice_from_the_reset_observation() {
    for lanes in [1, 2] {
        let env = EchoVectorEnv::new(0, vec![7; lanes]);
        let model = CallModel {
            chunk: 6,
            ..Default::default()
        };
        let spec = vector_spec(lanes, lanes as u64);
        let contract = contract(&spec);
        rlmesh::binding::runtime::RuntimeDriver::new(
            spec,
            env.clone(),
            model.clone(),
            contract,
            Arc::new(RecordingHooks::default()),
        )
        .with_schedule(
            rlmesh::binding::runtime::ChunkSchedule::new(3, 3, 1, None).expect("a valid schedule"),
        )
        .run()
        .await
        .unwrap();
        let reset: Vec<u8> = (0..lanes as u8).map(|lane| lane * 50).collect();
        let at_step_3: Vec<u8> = (0..lanes as u8).map(|lane| lane * 50 + 21 + 12).collect();
        let calls = model.calls.lock().unwrap().clone();
        assert_eq!(
            calls[..3],
            [reset.clone(), reset, at_step_3],
            "{lanes} lane(s): the chunks starting at 0 and 3 both read the reset observation"
        );
        for lane in 0..lanes {
            assert_eq!(
                env.lane_played(lane)[0],
                vec![10, 11, 12, 23, 24, 25, 33],
                "{lanes} lane(s), lane {lane}: the second call's chunk plays from step 3, with \
                 the action it computed for step 3"
            );
        }
    }
}

async fn drive_at_horizon_4(
    wants_history: bool,
    delay: u32,
) -> (
    Result<rlmesh::binding::runtime::RuntimeReport, rlmesh::binding::runtime::RuntimeError>,
    TestModel,
) {
    let model = TestModel {
        replay_frames: 3 + delay as usize,
        wants_history,
        ..Default::default()
    };
    let result = new_driver(
        one_episode_spec(),
        TestEnv {
            terminal_after: 9,
            ..Default::default()
        },
        model.clone(),
        Arc::new(RecordingHooks::default()),
    )
    .with_schedule(
        rlmesh::binding::runtime::ChunkSchedule::new(4, delay, 1, None).expect("a valid schedule"),
    )
    .run()
    .await;
    (result, model)
}

#[tokio::test]
async fn a_history_route_driven_directly_refuses_a_delay_equal_to_the_horizon() {
    let (refused, model) = drive_at_horizon_4(true, 4).await;
    let refused = refused.expect_err("a history route at a delay equal to the horizon");
    assert!(
        matches!(
            refused,
            rlmesh::binding::runtime::RuntimeError::InvalidSpec(_)
        ),
        "{refused}"
    );
    assert!(
        refused.to_string().ends_with(
            "latency=4 ticks equals replan_every=4 ticks and the model reads observation \
             history: an episode's second chunk would be computed from the reset observation \
             its first chunk read, which a model that reads history cannot take twice; use a \
             latency below 4 ticks"
        ),
        "{refused}"
    );
    assert_eq!(model.predicts.load(Ordering::SeqCst), 0);

    let (below, model) = drive_at_horizon_4(true, 3).await;
    let below = below.expect("a history route one step below the horizon");
    assert_eq!((below.total_episodes, below.total_steps), (1, 9));
    assert_eq!(
        *model.ledger.lock().unwrap(),
        [
            (vec![], (0, 1)),
            (vec![], (1, 1)),
            (vec![(2, 2), (3, 3), (4, 4)], (5, 5)),
        ]
    );

    let (bare, model) = drive_at_horizon_4(false, 4).await;
    let bare = bare.expect("a route without history at a delay equal to the horizon");
    assert_eq!((bare.total_episodes, bare.total_steps), (1, 9));
    assert_eq!(model.predicts.load(Ordering::SeqCst), 4);
    let seen = model.seen_observations.lock().unwrap();
    assert_eq!(seen[0], seen[1]);
}

#[tokio::test]
async fn a_scheduled_driver_runs_only_the_cadence_of_a_longer_chunk() {
    let model = TestModel {
        replay_frames: 3,
        wants_history: true,
        ..Default::default()
    };
    let report = new_driver(
        one_episode_spec(),
        TestEnv {
            terminal_after: 6,
            ..Default::default()
        },
        model.clone(),
        Arc::new(RecordingHooks::default()),
    )
    .with_schedule(
        rlmesh::binding::runtime::ChunkSchedule::new(2, 1, 1, Some(4)).expect("a valid schedule"),
    )
    .run()
    .await
    .unwrap();
    assert_eq!(report.total_steps, 6);
    let steps: Vec<(Vec<i64>, i64)> = model
        .ledger
        .lock()
        .unwrap()
        .iter()
        .map(|(rows, own)| (rows.iter().map(|row| row.0).collect(), own.0))
        .collect();
    assert_eq!(
        steps,
        vec![(vec![], 0), (vec![], 1), (vec![2], 3), (vec![4], 5)],
        "each 4-action chunk runs 2 actions, and the next is read 1 tick before it takes effect"
    );
}

#[tokio::test]
async fn a_model_that_keeps_its_frames_by_step_sees_only_the_frames_each_lane_ran() {
    let lengths = [4, 7, 5];
    let chunk = 3;
    for (subset_step, delay) in [(false, 0), (false, 1), (true, 0), (true, 1)] {
        let env = EchoVectorEnv::new(0, lengths.to_vec());
        let model = EchoModel {
            chunk,
            surplus: 2,
            wants_history: true,
            ..Default::default()
        };
        echo_run_delayed(env.clone(), model.clone(), 12, subset_step, delay).await;
        let mut kept: Vec<Vec<u8>> = model
            .ledger
            .lock()
            .unwrap()
            .values()
            .map(|frames| frames.values().copied().collect())
            .collect();
        let mut checked = 0;
        for (lane, &length) in lengths.iter().enumerate() {
            for episode in env.lane_played(lane) {
                if episode.len() != length {
                    continue;
                }
                checked += 1;
                let Some(at) = kept.iter().position(|frames| frames.starts_with(&episode)) else {
                    panic!(
                        "subset_step {subset_step}, delay {delay}, lane {lane}: the model keeps \
                         the frames the lane ran, {episode:?}, by step: {kept:?}"
                    );
                };
                kept.remove(at);
            }
        }
        assert!(checked >= 6, "every lane rolled");
    }
}

#[tokio::test]
async fn a_history_models_first_chunk_no_longer_than_the_latency_fails_naming_both() {
    for (lengths, subset_step) in [(vec![5], false), (vec![5, 6], true), (vec![5, 6], false)] {
        let env = EchoVectorEnv::new(0, lengths.clone());
        let model = EchoModel {
            chunk: 1,
            wants_history: true,
            ..Default::default()
        };
        let spec = RuntimeSessionSpec {
            subset_step,
            ..vector_spec(lengths.len(), 4)
        };
        let contract = contract(&spec);
        let failed = rlmesh::binding::runtime::RuntimeDriver::new(
            spec,
            env,
            model,
            contract,
            Arc::new(RecordingHooks::default()),
        )
        .with_history(true)
        .with_schedule(rlmesh::binding::runtime::ChunkSchedule::new(4, 2, 1, None).unwrap())
        .run()
        .await
        .unwrap_err()
        .to_string();
        assert!(
            failed.contains("returned 1 actions for an episode's first chunk at a latency of 2"),
            "lanes {lengths:?}, subset_step {subset_step}: {failed}"
        );
    }
}

#[tokio::test]
async fn a_model_that_cannot_take_chunk_starts_is_refused_before_the_first_reset() {
    let lengths = [4, 7, 5];
    let env = EchoVectorEnv::new(0, lengths.to_vec());
    let model = EchoModel {
        chunk: 3,
        wants_history: true,
        ignores_starts: true,
        ..Default::default()
    };
    let spec = vector_spec(lengths.len(), 6);
    let contract = contract(&spec);
    let hooks = Arc::new(RecordingHooks::default());
    let refused = rlmesh::binding::runtime::RuntimeDriver::new(
        spec,
        env.clone(),
        model.clone(),
        contract,
        hooks,
    )
    .with_history(true)
    .with_schedule(rlmesh::binding::runtime::ChunkSchedule::new(3, 0, 1, None).unwrap())
    .run()
    .await
    .unwrap_err()
    .to_string();
    assert!(refused.contains("model.chunk_starts"), "{refused}");
    assert!(model.rows.lock().unwrap().is_empty(), "no predict");
    assert!(
        (0..lengths.len()).all(|lane| env.lane_played(lane).is_empty()),
        "no reset, no step"
    );
}

#[tokio::test]
async fn a_lane_that_rolls_in_phase_never_brings_back_the_episode_the_driver_evicted() {
    let lengths = [2, 7, 5];
    for delay in [0, 1] {
        let env = EchoVectorEnv::new(0, lengths.to_vec());
        let model = EchoModel {
            chunk: 4,
            wants_history: true,
            ..Default::default()
        };
        echo_run_delayed(env.clone(), model.clone(), 12, false, delay).await;
        assert!(
            model.evicted.lock().unwrap().len() >= 6,
            "delay {delay}: the lanes rolled"
        );
        assert_eq!(
            *model.revived.lock().unwrap(),
            Vec::<String>::new(),
            "delay {delay}: no predict carries an evicted episode"
        );
    }
}

#[tokio::test]
async fn every_lane_runs_only_the_cadence_of_a_longer_chunk() {
    let lengths = [4, 7, 5];
    let chunk = 3;
    for (subset_step, delay) in [(false, 0), (false, 2), (true, 0), (true, 2)] {
        let env = EchoVectorEnv::new(0, lengths.to_vec());
        let model = EchoModel {
            chunk,
            surplus: 2,
            ..Default::default()
        };
        echo_run_delayed(env.clone(), model, 12, subset_step, delay as u32).await;
        if !subset_step {
            assert_lanes_play_in_phase(&env, &lengths, (chunk, chunk + 2), delay);
            continue;
        }
        for (lane, &length) in lengths.iter().enumerate() {
            let complete: Vec<Vec<u8>> = env
                .lane_played(lane)
                .into_iter()
                .filter(|episode| episode.len() == length)
                .collect();
            assert!(complete.len() >= 2, "lane {lane} rolled at least once");
            for episode in complete {
                assert_eq!(
                    episode,
                    played_delayed_alone(lane as u8, length, chunk, delay),
                    "lane {lane}, subset_step {subset_step}, delay {delay}"
                );
            }
        }
    }
}

#[tokio::test]
async fn a_history_route_at_the_largest_cadence_delivers_every_row_of_a_chunk() {
    let max = rlmesh::binding::runtime::MAX_REPLAN_EVERY;
    for lanes in [1, 2] {
        let model = TestModel {
            replay_frames: max as usize - 1,
            wants_history: true,
            ..Default::default()
        };
        let schedule = rlmesh::binding::runtime::ChunkSchedule::new(max, 0, 1, None)
            .expect("a valid schedule");
        let hooks = Arc::new(RecordingHooks::default());
        let report = if lanes == 1 {
            new_driver(
                one_episode_spec(),
                TestEnv {
                    terminal_after: max as usize + 10,
                    ..Default::default()
                },
                model.clone(),
                hooks,
            )
            .with_schedule(schedule)
            .run()
            .await
        } else {
            new_driver(
                vector_spec(lanes, lanes as u64),
                VectorTestEnv::new(vec![max as usize + 10; lanes]),
                model.clone(),
                hooks,
            )
            .with_schedule(schedule)
            .run()
            .await
        };
        report.unwrap_or_else(|err| panic!("{lanes} lanes: {err}"));
        let ledger = model.ledger.lock().unwrap().clone();
        let (rows, own) = &ledger[1];
        assert_eq!(own.0, i64::from(max), "{lanes} lanes");
        assert_eq!(
            rows.iter().map(|row| row.0).collect::<Vec<_>>(),
            (1..i64::from(max)).collect::<Vec<_>>(),
            "{lanes} lanes"
        );
    }
}
