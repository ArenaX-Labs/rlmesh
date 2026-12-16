use super::*;

#[tokio::test]
async fn driver_runs_one_episode_and_closes_terminal_route() {
    let env = TestEnv::default();
    let model = TestModel::default();
    let hooks = Arc::new(RecordingHooks::default());

    let report = new_driver(
        one_episode_spec(),
        env.clone(),
        model.clone(),
        hooks.clone(),
    )
    .run()
    .await
    .unwrap();

    assert_eq!(report.total_steps, 1);
    assert_eq!(report.total_episodes, 1);
    let completed = hooks.completed_ids();
    assert_eq!(completed.len(), 1);
    assert_eq!(
        hooks.events_for(&completed[0]),
        ["started", "observation", "step", "completed"]
    );
    let predict_rpc = report
        .telemetry
        .rows
        .iter()
        .find(|row| row.source.op == "model.predict" && row.metric.name == "rpc.total")
        .expect("model.predict rpc.total recorded");
    assert_eq!(predict_rpc.count, 1);
    for metric in ["request.bytes", "response.bytes"] {
        assert!(
            report
                .telemetry
                .rows
                .iter()
                .any(|row| row.source.op == "model.predict" && row.metric.name == metric),
            "model.predict {metric} recorded",
        );
    }
    let round = report
        .telemetry
        .rows
        .iter()
        .find(|row| row.source.op == "runner.round" && row.metric.name == "rpc.total")
        .expect("runner.round rpc.total recorded");
    assert_eq!(round.count, 1);
    assert!(
        round.avg >= predict_rpc.avg,
        "round wall ({}) must cover the predict RPC it contains ({})",
        round.avg,
        predict_rpc.avg,
    );
    assert!(env.closed.load(Ordering::SeqCst));
    assert!(model.closed.load(Ordering::SeqCst));
    assert_eq!(hooks.actions.load(Ordering::SeqCst), 1);
    assert_eq!(
        *hooks.step_infos.lock().unwrap(),
        vec![Some(info_map("phase", "step"))]
    );
    assert_eq!(
        *hooks.step_flags.lock().unwrap(),
        vec![(vec![true], vec![false], vec![false])]
    );
    assert_eq!(
        hooks
            .emitted_observations
            .lock()
            .unwrap()
            .iter()
            .map(|emitted| emitted.infos.clone())
            .collect::<Vec<_>>(),
        vec![Some(info_map("phase", "reset"))]
    );
    assert_eq!(hooks.ended.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn model_predict_timeout_fails_session() {
    let env = TestEnv::default();
    let model = TestModel {
        predict_delay: Some(Duration::from_millis(50)),
        ..Default::default()
    };
    let hooks = Arc::new(RecordingHooks::default());
    let mut spec = one_episode_spec();
    spec.limits.model_predict_timeout = Duration::from_millis(5);

    let error = new_driver(spec, env, model, hooks.clone())
        .run()
        .await
        .unwrap_err();

    assert!(matches!(
        error,
        RuntimeError::OperationTimeout {
            operation: "model.predict",
            ..
        }
    ));
    assert_eq!(hooks.failed.load(Ordering::SeqCst), 1);
    assert_eq!(
        hooks.telemetry_sessions.load(Ordering::SeqCst),
        1,
        "exactly one final session push on an aborted run (epilogue, not ticker)",
    );
    assert!(
        hooks.telemetry_session_rows.load(Ordering::SeqCst) >= 1,
        "final session snapshot must carry the pre-timeout reset telemetry",
    );
}

#[tokio::test]
async fn zero_telemetry_window_disables_streaming_but_still_delivers_final() {
    let env = TestEnv {
        terminal_after: 1,
        ..Default::default()
    };
    let model = TestModel::default();
    let hooks = Arc::new(RecordingHooks::default());
    let mut spec = one_episode_spec();
    spec.limits.telemetry_window = Duration::ZERO;

    let report = new_driver(spec, env, model, hooks.clone())
        .run()
        .await
        .unwrap();

    assert_eq!(hooks.telemetry_windows.load(Ordering::SeqCst), 0);
    assert_eq!(hooks.telemetry_sessions.load(Ordering::SeqCst), 1);
    assert!(hooks.telemetry_session_rows.load(Ordering::SeqCst) >= 1);
    assert!(
        report
            .telemetry
            .rows
            .iter()
            .any(|row| row.source.op == "model.predict" && row.metric.name == "rpc.total"),
    );
}

async fn threaded_seeds(spec: RuntimeSessionSpec, hooks: Arc<RecordingHooks>) -> Vec<Vec<i64>> {
    let env = TestEnv::default();
    new_driver(spec, env.clone(), TestModel::default(), hooks)
        .run()
        .await
        .expect("the seeded route completes");
    env.reset_seeds
        .lock()
        .expect("reset seed recorder lock poisoned")
        .clone()
}

#[tokio::test]
async fn base_seed_episodes_are_paired_across_models_and_shards() {
    let mut spec = one_episode_spec();
    spec.base_seed = Some(1234);
    spec.max_episodes = Some(2);

    let hooks = Arc::new(RecordingHooks::default());
    let seeds = threaded_seeds(spec.clone(), hooks.clone()).await;
    let derived: Vec<Vec<i64>> = (0..2)
        .map(|slot| {
            vec![rlmesh::binding::runtime::episode_seed(
                1234,
                "TestEnv-v0",
                slot,
            )]
        })
        .collect();
    assert_eq!(seeds, derived);
    let seeded: Vec<Option<i64>> = seeds.iter().map(|seeds| Some(seeds[0])).collect();
    assert_eq!(*hooks.started_seeds.lock().unwrap(), seeded);
    assert_eq!(*hooks.completed_seeds.lock().unwrap(), seeded);

    let other_model = RuntimeSessionSpec {
        session_id: "session-2".to_string(),
        model_component_id: "model-2".to_string(),
        ..spec.clone()
    };
    assert_eq!(threaded_seeds(other_model, Arc::default()).await, seeds);

    let mut sharded = Vec::new();
    for base in 0..2 {
        let shard = RuntimeSessionSpec {
            max_episodes: Some(1),
            trial_index_base: Some(base),
            ..spec.clone()
        };
        sharded.extend(threaded_seeds(shard, Arc::default()).await);
    }
    assert_eq!(sharded, seeds);
}

#[tokio::test]
async fn cancellation_reason_is_threaded_from_caller() {
    use tokio_util::sync::CancellationToken;

    for given in [Some("operator requested shutdown"), None] {
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let driver = new_driver(
            one_episode_spec(),
            TestEnv::default(),
            TestModel::default(),
            Arc::new(RecordingHooks::default()),
        );
        let error = match given {
            Some(reason) => {
                driver
                    .run_with_cancellation_reason(cancellation, reason)
                    .await
            }
            None => driver.run_with_cancellation(cancellation).await,
        }
        .unwrap_err();

        let RuntimeError::RouteCancelled { reason, .. } = error else {
            panic!("expected RouteCancelled, got {error:?}");
        };
        match given {
            Some(given) => assert_eq!(reason, given),
            None => assert!(
                !reason.contains("sibling"),
                "default reason should not fabricate a sibling-route failure: {reason}"
            ),
        }
    }
}

#[tokio::test]
async fn observation_emitted_carries_what_the_model_receives() {
    const MARKER: u8 = 0xAB;
    let env = TestEnv {
        terminal_after: 2,
        ..Default::default()
    };
    let model = TestModel::default();
    let hooks = Arc::new(RecordingHooks {
        observation_marker: Some(MARKER),
        ..Default::default()
    });

    new_driver(one_episode_spec(), env, model.clone(), hooks.clone())
        .run()
        .await
        .unwrap();

    let emitted = hooks
        .emitted_observations
        .lock()
        .expect("emitted observation recorder lock poisoned")
        .clone();

    assert_eq!(emitted.len(), 2, "emitted: {emitted:?}");
    for emitted in &emitted {
        let raw = emitted.raw_observation.as_ref().expect("a transform ran");
        assert_eq!(emitted.observation, [&[MARKER][..], raw].concat());
    }
    let seen = model
        .seen_observations
        .lock()
        .expect("model observation recorder lock poisoned")
        .clone();
    assert_eq!(
        seen,
        emitted
            .iter()
            .map(|emitted| emitted.observation.clone())
            .collect::<Vec<_>>()
    );
}
