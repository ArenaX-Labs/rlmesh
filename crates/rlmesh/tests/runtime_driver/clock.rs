use super::*;

#[tokio::test(start_paused = true)]
async fn max_episode_seconds_truncates_an_episode_on_the_step_that_reaches_it() {
    let mut spec = one_episode_spec();
    spec.env_contract.autoreset_mode = rlmesh_spaces::AutoresetMode::Disabled;
    spec.max_episode_seconds = Some(3.0);
    let env = TestEnv {
        terminal_after: 100,
        step_delay: Some(Duration::from_secs(1)),
        ..Default::default()
    };
    let started = tokio::time::Instant::now();
    let report = new_driver(
        spec,
        env.clone(),
        TestModel::default(),
        Arc::new(RecordingHooks::default()),
    )
    .run()
    .await
    .unwrap();

    assert_eq!(env.step_count.load(Ordering::SeqCst), 3);
    assert_eq!(started.elapsed(), Duration::from_secs(3));
    let [episode] = report.episodes.as_slice() else {
        panic!("one episode: {:?}", report.episodes)
    };
    assert_eq!(
        (episode.step_count, episode.terminated, episode.truncated),
        (3, false, true)
    );
    assert_eq!(episode.duration_ms, 3_000);
}

#[tokio::test(start_paused = true)]
async fn step_timings_read_the_virtual_clock_exactly() {
    let env = TestEnv {
        terminal_after: 2,
        step_delay: Some(Duration::from_millis(250)),
        ..Default::default()
    };
    let model = TestModel {
        predict_delay: Some(Duration::from_millis(125)),
        ..Default::default()
    };
    let hooks = Arc::new(RecordingHooks::default());
    let report = new_driver(one_episode_spec(), env, model, hooks.clone())
        .run()
        .await
        .unwrap();

    assert_eq!(
        *hooks.step_timings.lock().unwrap(),
        [(125.0, 250.0), (125.0, 250.0)]
    );
    let episode = &report.episodes[0];
    assert_eq!(
        (episode.predict_ms, episode.step_ms),
        (Some(125.0), Some(250.0))
    );
    assert_eq!(episode.duration_ms, 750);
}
