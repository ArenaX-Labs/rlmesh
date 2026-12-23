use super::*;

#[tokio::test]
async fn an_endless_episode_under_next_step_fails_at_the_default_bound() {
    let env = VectorTestEnv::new(vec![1, usize::MAX]);
    let mut spec = vector_spec(2, 3);
    spec.driver_defaults.default_max_episode_steps = 3;
    let error = tokio::time::timeout(
        Duration::from_secs(60),
        new_driver(
            spec,
            env,
            TestModel::default(),
            Arc::new(RecordingHooks::default()),
        )
        .run(),
    )
    .await
    .expect("the default bound ends the run")
    .expect_err("an episode the env never ends fails the run");
    let message = error.to_string();
    assert!(
        message.contains("lane 1") && message.contains(" 3 steps"),
        "{message}"
    );
}

#[derive(Clone, Default)]
struct NeverSucceedsEnv;

#[async_trait]
impl RuntimeEnv for NeverSucceedsEnv {
    async fn reset(&mut self, _request: EnvResetRequest) -> Result<RuntimeEnvReset, RuntimeError> {
        Ok(RuntimeEnvReset {
            observation: vec![payload([0])],
            infos: None,
            endpoint_total_ns: None,
            phases: EndpointPhases::default(),
        })
    }

    async fn step(&mut self, _request: EnvStepRequest) -> Result<RuntimeEnvStep, RuntimeError> {
        let infos = meta_map("is_success", MetaValue::Bool(false));
        Ok(RuntimeEnvStep {
            observation: vec![payload([0])],
            rewards: vec![1.0],
            terminated: vec![false],
            truncated: vec![false],
            infos: Some(infos),
            endpoint_total_ns: None,
            phases: EndpointPhases::default(),
        })
    }

    async fn close(&mut self, _timeout: Duration) -> Result<(), String> {
        Ok(())
    }
}

#[tokio::test]
async fn a_runtime_capped_episode_keeps_the_last_step_success() {
    let spec = RuntimeSessionSpec {
        max_episode_steps: Some(1),
        ..one_episode_spec()
    };
    let report = new_driver(
        spec,
        NeverSucceedsEnv,
        TestModel::default(),
        Arc::new(RecordingHooks::default()),
    )
    .run()
    .await
    .unwrap();

    assert_eq!(report.episodes.len(), 1);
    let episode = &report.episodes[0];
    assert!(episode.truncated && !episode.terminated);
    assert_eq!(episode.success, Some(false));
}
