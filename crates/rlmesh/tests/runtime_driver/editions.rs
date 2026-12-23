use rlmesh::binding::runtime::DriverDefaults;

use super::*;

fn published() -> DriverDefaults {
    let mut defaults = DriverDefaults::unpublished();
    defaults.default_max_episode_steps = 3;
    defaults.trial_index_option_key = "slot".into();
    defaults.success_info_keys = vec!["won".into()];
    defaults
}

#[tokio::test]
async fn the_driver_applies_the_defaults_the_env_published_not_its_own_row() {
    let env = TestEnv {
        final_info: Some(meta_map("won", MetaValue::Bool(true))),
        ..Default::default()
    };
    let mut spec = trial_spec(1, &["slot"]);
    spec.driver_defaults = published();
    spec.trial_index_base = Some(7);
    let report = new_driver(
        spec,
        env.clone(),
        TestModel::default(),
        Arc::new(RecordingHooks::default()),
    )
    .run()
    .await
    .unwrap();
    let options = env.reset_options.lock().unwrap().clone();
    let sent = options[0].as_ref().and_then(|options| options.get("slot"));
    assert_eq!(sent, Some(&rlmesh_spaces::MetaValue::Int(7)));
    assert_eq!(report.episodes[0].success, Some(true));

    let endless = EndlessEnv::default();
    let mut spec = one_episode_spec();
    spec.driver_defaults = published();
    new_driver(
        spec,
        endless.clone(),
        TestModel {
            replay_frames: 99,
            ..Default::default()
        },
        Arc::new(RecordingHooks::default()),
    )
    .run()
    .await
    .unwrap();
    assert_eq!(endless.inner.lock().unwrap().steps, 3);
}

#[test]
fn a_published_driver_resets_flag_wins_over_the_drivers_own_rule() {
    let mut spec = one_episode_spec();
    spec.trial_index_base = Some(5);
    assert_eq!(spec.validate(), Ok(()));
    spec.driver_defaults.driver_resets = Some(false);
    let refused = spec.validate().expect_err("the env issues its own resets");
    assert!(refused.contains("trial_index_base"), "{refused}");
}

#[tokio::test]
async fn a_vector_stepped_whole_whose_driver_would_reset_it_is_refused() {
    for ends_episodes in [false, true] {
        let hooks = Arc::new(RecordingHooks {
            ends_episodes,
            ..Default::default()
        });
        let mut spec = vector_spec(2, 4);
        spec.driver_defaults.driver_resets = Some(true);
        let env = VectorTestEnv::new(vec![1, 3]);
        let refused = new_driver(spec, env.clone(), TestModel::default(), hooks.clone())
            .run()
            .await
            .expect_err("one lane's end would reset the other lane's running episode");
        assert!(
            refused
                .to_string()
                .contains("publish `driver_resets: false`"),
            "{refused}"
        );
        assert!(env.reset_seeds.lock().unwrap().is_empty());
    }
}

#[tokio::test]
async fn a_hook_cannot_end_one_lane_of_a_vector_that_resets_itself() {
    let hooks = Arc::new(RecordingHooks {
        ends_episodes: true,
        ..Default::default()
    });
    let env = VectorTestEnv::new(vec![2, 3]);
    let report = new_driver(vector_spec(2, 4), env, TestModel::default(), hooks.clone())
        .run()
        .await
        .unwrap();
    let started = hooks.started_seeds.lock().unwrap().len();
    assert_eq!((started, hooks.completed_ids().len()), (4, 4));
    for episode in &report.episodes {
        assert!(episode.terminated && !episode.truncated, "{episode:?}");
        assert_eq!(episode.step_count, [2, 3][episode.env_index as usize]);
    }
}
