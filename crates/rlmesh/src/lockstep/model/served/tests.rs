use super::envelope_execution_horizon as read;

#[test]
fn served_timing_is_validated_and_loaded_timing_wins() {
    assert_eq!(read("").unwrap(), None);
    assert_eq!(read("{}").unwrap(), None);
    assert_eq!(
        read(r#"{"model_spec":{"timing":{"execution":2}}}"#).unwrap(),
        Some(2)
    );
    assert_eq!(
        read(r#"{"execution_horizon":3,"model_spec":{"timing":{"execution":2}}}"#).unwrap(),
        Some(3)
    );
    assert_eq!(
        read(r#"{"execution_horizon":null,"model_spec":{"timing":{"execution":2}}}"#).unwrap(),
        Some(2)
    );
    for bad in ["-1", "0", "1025", "4294967296", "1.5", r#""3""#] {
        assert!(read(&format!(r#"{{"execution_horizon":{bad}}}"#)).is_err());
    }
    assert!(read("broken").is_err());
    for (envelope, name) in [
        (r#"{"execution_horizon":5000}"#, "execution_horizon"),
        (
            r#"{"model_spec":{"timing":{"execution":5000}}}"#,
            "timing.execution",
        ),
    ] {
        let refused = read(envelope).unwrap_err().to_string();
        assert!(refused.contains(&format!("{name} must be <=")), "{refused}");
    }
    let refused = read(r#"{"model_spec":{"timing":{"execution":-1}}}"#).unwrap_err();
    assert!(
        refused.to_string().contains("timing.execution: -1"),
        "{refused}"
    );
}

#[test]
fn a_describe_says_it_chunks_only_by_listing_its_corners() {
    use super::envelope_chunks as chunks;
    assert_eq!(chunks("").unwrap(), None, "blank: unknown");
    assert_eq!(chunks("{}").unwrap(), None, "no corners: unknown");
    assert_eq!(
        chunks(r#"{"corners":[]}"#).unwrap(),
        None,
        "empty corners: unknown"
    );
    assert_eq!(chunks(r#"{"corners":["predict"]}"#).unwrap(), Some(false));
    assert_eq!(
        chunks(r#"{"corners":["predict","predict_chunk"]}"#).unwrap(),
        Some(true)
    );
    assert_eq!(
        chunks(r#"{"corners":["predict_chunk_batch"]}"#).unwrap(),
        Some(true)
    );
}

mod limits {
    use std::sync::Arc;
    use std::time::Duration;

    use rlmesh_session::channel::core::DEFAULT_LIMITS;
    use rlmesh_session::wire::ChannelLimits;
    use rlmesh_spaces::{DType, SpaceValue, Tensor};
    use tokio_util::sync::CancellationToken;

    use crate::lockstep::{ModelBinding, ModelService, ServedModel};
    use crate::model::handler::ModelHandler;
    use crate::model::types::ModelObservation;

    /// Answers every row with a zero action, whatever its observation.
    struct Zeros;

    #[async_trait::async_trait]
    impl ModelHandler for Zeros {
        async fn predict(
            &mut self,
            observation: ModelObservation,
        ) -> crate::Result<Vec<SpaceValue>> {
            let zero = Tensor::from_vec(vec![0; 4], vec![4], DType::Uint8).unwrap();
            Ok(vec![SpaceValue::Box(zero); observation.num_envs])
        }
    }

    pub(super) async fn serve(
        name: &str,
        limits: Option<ChannelLimits>,
    ) -> (String, CancellationToken) {
        let binding = ModelBinding::bind_limited(
            &format!("127.0.0.1:0/{name}"),
            &crate::ServeOptions::default(),
            limits,
        )
        .await
        .unwrap();
        let address = binding.address();
        let cancel = CancellationToken::new();
        let service = Arc::new(ModelService::new(Zeros, String::new()));
        tokio::spawn(binding.serve(service, Duration::from_secs(10), cancel.clone()));
        (address, cancel)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_served_model_reports_the_message_limit_its_connection_has_once_connected() {
        let small = ChannelLimits {
            max_message_bytes: 4096,
            ..DEFAULT_LIMITS
        };
        assert_eq!(DEFAULT_LIMITS.max_message_bytes, 64 << 20);
        for (name, limits, expected) in [
            ("default-limit", None, 64 << 20),
            ("small-limit", Some(small), 4096),
        ] {
            let (address, cancel) = serve(name, limits).await;
            let model = ServedModel::new(address, Duration::from_secs(10));
            assert_eq!(
                model.max_message_bytes(),
                None,
                "{name}: before it connects"
            );
            model.describe().await.unwrap();
            assert_eq!(model.max_message_bytes(), Some(expected), "{name}");
            model.remote.close().await;
            assert_eq!(model.max_message_bytes(), None, "{name}: once closed");
            cancel.cancel();
        }
    }
}

mod counted {
    use std::time::Duration;

    use bytes::Bytes;
    use rlmesh_session::channel::core::DEFAULT_LIMITS;
    use rlmesh_session::wire::ChannelLimits;
    use rlmesh_spaces::{
        AutoresetMode, BoxBounds, BoxSpec, DType, EnvContract, SpaceKind, SpaceSpec, UniformBounds,
    };

    use super::limits::serve;
    use crate::lockstep::ServedModel;
    use crate::model::handler::{ModelHandler, ResolveOptions};
    use crate::model::types::{EpisodeInfo, ModelObservation, ModelRouteContext};

    const LIMIT: u32 = 8192;

    pub(super) fn contract() -> EnvContract {
        let space = SpaceSpec {
            shape: vec![4],
            dtype: DType::Uint8,
            spec: Some(SpaceKind::Box(BoxSpec {
                bounds: Some(BoxBounds::Uniform(UniformBounds {
                    low: 0.0,
                    high: 255.0,
                })),
            })),
        };
        EnvContract {
            id: "Counted-v0".into(),
            action_space: Some(space.clone()),
            observation_space: Some(space),
            metadata: None,
            render_mode: String::new(),
            num_envs: 1,
            autoreset_mode: AutoresetMode::Disabled,
        }
    }

    /// One observation per `(rows, bytes)`: that many rows, carrying that many bytes, the first
    /// row's episode id `pad` bytes longer.
    fn observations(shape: &[(usize, usize)], pad: usize) -> Vec<ModelObservation> {
        shape
            .iter()
            .enumerate()
            .map(|(group, &(rows, bytes))| ModelObservation {
                observation: Some(vec![Bytes::from(vec![9; bytes])]),
                num_envs: rows,
                step: Some(3),
                route: ModelRouteContext {
                    env_id: "a".into(),
                    episodes: (0..rows)
                        .map(|row| EpisodeInfo {
                            episode_id: format!(
                                "{group}-{row}{}",
                                "x".repeat(if group + row == 0 { pad } else { 0 })
                            ),
                            seed: Some(row as i64),
                            ..EpisodeInfo::default()
                        })
                        .collect(),
                    ..ModelRouteContext::default()
                },
                ..ModelObservation::default()
            })
            .collect()
    }

    /// `shape`'s observations padded to count exactly `bytes`.
    fn counting(shape: &[(usize, usize)], bytes: usize) -> Vec<ModelObservation> {
        let base = ServedModel::predict_bytes(&observations(shape, 0));
        let from = bytes.saturating_sub(base).saturating_sub(8);
        (from..from + 16)
            .map(|pad| observations(shape, pad))
            .find(|observations| ServedModel::predict_bytes(observations) == bytes)
            .unwrap_or_else(|| panic!("{shape:?} pads to {bytes} bytes"))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_predict_is_sent_at_the_limit_its_count_says_and_refused_one_byte_over() {
        let limits = ChannelLimits {
            max_message_bytes: LIMIT,
            ..DEFAULT_LIMITS
        };
        let (address, cancel) = serve("counted", Some(limits)).await;
        let mut model = ServedModel::new(address, Duration::from_secs(10));
        model
            .route_setup()
            .unwrap()
            .resolve_adapter(
                "a",
                &contract(),
                ResolveOptions {
                    execution_horizon: 1,
                    ..ResolveOptions::default()
                },
            )
            .await
            .unwrap();
        let limit = LIMIT as usize;
        let refused =
            |bytes: usize| format!("is {bytes} bytes, over its server's limit of {LIMIT}");
        for shape in [
            &[(1, 0)][..],
            &[(1, 3000)],
            &[(3, 500), (2, 1200)],
            &[(16, 4), (1, 0), (2, 64)],
        ] {
            for (bytes, sent) in [(limit, true), (limit + 1, false)] {
                let observations = counting(shape, bytes);
                let outcomes = model.predict_grouped(observations).await;
                assert_eq!(outcomes.len(), shape.len());
                for outcome in outcomes {
                    match outcome {
                        Ok(frames) => assert!(sent, "{shape:?} at {bytes}: {frames:?}"),
                        Err(err) => assert!(
                            !sent && err.to_string().contains(&refused(bytes)),
                            "{shape:?} at {bytes}: {err}"
                        ),
                    }
                }
            }
        }
        for shape in [&[(2, 20_000)][..], &[(1, 9000), (40, 100)]] {
            let observations = observations(shape, 0);
            let bytes = ServedModel::predict_bytes(&observations);
            let outcomes = model.predict_grouped(observations).await;
            for outcome in outcomes {
                let err = outcome.expect_err("over the limit");
                assert!(
                    err.to_string().contains(&refused(bytes)),
                    "{shape:?}: {err}"
                );
            }
        }
        cancel.cancel();
    }
}

mod given_up {
    use std::sync::Arc;
    use std::time::Duration;

    use rlmesh_spaces::{EnvContract, SpaceValue};
    use tokio_util::sync::CancellationToken;

    use crate::lockstep::{ModelBinding, ModelService, ServedModel};
    use crate::model::handler::{ModelHandler, ModelRouteSetup, ResolveOptions, RouteNeeds};
    use crate::model::types::ModelObservation;

    #[derive(Clone, Default)]
    struct Releases(Arc<tokio::sync::Notify>);

    #[async_trait::async_trait]
    impl ModelRouteSetup for Releases {
        async fn resolve_adapter(
            &self,
            _: &str,
            _: &EnvContract,
            _: ResolveOptions,
        ) -> crate::Result<RouteNeeds> {
            Ok(RouteNeeds::default())
        }

        async fn release_adapter(&self, _: &str) -> crate::Result<()> {
            self.0.notify_one();
            Ok(())
        }
    }

    #[async_trait::async_trait]
    impl ModelHandler for Releases {
        async fn predict(&mut self, _: ModelObservation) -> crate::Result<Vec<SpaceValue>> {
            unreachable!("no predict")
        }

        fn route_setup(&self) -> Option<Arc<dyn ModelRouteSetup>> {
            Some(Arc::new(self.clone()))
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_living_server_frees_the_routes_of_a_connection_its_driver_gave_up() {
        let binding = ModelBinding::bind("127.0.0.1:0/given-up").await.unwrap();
        let address = binding.address();
        let releases = Releases::default();
        let service = Arc::new(ModelService::new(releases.clone(), String::new()));
        let cancel = CancellationToken::new();
        tokio::spawn(binding.serve(service, Duration::from_secs(10), cancel.clone()));
        let model = ServedModel::new(address, Duration::from_secs(10));
        let routes = model.route_setup().unwrap();
        routes
            .resolve_adapter("a", &super::counted::contract(), ResolveOptions::default())
            .await
            .unwrap();
        let held = super::super::locked(&model.remote.connection).clone();
        held.unwrap().link.invalidate();
        routes.release_adapter("a").await.unwrap();
        tokio::time::timeout(Duration::from_secs(10), releases.0.notified())
            .await
            .expect("the server frees the route");
        cancel.cancel();
    }
}
