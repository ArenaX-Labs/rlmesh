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
