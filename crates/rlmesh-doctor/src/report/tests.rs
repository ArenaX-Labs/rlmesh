use super::*;

fn point(batch_size: u32, predicts_per_s: f64) -> BaselinePoint {
    timed_point(batch_size, predicts_per_s, 1.0)
}

fn timed_point(batch_size: u32, predicts_per_s: f64, p50_ms: f64) -> BaselinePoint {
    BaselinePoint {
        batch_size,
        iterations: 20,
        p50_ms,
        p95_ms: p50_ms * 2.0,
        endpoint_p50_ms: None,
        predicts_per_s,
    }
}

fn xvla_sweep() -> [BaselinePoint; 6] {
    [
        timed_point(1, 49.0, 3.9),
        timed_point(2, 136.0, 6.1),
        timed_point(4, 83.0, 42.9),
        timed_point(8, 110.0, 62.0),
        timed_point(16, 154.0, 83.0),
        timed_point(32, 175.0, 122.0),
    ]
}

fn smolvla_sweep() -> [BaselinePoint; 4] {
    [
        timed_point(1, 5.2, 192.0),
        timed_point(2, 5.1, 391.0),
        timed_point(4, 5.15, 776.0),
        timed_point(8, 4.9, 1630.0),
    ]
}

#[test]
fn knee_walks_past_a_single_outlier_to_the_best_lane_throughput() {
    let knee = knee_batch_size(&xvla_sweep(), Some(32)).unwrap();
    assert!(
        knee >= 16,
        "xvla knee {knee} must reach the gain past the batch-4 outlier"
    );
    assert_eq!(knee, 32);
    let dip_then_recovery = [
        point(1, 10.0),
        point(2, 18.0),
        point(4, 30.0),
        point(8, 31.0),
        point(16, 60.0),
    ];
    assert_eq!(knee_batch_size(&dip_then_recovery, Some(16)), Some(16));
}

#[test]
fn knee_stays_where_later_points_gain_under_ten_percent() {
    let baseline = [
        point(1, 10.0),
        point(2, 18.0),
        point(4, 30.0),
        point(8, 31.0),
        point(16, 32.0),
    ];
    assert_eq!(knee_batch_size(&baseline, Some(16)), Some(4));
    assert_eq!(knee_batch_size(&smolvla_sweep(), Some(8)), Some(1));
}

#[test]
fn knee_ignores_points_past_the_latency_budget() {
    let fast_but_late = [
        timed_point(1, 10.0, 100.0),
        timed_point(2, 19.0, 105.0),
        timed_point(4, 36.0, 300.0),
    ];
    assert_eq!(knee_batch_size(&fast_but_late, None), Some(2));
    let slow_single = [
        timed_point(1, 2.0, 400.0),
        timed_point(2, 3.8, 420.0),
        timed_point(4, 7.0, 900.0),
    ];
    assert_eq!(knee_batch_size(&slow_single, None), Some(2));
}

#[test]
fn knee_is_capped_by_max_ok_batch_and_empty_sweep_yields_nothing() {
    let baseline = [point(1, 10.0), point(2, 20.0), point(4, 40.0)];
    assert_eq!(knee_batch_size(&baseline, Some(2)), Some(2));
    assert_eq!(knee_batch_size(&baseline, None), Some(4));
    assert_eq!(knee_batch_size(&[], Some(1)), None);
    assert_eq!(knee_batch_size(&[point(1, 5.0)], Some(1)), Some(1));
}

#[test]
fn recommendation_only_carries_a_chunk_for_chunking_models() {
    let chunking = Observed {
        native_chunk: Some(8),
        ..Observed::default()
    };
    assert_eq!(Recommendation::derive(&chunking, &[]).native_chunk, Some(8));
    let single_step = Observed {
        native_chunk: Some(1),
        ..Observed::default()
    };
    assert_eq!(Recommendation::derive(&single_step, &[]).native_chunk, None);
    assert_eq!(
        Recommendation::derive(&Observed::default(), &[]).native_chunk,
        None
    );
}

#[test]
fn an_elastic_model_recommends_no_chunk_but_says_it_is_elastic() {
    let elastic = Observed {
        native_chunk: None,
        native_chunk_elastic: Some(true),
        ..Observed::default()
    };
    let recommendation = Recommendation::derive(&elastic, &[]);
    assert_eq!(recommendation.native_chunk, None);
    assert_eq!(recommendation.native_chunk_elastic, Some(true));
    let json = serde_json::to_value(&recommendation).expect("serialize");
    assert!(json.get("nativeChunk").is_none(), "{json}");
    assert!(json.get("maxActionChunk").is_none(), "{json}");
    assert_eq!(json["nativeChunkElastic"], true);

    let bounded = Observed {
        native_chunk: Some(20),
        native_chunk_elastic: Some(false),
        ..Observed::default()
    };
    let json = serde_json::to_value(Recommendation::derive(&bounded, &[])).expect("serialize");
    assert_eq!(json["nativeChunk"], 20);
    assert!(json.get("nativeChunkElastic").is_none(), "{json}");
}

#[test]
fn the_pre_rc9_chunk_keys_still_decode() {
    let legacy = serde_json::json!({
        "actionHorizon": 20,
        "actionHorizonElastic": false,
    });
    let observed: Observed = serde_json::from_value(legacy).expect("decode");
    assert_eq!(observed.native_chunk, Some(20));
    assert_eq!(observed.native_chunk_elastic, Some(false));
    let json = serde_json::to_value(&observed).expect("serialize");
    assert_eq!(json["nativeChunk"], 20);
    assert!(json.get("actionHorizon").is_none(), "{json}");
}

#[test]
fn render_requests_reach_the_recommendation() {
    let observed = Observed {
        render_requests: vec![RenderRequest {
            role: "image/primary".to_string(),
            height: 256,
            width: 256,
        }],
        ..Observed::default()
    };
    let json = serde_json::to_value(Recommendation::derive(&observed, &[])).expect("serialize");
    assert_eq!(
        json["renderRequests"],
        serde_json::json!([{"role": "image/primary", "height": 256, "width": 256}])
    );
}

#[test]
fn report_round_trips_through_json_with_contract_field_names() {
    let observed = Observed {
        native_chunk: Some(8),
        native_chunk_elastic: Some(false),
        native_chunk_declared: Some(true),
        render_requests: vec![RenderRequest {
            role: "image/primary".to_string(),
            height: 224,
            width: 224,
        }],
        supports_batching: Some(true),
        max_ok_batch: Some(16),
        deterministic: Some(true),
        seeded_reproducible: Some(true),
        seed_sensitive: Some(true),
        stateless: Some(true),
        env_reset_reproducible: Some(true),
        env_state_reproducible: Some(true),
        env_image_reproducible: Some(false),
    };
    let baseline = vec![point(1, 24.3), point(2, 40.0)];
    let report = ProbeReport {
        schema_version: SCHEMA_VERSION,
        subject: ProbeSubject::Model,
        started_at: Utc::now(),
        ended_at: Utc::now(),
        env: ProbeEnv {
            repo: "prebuilt/libero".to_string(),
            env_id: "libero".to_string(),
            digest: "sha256:abc".to_string(),
        },
        peer: ProbePeer {
            package_version: "0.1.0rc5".to_string(),
            language: "python".to_string(),
            language_version: "3.11".to_string(),
            capabilities: vec!["rlmesh.model.concurrent_predict.v1".to_string()],
            describe: None,
        },
        checks: vec![
            ProbeCheck::new("handshake", CheckStatus::Pass, "ok").metric("connectMs", 12.0),
            ProbeCheck::skipped("resolve", "handshake failed").tag("no_chunk"),
        ],
        recommendation: Recommendation::derive(&observed, &baseline),
        observed,
        baseline,
        preview: Some(ProbePreview {
            video: "rlmesh/system/probe-preview.mp4".to_string(),
            image: "rlmesh/system/probe-preview.png".to_string(),
            frames: 60,
            width: 320,
            height: 240,
            fps: 20,
        }),
    };

    let json = serde_json::to_value(&report).expect("serialize");
    assert_eq!(json["schemaVersion"], 1);
    assert_eq!(json["subject"], "model");
    assert_eq!(json["env"]["envId"], "libero");
    assert_eq!(json["peer"]["packageVersion"], "0.1.0rc5");
    assert_eq!(json["checks"][0]["status"], "pass");
    assert_eq!(json["checks"][1]["status"], "skip");
    assert_eq!(json["observed"]["nativeChunk"], 8);
    assert_eq!(json["observed"]["nativeChunkElastic"], false);
    assert_eq!(json["observed"]["nativeChunkDeclared"], true);
    assert_eq!(json["observed"]["renderRequests"][0]["height"], 224);
    assert_eq!(json["observed"]["seedSensitive"], true);
    assert_eq!(json["observed"]["envResetReproducible"], true);
    assert_eq!(json["observed"]["envStateReproducible"], true);
    assert_eq!(json["observed"]["envImageReproducible"], false);
    assert_eq!(json["baseline"][0]["predictsPerS"], 24.3);
    assert!(json["baseline"][0].get("endpointP50Ms").is_none());
    assert_eq!(json["recommendation"]["nativeChunk"], 8);
    assert_eq!(json["recommendation"]["maxBatchSize"], 2);
    assert_eq!(json["recommendation"]["batchWindowMs"], 5);
    assert_eq!(json["preview"]["video"], "rlmesh/system/probe-preview.mp4");
    assert_eq!(json["preview"]["image"], "rlmesh/system/probe-preview.png");
    assert_eq!(json["preview"]["frames"], 60);
    assert_eq!(json["preview"]["width"], 320);
    assert_eq!(json["preview"]["height"], 240);
    assert_eq!(json["preview"]["fps"], 20);

    let decoded: ProbeReport = serde_json::from_value(json).expect("deserialize");
    assert_eq!(decoded, report);

    let without_preview = ProbeReport {
        preview: None,
        ..report
    };
    let json = serde_json::to_value(&without_preview).expect("serialize");
    assert!(json.get("preview").is_none());
    let decoded: ProbeReport = serde_json::from_value(json).expect("deserialize");
    assert_eq!(decoded, without_preview);
}

#[test]
fn subject_serializes_lowercase() {
    assert_eq!(
        serde_json::to_value(ProbeSubject::Environment).unwrap(),
        "environment"
    );
    assert_eq!(serde_json::to_value(ProbeSubject::Model).unwrap(), "model");
}

#[test]
fn empty_observed_omits_every_key() {
    let json = serde_json::to_value(Observed::default()).expect("serialize");
    assert_eq!(json, serde_json::json!({}));
    let json = serde_json::to_value(Recommendation::default()).expect("serialize");
    assert_eq!(json, serde_json::json!({}));
}
