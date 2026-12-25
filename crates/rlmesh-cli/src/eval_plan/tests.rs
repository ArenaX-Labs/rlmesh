use super::*;

fn same_json(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.get(k).is_some_and(|o| same_json(v, o)))
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same_json(a, b))
        }
        _ => same_param(a, b),
    }
}

#[test]
fn eval_plans_match_the_cross_language_fixture() {
    let fixture: Value =
        serde_json::from_str(include_str!("../../conformance/eval_plans.v1.json")).unwrap();
    let images: Images = serde_json::from_value(fixture["images"].clone()).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let request = EvalRequest::parse(&case["request"]).unwrap();
        let outcome = compile(&request, &images);
        if let Some(error) = case["error"].as_str() {
            let message = outcome.err().map(|e| e.to_string()).unwrap_or_default();
            assert!(
                message.contains(error),
                "{name}: {message:?} lacks {error:?}"
            );
            continue;
        }
        let plan = outcome.unwrap_or_else(|err| panic!("{name}: {err}"));
        let got: Vec<Value> = plan
            .workloads
            .iter()
            .map(|w| {
                serde_json::json!({
                    "model": plan.models[w.model].model,
                    "task": w.task,
                    "shard": w.shard.map(|s| s.index),
                    "episodes": w.episodes,
                    "seed": w.seed,
                    "seedKey": w.seed_key,
                    "seedSlotOffset": w.seed_slot_offset,
                    "trialIndexBase": w.trial_index_base,
                    "maxEpisodeSteps": w.max_episode_steps,
                    "envParams": w.env_params,
                    "episodeSeeds": w.episode_seeds(),
                })
            })
            .collect();
        let want = case["workloads"].as_array().unwrap();
        assert_eq!(got.len(), want.len(), "{name}: workload count");
        for (got, want) in got.iter().zip(want) {
            assert!(same_json(got, want), "{name}:\n got {got}\nwant {want}");
        }
    }
}

#[test]
fn a_model_replans_as_asked_else_as_its_checkpoints_label_else_as_its_own() {
    let labels = serde_json::json!({
        "actionHorizon": 10,
        "checkpointActionHorizon": {"goal": 15, "one": 1, "null": null, "long": 80},
    });
    let plan = |capabilities: &Value, checkpoint: &str, asked: Option<u32>, chunk: u32| {
        let model = serde_json::json!({
            "image": "m",
            "package": {
                "schemaVersion": 1,
                "capabilities": capabilities,
                "checkpoints": [{"name": checkpoint}],
            },
            "describe": {"native_chunk": chunk},
        });
        let images = serde_json::json!({"models": {"m": model}, "envs": {"e": {"image": "e"}}});
        let request = serde_json::json!({
            "models": [{"model": "m"}],
            "tasks": [{"taskId": "t", "env": "e", "episodes": 1}],
            "replanEvery": asked,
        });
        let request = EvalRequest::parse(&request).unwrap();
        let plan = compile(&request, &serde_json::from_value(images).unwrap()).unwrap();
        let replan = plan.models[0].replan.clone();
        let replan = replan.map(|r| format!("{} {}", r.every, r.from));
        (replan.unwrap_or_default(), !plan.warnings.is_empty())
    };
    for (checkpoint, asked, chunk, want, cut) in [
        ("goal", Some(4), 50, "4 as given", false),
        ("goal", Some(1), 50, "1 as given", false),
        ("other", Some(0), 50, "10 its package label", false),
        ("other", None, 50, "10 its package label", false),
        (
            "goal",
            None,
            50,
            "15 checkpoint goal in its package label",
            false,
        ),
        ("one", None, 50, "10 its package label", false),
        ("null", None, 50, "10 its package label", false),
        (
            "long",
            None,
            50,
            "50 checkpoint long in its package label",
            true,
        ),
        (
            "long",
            None,
            0,
            "80 checkpoint long in its package label",
            false,
        ),
    ] {
        let got = plan(&labels, checkpoint, asked, chunk);
        assert_eq!(got, (want.into(), cut), "{checkpoint} {asked:?} {chunk}");
    }
    for (label, warns) in [
        (Value::Null, false),
        (serde_json::json!({"actionHorizon": 1}), false),
        (serde_json::json!({"actionHorizon": "10"}), true),
        (serde_json::json!({"actionHorizon": 10.0}), true),
        (
            serde_json::json!({"actionHorizon": 10, "checkpointActionHorizon": {"other": "x"}}),
            true,
        ),
        (
            serde_json::json!({"actionHorizon": 10, "checkpointActionHorizon": 5}),
            true,
        ),
    ] {
        let got = plan(&label, "goal", None, 50);
        assert_eq!(got, (String::new(), warns), "{label}");
    }
}

#[test]
fn an_interval_of_another_label_schema_is_ignored_with_a_warning() {
    for version in [Value::Null, 2.into()] {
        let model = ImageEntry {
            package: serde_json::json!({
                "schemaVersion": version,
                "capabilities": {"actionHorizon": 10},
            }),
            ..Default::default()
        };
        let (replan, warning) = labelled_replan(&model, None);
        assert_eq!(replan, None);
        assert!(warning.unwrap().contains("schemaVersion"), "{version}");
    }
}

#[test]
fn a_plan_whose_delay_leaves_a_label_too_short_a_chunk_is_refused() {
    let model = serde_json::json!({
        "image": "m",
        "package": {"schemaVersion": 1, "capabilities": {"actionHorizon": 10}},
        "describe": {"native_chunk": 10},
    });
    let images = serde_json::json!({"models": {"m": model}, "envs": {"e": {"image": "e"}}});
    let images: Images = serde_json::from_value(images).unwrap();
    let plan = |delay: Option<u32>, every: Option<u32>| {
        let request = serde_json::json!({
            "models": [{"model": "m"}],
            "tasks": [{"taskId": "t", "env": "e", "episodes": 1}],
            "inferenceDelay": delay,
            "replanEvery": every,
        });
        compile(&EvalRequest::parse(&request).unwrap(), &images)
    };
    for (delay, every) in [(None, None), (Some(1), Some(9))] {
        plan(delay, every).unwrap();
    }
    for (delay, every, says) in [
        (
            Some(1),
            None,
            "replanEvery=10 with inferenceDelay=1 needs 11",
        ),
        (None, Some(11), "replanEvery=11 needs 11"),
    ] {
        let refused = plan(delay, every).unwrap_err().to_string();
        assert!(refused.contains(says), "{refused}");
        assert!(refused.contains("describe label says"), "{refused}");
    }
}

#[test]
fn a_chunk_too_short_for_the_interval_and_the_delay_is_refused_with_what_fits() {
    for (every, delay, chunk, says) in [
        (50, 0, 50, None),
        (9, 1, 10, None),
        (60, 0, 50, Some("use a replanEvery of at most 50")),
        (10, 1, 10, Some("use a replanEvery from 1 to 9")),
        (8, 5, 8, Some("use an inferenceDelay of at most 4")),
    ] {
        let refused = refuse_short_chunk("m", every, delay, chunk).err();
        let refused = refused.map(|error| error.to_string());
        match says {
            None => assert_eq!(refused, None),
            Some(says) => assert!(refused.unwrap().contains(says), "{every} {delay} {chunk}"),
        }
    }
}

#[test]
fn legacy_shard_metadata_without_an_offset_keys_on_the_shard_index() {
    let fixture: Value =
        serde_json::from_str(include_str!("../../conformance/eval_plans.v1.json")).unwrap();
    let images: Images = serde_json::from_value(fixture["images"].clone()).unwrap();
    let request = EvalRequest::parse(&serde_json::json!({
        "models": [{"model": "prebuilt/noop/base"}],
        "tasks": [{
            "taskId": "libero_spatial/0",
            "env": "prebuilt/libero",
            "episodes": 1,
            "metadata": {"episodeShardIndex": "1", "episodeShardCount": "2"},
        }],
    }))
    .unwrap();
    let plan = compile(&request, &images).unwrap();
    let workload = &plan.workloads[0];
    assert!(workload.seed_key.ends_with("#1"), "{}", workload.seed_key);
    assert_eq!(workload.seed_slot_offset, 0);
    assert_eq!(workload.trial_index_base, None);
}

#[test]
fn fields_a_local_run_cannot_honour_are_refused_by_name() {
    let base = serde_json::json!({
        "models": [{"model": "m"}],
        "tasks": [{"taskId": "t", "env": "e", "episodes": 2}],
    });
    for (edit, named) in [
        ("/managed", "managed:"),
        ("/maxBatchSize", "maxBatchSize:"),
        ("/projectId", "projectId:"),
        ("/name", "name: not an evaluation request field"),
        ("/models/0/variant", "models[0].variant:"),
        ("/models/0/envVars", "models[0].envVars.HF_TOKEN:"),
        ("/tasks/0/perturbation", "tasks[0].perturbation:"),
        ("/tasks/0/pairing", "tasks[0].pairing: transfer"),
    ] {
        let mut request = base.clone();
        let (parent, key) = edit.rsplit_once('/').unwrap();
        let value = match key {
            "envVars" => serde_json::json!({"HF_TOKEN": "x"}),
            "pairing" => "transfer".into(),
            _ => serde_json::json!({"clusterId": "c"}),
        };
        request.pointer_mut(parent).unwrap()[key] = value;
        let error = EvalRequest::parse(&request).unwrap_err().to_string();
        assert!(error.contains(named), "{edit}: {error}");
    }
    assert!(EvalRequest::parse(&base).is_ok());
}
