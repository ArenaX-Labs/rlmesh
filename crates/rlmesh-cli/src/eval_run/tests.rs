use clap::Parser;

use super::*;

fn workload(episodes: u64) -> Workload {
    Workload {
        id: "m__t".into(),
        model: 0,
        task: "t".into(),
        shard: None,
        env: "e".into(),
        env_image: "e".into(),
        env_params: Default::default(),
        env_gpu: false,
        scenario: None,
        suite: None,
        episodes,
        seed: Some(0),
        seeds: Vec::new(),
        seed_key: "e".into(),
        seed_slot_offset: 4,
        trial_index_base: None,
        max_episode_steps: None,
    }
}

#[test]
fn resume_continues_only_the_same_request_plan_and_images() {
    let request = json!({"models": [{"model": "m"}]});
    let plan = Plan {
        models: Vec::new(),
        workloads: vec![workload(3)],
        inference_delay: None,
        warnings: Vec::new(),
    };
    let ids: BTreeMap<String, String> = [("m:latest".to_string(), "sha256:a".to_string())].into();
    let index = json!({"request": request, "plan": plan, "images": ids});
    let mut retagged = ids.clone();
    retagged.insert("m:latest".into(), "sha256:b".into());
    let mut replanned = plan.clone();
    replanned.workloads[0].episodes = 4;
    for (name, request, plan, ids, changed) in [
        ("same", &request, &plan, &ids, false),
        ("request", &json!({}), &plan, &ids, true),
        ("retagged", &request, &plan, &retagged, true),
        ("replanned", &request, &replanned, &ids, true),
    ] {
        let got = changed_since(&index, request, plan, ids).unwrap();
        assert_eq!(got.is_some(), changed, "{name}: {got:?}");
    }
    let mut old_form = index.clone();
    let model = json!({"label": "m", "model": "m", "checkpoint": null, "image": "m:latest",
                       "params": {}, "gpu": false});
    old_form["plan"]["models"] = json!([model]);
    old_form["plan"]["executionHorizon"] = json!(null);
    let mut other_interval = old_form.clone();
    other_interval["plan"]["models"][0]["replan"] =
        json!({"every": 4, "from": "its package label"});
    let mut now = plan.clone();
    now.models = vec![crate::eval_plan::PlanModel {
        label: "m".into(),
        model: "m".into(),
        checkpoint: None,
        image: "m:latest".into(),
        params: Default::default(),
        gpu: false,
        replan: Some(Replan {
            every: 10,
            from: "its package label".into(),
        }),
    }];
    for previous in [&old_form, &other_interval] {
        let got = changed_since(previous, &request, &now, &ids).unwrap();
        assert_eq!(got, Some(OTHER_INTERVAL));
    }
    now.workloads[0].episodes = 4;
    let got = changed_since(&old_form, &request, &now, &ids).unwrap();
    assert_eq!(got, Some("a run of another plan"));
    let legacy = json!({"request": request, "plan": plan});
    let got = changed_since(&legacy, &request, &plan, &ids).unwrap();
    assert!(
        got.is_some_and(|why| why.contains("no image ids")),
        "{got:?}"
    );
}

fn run_args(argv: &[&str]) -> EvalRunArgs {
    let argv = ["rlmesh", "eval", "run"].iter().chain(argv);
    match crate::cli::Cli::try_parse_from(argv).unwrap().command {
        crate::cli::Command::Eval(crate::cli::EvalArgs {
            command: crate::cli::EvalCommand::Run(args),
        }) => args,
        _ => unreachable!(),
    }
}

fn noop_scenarios() -> Vec<(String, Vec<String>)> {
    let catalog: Vec<Value> = [
        "box4-disc2",
        "box4-disc2/slow",
        "box4-disc2/flaky",
        "box2-multi",
        "box2-multi/slow",
    ]
    .iter()
    .map(|id| json!({"id": id, "params": {}}))
    .collect();
    plan::scenarios(&ImageEntry {
        describe: json!({"variants": {"catalog": catalog}}),
        ..Default::default()
    })
}

#[test]
fn arguments_build_the_request_eval_submit_takes() {
    let args = run_args(&[
        "smolvla/libero",
        "docker://pi0:dev",
        "libero",
        "--task",
        "libero_spatial/3",
        "-n",
        "50",
        "--workers",
        "5",
        "--seed",
        "7",
    ]);
    let offered = vec![(
        "libero_spatial".to_string(),
        vec!["libero_spatial/3".to_string()],
    )];
    let (models, env) = args.names.split_at(2);
    let request = build_request(&args, models, &request_name(&env[0]), &offered).unwrap();
    assert_eq!(
        request,
        json!({
            "models": [{"model": "prebuilt/smolvla/libero"}, {"model": "pi0:dev"}],
            "tasks": [{"taskId": "libero_spatial/3", "env": "prebuilt/libero",
                       "episodes": 50, "workers": 5, "seed": 7}],
        })
    );
    EvalRequest::parse(&request).unwrap();

    let args = run_args(&["noop/base", "noop", "--replan-every", "4"]);
    let request = build_request(&args, &args.names[..1], "prebuilt/noop", &[]).unwrap();
    assert_eq!(request["replanEvery"], 4);

    let args = run_args(&["noop/base", "noop", "--checkpoint", "best"]);
    let request = build_request(&args, &args.names[..1], "prebuilt/noop", &[]).unwrap();
    assert_eq!(
        request["models"],
        json!([{"model": "prebuilt/noop/base", "checkpoint": "best"}])
    );
    assert_eq!(
        request["tasks"],
        json!([{"taskId": "noop", "env": "prebuilt/noop", "episodes": 5}])
    );

    let args = run_args(&["a", "b", "noop", "--checkpoint", "best"]);
    let refused = build_request(&args, &args.names[..2], "prebuilt/noop", &[]).unwrap_err();
    assert!(
        refused.to_string().contains("exactly one model"),
        "{refused}"
    );
    assert!(
        crate::cli::Cli::try_parse_from(["rlmesh", "eval", "run", "-f", "r.json", "-n", "3"])
            .is_err()
    );
    assert!(crate::cli::Cli::try_parse_from(["rlmesh", "eval", "run"]).is_err());
}

#[test]
fn a_run_says_how_often_a_model_replans_and_who_said_so() {
    for (every, says) in [
        (
            10,
            "eval run: model smolvla/libero is asked to replan every 10 steps (as given)",
        ),
        (
            1,
            "eval run: model smolvla/libero is asked to replan every step (as given)",
        ),
    ] {
        let replan = Replan {
            every,
            from: "as given".into(),
        };
        assert_eq!(replan_line("prebuilt/smolvla/libero", &replan), says);
    }
}

#[test]
fn a_models_describe_label_that_is_not_json_is_a_warning() {
    let config = |label: &str| ImageConfig {
        labels: [(DESCRIBE_LABEL.to_string(), label.to_string())].into(),
        ..Default::default()
    };
    let mut told = Vec::new();
    let read = model_describe("m:1", &config(r#"{"native_chunk": 8}"#), &mut told).unwrap();
    assert_eq!((read, told.len()), (json!({"native_chunk": 8}), 0));
    let read = model_describe("m:1", &config("{"), &mut told).unwrap();
    let told = String::from_utf8(told).unwrap();
    assert_eq!(read, Value::Null);
    assert!(
        told.starts_with("warning: m:1: its describe envelope is not JSON"),
        "{told}"
    );
}

#[test]
fn a_local_task_runs_on_one_env_container_and_draws_the_seeds_of_any_split() {
    let catalog: Vec<Value> = ["box4-disc2", "box4-disc2/slow"]
        .iter()
        .map(|id| json!({"id": id, "params": {}}))
        .collect();
    let images = Images {
        models: [("m".to_string(), ImageEntry::default())].into(),
        envs: [(
            "e".to_string(),
            ImageEntry {
                describe: json!({"variants": {"catalog": catalog}}),
                ..Default::default()
            },
        )]
        .into(),
    };
    let typed = json!({
        "models": [{"model": "m"}],
        "tasks": [{"taskId": "box4-disc2", "env": "e", "episodes": 4},
                  {"taskId": "box4-disc2/slow", "env": "e", "episodes": 4, "seed": 7}],
    });
    let mut split = typed.clone();
    for task in split["tasks"].as_array_mut().unwrap() {
        task["workers"] = json!(4);
    }
    let compile = |document: &Value, local: bool| {
        let request = EvalRequest::parse(document).unwrap();
        let request = if local {
            one_worker_per_task(request)
        } else {
            request
        };
        plan::compile(&request, &images).unwrap()
    };
    let seeds = |plan: &Plan| {
        let mut tasks: BTreeMap<String, Vec<i64>> = BTreeMap::new();
        for w in &plan.workloads {
            tasks
                .entry(w.task.clone())
                .or_default()
                .extend(w.episode_seeds());
        }
        tasks.values_mut().for_each(|s| s.sort_unstable());
        tasks
    };
    let local = compile(&typed, true);
    assert_eq!(local.workloads.len(), 2);
    for (name, plan) in [
        ("--workers 4", compile(&split, true)),
        ("platform default", compile(&typed, false)),
    ] {
        assert_eq!(plan.workloads.len(), 8, "{name}");
        assert_eq!(seeds(&plan), seeds(&local), "{name}");
    }
}

#[test]
fn a_task_names_a_scenario_or_expands_a_group() {
    let offered = noop_scenarios();
    let tasks = |asked: &[&str]| {
        let asked: Vec<String> = asked.iter().map(|t| t.to_string()).collect();
        expand_tasks("prebuilt/noop", &offered, &asked)
    };
    for (asked, want) in [
        (&["box4-disc2"][..], &["box4-disc2"][..]),
        (&["box4-disc2/slow"], &["box4-disc2/slow"]),
        (&["tasks"], &["tasks/box4-disc2", "tasks/box2-multi"]),
        (
            &["box2-multi", "tasks"],
            &["box2-multi", "tasks/box4-disc2", "tasks/box2-multi"],
        ),
    ] {
        assert_eq!(tasks(asked).unwrap(), want, "{asked:?}");
    }
    for (asked, says) in [
        (&[][..], "marks no default task"),
        (&["slow"], "no single scenario or group \"slow\""),
        (&["box9"], "box4-disc2: box4-disc2/slow, box4-disc2/flaky"),
    ] {
        let error = tasks(asked).unwrap_err().to_string();
        assert!(error.contains(says), "{asked:?}: {error}");
    }
    assert_eq!(expand_tasks("prebuilt/hello", &[], &[]).unwrap(), ["hello"]);
}

#[test]
fn a_name_is_a_reference_a_labelled_local_build_a_local_image_or_the_registry() {
    let labelled = |image: &str, name: &str, id: &str| Labelled {
        image: image.into(),
        name: name.into(),
        id: id.into(),
    };
    let local = [
        labelled("rlmesh-noop-env:dev", "noop", "sha256:env"),
        labelled("rlmesh-noop-env:latest", "noop", "sha256:old"),
        labelled(
            "registry.rlmesh.dev/prebuilt/noop:latest",
            "noop",
            "sha256:pulled",
        ),
        labelled("rlmesh-noop-base:dev", "noop-base", "sha256:base"),
        labelled("mine/noop-base:dev", "noop-base", "sha256:base"),
        labelled("a:dev", "twice", "sha256:a"),
        labelled("b:dev", "twice", "sha256:b"),
    ];
    let exists = |image: &str| image == "hello:1";
    let found = |name: &str, tag: &str| locate(&request_name(name), tag, &local, exists);
    for (name, tag, image, how) in [
        ("noop", "dev", "rlmesh-noop-env:dev", "local build"),
        ("noop", "latest", "rlmesh-noop-env:latest", "local build"),
        ("noop:dev", "latest", "rlmesh-noop-env:dev", "local build"),
        ("noop/base", "dev", "mine/noop-base:dev", "local build"),
        (
            "noop/base",
            "latest",
            "registry.rlmesh.dev/prebuilt/noop/base:latest",
            "registry",
        ),
        ("hello:1", "dev", "hello:1", "local image"),
        ("docker://hello:1", "dev", "hello:1", "as given"),
        (
            "ghcr.io/acme/env:1",
            "dev",
            "ghcr.io/acme/env:1",
            "as given",
        ),
        (
            "prebuilt/noop@sha256:abc",
            "dev",
            "registry.rlmesh.dev/prebuilt/noop@sha256:abc",
            "registry",
        ),
        ("noop@sha256:abc", "dev", "noop@sha256:abc", "as given"),
    ] {
        assert_eq!(
            found(name, tag).unwrap(),
            (image.to_string(), how),
            "{name} at {tag}"
        );
    }
    let error = found("twice", "dev").unwrap_err().to_string();
    assert!(error.contains("a:dev, b:dev"), "{error}");
    assert!(found("walk:RC1", "dev").is_ok());
    let error = found("walk:WalkEnv", "dev").unwrap_err().to_string();
    assert!(error.contains("`rlmesh check walk:WalkEnv`"), "{error}");
    assert_eq!(request_name("sha256:abc"), "sha256:abc");
    assert_eq!(request_name("prebuilt/noop"), "prebuilt/noop");
}

#[test]
fn docker_has_gpus_through_the_nvidia_runtime_or_a_cdi_device() {
    for (info, want) in [
        (json!({"Runtimes": {"runc": {}, "nvidia": {}}}), true),
        (
            json!({"Runtimes": {"runc": {}}, "DiscoveredDevices": [{"Source": "cdi", "ID": "nvidia.com/gpu=all"}]}),
            true,
        ),
        (
            json!({"Runtimes": {"runc": {}}, "DiscoveredDevices": [{"Source": "cdi", "ID": "vendor.com/fpga=0"}]}),
            false,
        ),
        (json!({"Runtimes": {"runc": {}}}), false),
        (Value::Null, false),
    ] {
        assert_eq!(has_gpus(&info), want, "{info}");
    }
}

#[test]
fn a_shard_runs_its_plan_seeds_when_its_trial_base_does_not_carry_its_slot() {
    let mut plan = Plan {
        models: Vec::new(),
        workloads: Vec::new(),
        inference_delay: None,
        warnings: Vec::new(),
    };
    for (id, offset, trial) in [
        ("first", 0, None),
        ("taken", 3, Some(3)),
        ("not taken", 3, None),
    ] {
        plan.workloads.push(Workload {
            id: id.into(),
            seed_slot_offset: offset,
            trial_index_base: trial,
            ..workload(2)
        });
    }
    let seeds = route_seeds(&plan);
    assert_eq!(seeds.keys().copied().collect::<Vec<_>>(), ["not taken"]);
    assert_eq!(seeds["not taken"], plan.workloads[2].episode_seeds());
}

#[cfg(unix)]
#[test]
fn an_interrupted_or_failed_runner_fails_the_run() {
    use std::os::unix::process::ExitStatusExt;
    let complete = "{\"workload\":\"a\",\"status\":\"done\"}\n";
    let cut = format!("{complete}{{\"workload\":\"b\",\"sta");
    for (raw, text, want, read) in [
        (0, complete, None, Some(1)),
        (1 << 8, complete, Some(1), Some(1)),
        (1 << 8, "", Some(1), Some(0)),
        (130 << 8, complete, Some(130), Some(1)),
        (2, cut.as_str(), Some(130), Some(1)),
        (9, cut.as_str(), Some(137), Some(1)),
        (15, "", Some(143), Some(0)),
        (0, cut.as_str(), None, None),
    ] {
        let exit = std::process::ExitStatus::from_raw(raw);
        assert_eq!(exit_code(exit), want, "{raw}");
        let got = read_verdicts(text, exit).ok().map(|v| v.len());
        assert_eq!(got, read, "{raw}: {text:?}");
    }
}

#[test]
fn resume_skips_only_bundles_that_hold_the_planned_episodes() {
    let dir = tempfile::tempdir().unwrap();
    let planned = workload(3);
    let seeds = planned.episode_seeds();
    for (name, recorded_seeds, want) in [
        ("complete", seeds.clone(), true),
        ("short", seeds[..2].to_vec(), false),
        ("other seeds", vec![1, 2, 3], false),
    ] {
        let result = rlmesh::RunResult {
            episodes: recorded_seeds
                .iter()
                .enumerate()
                .map(|(index, seed)| rlmesh::EpisodeResult {
                    index: index as i64,
                    seed: Some(*seed),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        let bundle = dir.path().join(name);
        result.save(&bundle, Default::default()).unwrap();
        assert_eq!(recorded(&bundle, &planned), want, "{name}");
    }
    assert!(!recorded(&dir.path().join("missing"), &planned));
}

#[test]
fn a_request_sets_its_timing_and_each_old_field_names_the_new_one() {
    let request = |replan: &str, delay: &str| {
        json!({
            "models": [{"model": "m"}],
            "tasks": [{"taskId": "t", "env": "e", "episodes": 1}],
            replan: 4,
            delay: 2,
        })
    };
    let parsed = EvalRequest::parse(&request("replanEvery", "inferenceDelay")).unwrap();
    assert_eq!(parsed.replan_every, Some(4));
    assert_eq!(parsed.inference_delay, Some(2));
    let refused = EvalRequest::parse(&request("maxActionChunk", "asyncPrefetchLead"))
        .unwrap_err()
        .to_string();
    for renamed in [
        "maxActionChunk: it is replanEvery in rlmesh 0.2",
        "asyncPrefetchLead: it is inferenceDelay in rlmesh 0.2",
    ] {
        assert!(refused.contains(renamed), "{refused}");
    }
}
