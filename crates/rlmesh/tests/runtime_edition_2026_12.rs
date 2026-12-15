use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use rlmesh::binding::runtime::{RuntimeError, RuntimeReport, RuntimeSessionSpec};
use rlmesh::binding::{Edition, EditionDefaults};
use rlmesh_proto::core::v1::AutoresetMode;
use rlmesh_proto::spaces::v1::{MetaMap, meta_value};
use serde_json::{Value, json};

#[path = "runtime_common/mod.rs"]
mod common;

use common::*;

const REFUSAL_PREFIX_CHARS: usize = 100;

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/runtime/2026.12")
        .join(format!("{name}.json"))
}

fn assert_frozen(name: &str, record: &Value) {
    let got = format!(
        "{}\n",
        serde_json::to_string_pretty(record).expect("the scenario record serializes")
    );
    let path = fixture_path(name);
    if std::env::var("RLMESH_UPDATE_FIXTURES").as_deref() == Ok("1") {
        let parent = path.parent().expect("fixture path has a parent");
        std::fs::create_dir_all(parent).expect("the fixture directory is writable");
        std::fs::write(&path, &got).expect("the fixture is writable");
        return;
    }
    let want = std::fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("{name}: cannot read fixture {}: {err}", path.display()));
    assert_eq!(
        got,
        want,
        "{name}: workflow edition 2026.12 behavior changed (this is a sealed-edition break, not a \
         golden to update); the fix is a new edition, never an edit of {}",
        path.display()
    );
}

#[derive(Default)]
struct Ids(Vec<String>);

impl Ids {
    fn label(&mut self, id: &str) -> String {
        let position = match self.0.iter().position(|seen| seen == id) {
            Some(position) => position,
            None => {
                self.0.push(id.to_string());
                self.0.len() - 1
            }
        };
        format!("ep-{}", position + 1)
    }

    fn labels(&mut self, ids: &[String]) -> Vec<String> {
        ids.iter().map(|id| self.label(id)).collect()
    }

    fn rank(&self, label: &str) -> usize {
        label
            .trim_start_matches("ep-")
            .parse::<usize>()
            .unwrap_or_default()
    }
}

fn report_record(report: &RuntimeReport) -> Value {
    let episodes: Vec<Value> = report
        .episodes
        .iter()
        .map(|episode| {
            json!({
                "episode_index": episode.episode_index,
                "env_index": episode.env_index,
                "seed": episode.seed,
                "trial_index": episode.trial_index,
                "step_count": episode.step_count,
                "cumulative_reward": episode.cumulative_reward,
                "terminated": episode.terminated,
                "truncated": episode.truncated,
                "success": episode.success,
            })
        })
        .collect();
    json!({
        "total_steps": report.total_steps,
        "total_episodes": report.total_episodes,
        "episodes": episodes,
    })
}

fn hook_events(hooks: &RecordingHooks, ids: &mut Ids) -> Value {
    let events = hooks
        .events
        .lock()
        .expect("event recorder lock poisoned")
        .clone();
    let rows: Vec<Value> = events
        .into_iter()
        .map(|(kind, episode_ids)| json!({"event": kind, "episodes": ids.labels(&episode_ids)}))
        .collect();
    Value::Array(rows)
}

fn model_lifecycle(model: &TestModel, ids: &mut Ids) -> Value {
    let calls = model
        .lifecycle
        .lock()
        .expect("lifecycle lock poisoned")
        .clone();
    let rows: Vec<Value> = calls
        .into_iter()
        .map(|(call, episode_ids)| {
            let mut labels = ids.labels(&episode_ids);
            if call == "evict" {
                labels.sort_by_key(|label| ids.rank(label));
            }
            json!({"call": call, "episodes": labels})
        })
        .collect();
    Value::Array(rows)
}

fn ledger(model: &TestModel) -> Value {
    let entries = model.ledger.lock().expect("ledger poisoned").clone();
    let rows: Vec<Value> = entries
        .into_iter()
        .map(|(history, own)| {
            json!({
                "history": history.iter().map(|(step, byte)| json!([step, byte])).collect::<Vec<_>>(),
                "own": json!([own.0, own.1]),
            })
        })
        .collect();
    Value::Array(rows)
}

fn meta_text(value: &rlmesh_proto::spaces::v1::MetaValue) -> Value {
    match value.kind.as_ref() {
        Some(meta_value::Kind::Text(text)) => json!(text),
        Some(meta_value::Kind::Integer(number)) => json!(number),
        Some(meta_value::Kind::Number(number)) => json!(number),
        Some(meta_value::Kind::Bool(flag)) => json!(flag),
        _ => json!("<non-scalar>"),
    }
}

fn meta_record(meta: &Option<MetaMap>) -> Value {
    let Some(meta) = meta else {
        return Value::Null;
    };
    let mut entries: Vec<(&String, Value)> = meta
        .entries
        .iter()
        .map(|(key, value)| (key, meta_text(value)))
        .collect();
    entries.sort_by(|left, right| left.0.cmp(right.0));
    Value::Array(
        entries
            .into_iter()
            .map(|(key, value)| json!([key, value]))
            .collect(),
    )
}

fn meta_records(metas: &[Option<MetaMap>]) -> Value {
    Value::Array(metas.iter().map(meta_record).collect())
}

fn option_records(options: &[Option<rlmesh_spaces::MetaMap>]) -> Value {
    let wire: Vec<Option<MetaMap>> = options
        .iter()
        .map(|options| {
            options
                .as_ref()
                .map(rlmesh::binding::data::meta_map_to_proto)
        })
        .collect();
    meta_records(&wire)
}

fn observations(hooks: &RecordingHooks, ids: &mut Ids) -> Value {
    let emitted = hooks
        .emitted_observations
        .lock()
        .expect("emitted observation recorder lock poisoned")
        .clone();
    let rows: Vec<Value> = emitted
        .into_iter()
        .map(|observation| {
            json!({
                "episodes": ids.labels(&observation.episode_ids),
                "observation": observation.observation,
                "raw_observation": observation.observation,
                "infos": meta_record(&observation.infos),
            })
        })
        .collect();
    Value::Array(rows)
}

async fn refusal_prefix(spec: RuntimeSessionSpec) -> Value {
    let error = new_driver(
        spec,
        TestEnv::default(),
        TestModel::default(),
        Arc::new(RecordingHooks::default()),
    )
    .run()
    .await
    .expect_err("the runtime refuses the spec");
    assert!(
        matches!(error, RuntimeError::InvalidSpec(_)),
        "a refused spec fails validation, not the run: {error}"
    );
    json!(
        error
            .to_string()
            .chars()
            .take(REFUSAL_PREFIX_CHARS)
            .collect::<String>()
    )
}

fn unknown_edition_refusal_prefix(edition: &str) -> Value {
    let unknown = rlmesh::binding::Edition::parse(edition)
        .expect_err("the runtime refuses an edition this build does not know");
    json!(
        unknown
            .to_string()
            .chars()
            .take(REFUSAL_PREFIX_CHARS)
            .collect::<String>()
    )
}

#[test]
fn every_edition_defaults_field_is_pinned_by_a_scenario() {
    let EditionDefaults {
        default_max_episode_steps,
        trial_index_option_key,
        driver_owned_reset_modes,
        success_info_keys,
        conformance_warning_info_key,
    } = *rlmesh::binding::edition_defaults(Edition::E2026_12);

    assert_eq!(default_max_episode_steps, 100_000);
    assert_eq!(trial_index_option_key, "trial_index");
    assert_eq!(
        driver_owned_reset_modes,
        [AutoresetMode::Disabled, AutoresetMode::Unspecified]
    );
    assert_eq!(success_info_keys, ["is_success", "success", "task_success"]);
    assert_eq!(conformance_warning_info_key, "rlmesh.conformance.warning");
}

#[tokio::test]
async fn scenario_01_disabled_single_env_episode() {
    let env = TestEnv {
        final_info: Some(meta_map("is_success", meta_value::Kind::Bool(true))),
        ..Default::default()
    };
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
    .expect("the single-episode route completes");

    let ids = &mut Ids::default();
    let record = json!({
        "report": report_record(&report),
        "hook_events": hook_events(&hooks, ids),
        "model_lifecycle": model_lifecycle(&model, ids),
        "observations": observations(&hooks, ids),
        "step_infos": meta_records(&hooks.step_infos.lock().expect("step info lock poisoned")),
        "env": {
            "reset_seeds": json!(*env.reset_seeds.lock().expect("reset seed lock poisoned")),
            "reset_options": option_records(&env.reset_options.lock().expect("reset option lock poisoned")),
            "closed": env.closed.load(Ordering::SeqCst),
        },
        "model_closed": model.closed.load(Ordering::SeqCst),
        "session_ended": hooks.ended.load(Ordering::SeqCst),
    });
    assert_frozen("01-disabled-single-env-episode", &record);
}

#[tokio::test]
async fn scenario_02_next_step_roll_timing() {
    let wide_env = VectorTestEnv::new(vec![2, 3, 2, 4]);
    let wide_model = TestModel::default();
    let wide_hooks = Arc::new(RecordingHooks::default());
    let wide = new_driver(
        vector_spec(4, 8),
        wide_env.clone(),
        wide_model.clone(),
        wide_hooks.clone(),
    )
    .run()
    .await
    .expect("the vector route completes");

    let roll_env = VectorTestEnv::new(vec![1, 1]);
    let roll_hooks = Arc::new(RecordingHooks::default());
    new_driver(
        vector_spec(2, 4),
        roll_env,
        TestModel::default(),
        roll_hooks.clone(),
    )
    .run()
    .await
    .expect("the rolling route completes");

    let budget_hooks = Arc::new(RecordingHooks::default());
    let budget_model = TestModel::default();
    let budget = new_driver(
        vector_spec(2, 4),
        VectorTestEnv::new(vec![1, 3]),
        budget_model.clone(),
        budget_hooks.clone(),
    )
    .run()
    .await
    .expect("the budgeted route completes");

    let wide_ids = &mut Ids::default();
    let roll_ids = &mut Ids::default();
    let budget_ids = &mut Ids::default();
    let record = json!({
        "four_lanes": {
            "report": report_record(&wide),
            "env_resets": wide_env.reset_seeds.lock().expect("reset seed lock poisoned").len(),
            "predicts": wide_model.predicts.load(Ordering::SeqCst),
            "hook_events": hook_events(&wide_hooks, wide_ids),
        },
        "simultaneous_roll": {
            "step_infos": meta_records(&roll_hooks.step_infos.lock().expect("step info lock poisoned")),
            "observations": observations(&roll_hooks, roll_ids),
        },
        "budget_ends_a_roll": {
            "report": report_record(&budget),
            "hook_events": hook_events(&budget_hooks, budget_ids),
            "model_lifecycle": model_lifecycle(&budget_model, budget_ids),
        },
    });
    assert_frozen("02-next-step-roll-timing", &record);
}

#[tokio::test]
async fn scenario_03_next_step_mints_no_trial_ordinal() {
    let mut runs = Vec::new();
    for base in [None, Some(0)] {
        let env = VectorTestEnv::new(vec![2, 3]);
        let hooks = Arc::new(RecordingHooks::default());
        let mut spec = vector_spec(2, 4);
        spec.trial_index_base = base;
        declare_reset_options(&mut spec, &["trial_index"]);
        let report = new_driver(spec, env.clone(), TestModel::default(), hooks.clone())
            .run()
            .await
            .expect("the declared NEXT_STEP route completes");
        runs.push(json!({
            "trial_index_base": base,
            "report": report_record(&report),
            "reset_options": option_records(&env.reset_options.lock().expect("reset option lock poisoned")),
            "started_trials": json!(*hooks.started_trials.lock().expect("started trial lock poisoned")),
            "completed_trials": json!(*hooks.completed_trials.lock().expect("completed trial lock poisoned")),
        }));
    }
    assert_frozen("03-next-step-mints-no-trial-ordinal", &json!(runs));
}

#[tokio::test]
async fn scenario_04_runtime_truncation_ledger() {
    let env = EndlessEnv::default();
    let hooks = Arc::new(RecordingHooks::default());
    let spec = RuntimeSessionSpec {
        max_episodes: Some(3),
        max_episode_steps: Some(4),
        ..one_episode_spec()
    };
    let report = new_driver(spec, env.clone(), TestModel::default(), hooks.clone())
        .run()
        .await
        .expect("the truncating route completes");

    let (steps, resets) = {
        let state = env.inner.lock().expect("endless env lock poisoned");
        (state.steps, state.resets)
    };
    let ids = &mut Ids::default();
    let record = json!({
        "report": report_record(&report),
        "env": {"steps": steps, "resets": resets},
        "hook_events": hook_events(&hooks, ids),
        "distinct_completions": hooks.completed_ids().len(),
    });
    assert_frozen("04-runtime-truncation-ledger", &record);
}

#[tokio::test]
async fn scenario_05_default_truncation_bound() {
    let env = EndlessEnv::default();
    let report = new_driver(
        one_episode_spec(),
        env.clone(),
        TestModel {
            replay_frames: 99,
            ..Default::default()
        },
        Arc::new(RecordingHooks::default()),
    )
    .run()
    .await
    .expect("the unbounded env is truncated at the built-in bound");

    let steps = env.inner.lock().expect("endless env lock poisoned").steps;
    let record = json!({
        "report": report_record(&report),
        "env_steps": steps,
    });
    assert_frozen("05-default-truncation-bound", &record);
}

#[tokio::test]
async fn scenario_06_chunk_replay() {
    let replay_env = TestEnv {
        terminal_after: 6,
        ..Default::default()
    };
    let replay_model = TestModel {
        replay_frames: 2,
        ..Default::default()
    };
    let replay_hooks = Arc::new(RecordingHooks::default());
    let replay = new_driver(
        one_episode_spec(),
        replay_env.clone(),
        replay_model.clone(),
        replay_hooks.clone(),
    )
    .run()
    .await
    .expect("the chunked route completes");

    let stale_model = TestModel {
        replay_frames: 2,
        predict_delay: Some(Duration::from_millis(20)),
        ..Default::default()
    };
    let stale_spec = RuntimeSessionSpec {
        max_episodes: Some(2),
        ..one_episode_spec()
    };
    let stale = new_driver(
        stale_spec,
        TestEnv {
            terminal_after: 3,
            ..Default::default()
        },
        stale_model.clone(),
        Arc::new(RecordingHooks::default()),
    )
    .with_prefetch(1)
    .run()
    .await
    .expect("the prefetching route completes");
    let first_plans: Vec<u8> = ledger_per_episode(&stale_model)
        .iter()
        .filter_map(|(_, entries)| entries.first().map(|(_, own)| own.1))
        .collect();

    let lanes_env = EchoVectorEnv::new(0, vec![2, 3]);
    let lanes_model = EchoModel {
        chunk: 4,
        ..Default::default()
    };
    echo_run(lanes_env.clone(), lanes_model.clone(), 4).await;

    let record = json!({
        "replay": {
            "report": report_record(&replay),
            "predicts": replay_model.predicts.load(Ordering::SeqCst),
            "env_steps": replay_env.step_count.load(Ordering::SeqCst),
            "observations_emitted": replay_hooks.emitted_observations.lock().expect("observation lock poisoned").len(),
            "actions_received": replay_hooks.actions.load(Ordering::SeqCst),
            "ledger": ledger(&replay_model),
        },
        "stale_chunk_across_a_boundary": {
            "report": report_record(&stale),
            "episodes_in_ledger": first_plans.len(),
            "first_plan_observation_per_episode": first_plans,
        },
        "prefetching_whole_batch_tripwire": {
            "two_lanes": chunked_run_logs(vec![2, 3]).await.matches("chunk replay is whole-batch").count(),
            "one_lane": chunked_run_logs(vec![2]).await.matches("chunk replay is whole-batch").count(),
        },
        "lockstep_per_lane_replay": {
            "predict_rows": lanes_model.rows.lock().expect("row recorder poisoned").clone(),
            "played_per_lane": (0..2).map(|lane| lanes_env.lane_played(lane)).collect::<Vec<_>>(),
        },
    });
    assert_frozen("06-chunk-replay", &record);
}

#[tokio::test]
async fn scenario_07_observation_history() {
    let mut leads = Vec::new();
    for lead in 0u32..3 {
        let model = TestModel {
            replay_frames: 3,
            wants_history: true,
            ..Default::default()
        };
        let report = new_driver(
            one_episode_spec(),
            TestEnv {
                terminal_after: 9,
                ..Default::default()
            },
            model.clone(),
            Arc::new(RecordingHooks::default()),
        )
        .with_prefetch(lead)
        .run()
        .await
        .expect("the history route completes");
        let entries = model.ledger.lock().expect("ledger poisoned").clone();
        leads.push(json!({
            "prefetch_lead": lead,
            "report": report_record(&report),
            "predicts": model.predicts.load(Ordering::SeqCst),
            "ledger": ledger(&model),
            "delivered_steps": delivered_steps(&entries),
        }));
    }

    let across_model = TestModel {
        replay_frames: 2,
        wants_history: true,
        predict_delay: Some(Duration::from_millis(20)),
        ..Default::default()
    };
    let across_spec = RuntimeSessionSpec {
        max_episodes: Some(2),
        ..one_episode_spec()
    };
    let across = new_driver(
        across_spec,
        TestEnv {
            terminal_after: 3,
            ..Default::default()
        },
        across_model.clone(),
        Arc::new(RecordingHooks::default()),
    )
    .with_prefetch(1)
    .run()
    .await
    .expect("the route prefetching across a reset completes");
    let per_episode = ledger_per_episode(&across_model);
    let contiguous_once = per_episode.iter().all(|(_, entries)| {
        let steps = delivered_steps(entries);
        let first = steps.first().copied().unwrap_or_default();
        steps == (first..first + steps.len() as i64).collect::<Vec<_>>()
    });

    let bare_model = TestModel {
        replay_frames: 3,
        ..Default::default()
    };
    new_driver(
        one_episode_spec(),
        TestEnv {
            terminal_after: 9,
            ..Default::default()
        },
        bare_model.clone(),
        Arc::new(RecordingHooks::default()),
    )
    .run()
    .await
    .expect("the route without history completes");
    let bare = bare_model.ledger.lock().expect("ledger poisoned").clone();

    let record = json!({
        "prefetch_leads": leads,
        "across_a_reset": {
            "report": report_record(&across),
            "episodes_in_ledger": per_episode.len(),
            "each_step_once_and_contiguous": contiguous_once,
        },
        "without_history": {
            "predicts": bare.len(),
            "rows_per_predict": bare.iter().map(|(rows, _)| rows.len()).collect::<Vec<_>>(),
            "step_per_predict": bare.iter().map(|(_, own)| own.0).collect::<Vec<_>>(),
        },
    });
    assert_frozen("07-observation-history", &record);
}

#[tokio::test]
async fn scenario_08_lane_accounting() {
    let env = LaneTestEnv::new(vec![
        (2, Duration::from_millis(20)),
        (5, Duration::from_millis(40)),
        (1, Duration::ZERO),
    ]);
    let model = TestModel::default();
    let report = new_driver(
        lane_spec(3, 7, (100..110).collect()),
        env.clone(),
        model.clone(),
        Arc::new(RecordingHooks::default()),
    )
    .run()
    .await
    .expect("the lane route completes");
    let mut by_slot = report.episodes.clone();
    by_slot.sort_by_key(|episode| episode.episode_index);
    let slots: Vec<Value> = by_slot
        .iter()
        .map(|episode| json!([episode.episode_index, episode.seed, episode.step_count]))
        .collect();
    let mut lanes_used: Vec<i32> = report
        .episodes
        .iter()
        .map(|episode| episode.env_index)
        .collect();
    lanes_used.sort_unstable();
    lanes_used.dedup();
    let mut reset_seeds: Vec<i64> = env
        .inner
        .lock()
        .expect("lane env state lock poisoned")
        .resets
        .iter()
        .filter_map(|(_, seed)| *seed)
        .collect();
    reset_seeds.sort_unstable();

    let idle_env = LaneTestEnv::new(vec![(1, Duration::ZERO); 4]);
    let idle_hooks = Arc::new(RecordingHooks::default());
    let idle = new_driver(
        lane_spec(4, 2, Vec::new()),
        idle_env.clone(),
        TestModel::default(),
        idle_hooks.clone(),
    )
    .run()
    .await
    .expect("the surplus-lane route completes");
    let idle_events: Vec<Vec<&'static str>> = idle_hooks
        .completed_ids()
        .iter()
        .map(|id| idle_hooks.events_for(id))
        .collect();

    let record = json!({
        "budgeted_slots": {
            "total_episodes": report.total_episodes,
            "slot_seed_steps": slots,
            "lanes_used": lanes_used,
            "reset_seeds": reset_seeds,
            "env_closes": env.closed.load(Ordering::SeqCst),
            "model_closed": model.closed.load(Ordering::SeqCst),
        },
        "surplus_lanes_idle": {
            "total_episodes": idle.total_episodes,
            "env_resets": idle_env.inner.lock().expect("lane env state lock poisoned").resets.len(),
            "events_per_completed_episode": idle_events,
        },
    });
    assert_frozen("08-lane-accounting", &record);
}

#[tokio::test]
async fn scenario_09_episode_id_and_trial_authority() {
    let model = TestModel::default();
    new_driver(
        one_episode_spec(),
        TestEnv::default(),
        model.clone(),
        Arc::new(RecordingHooks::default()),
    )
    .run()
    .await
    .expect("the single-episode route completes");
    let evicted = model
        .reset_adapters
        .lock()
        .expect("reset_adapter recorder lock poisoned")
        .clone();
    let minted: Vec<Value> = evicted
        .iter()
        .flatten()
        .map(|id| {
            json!({
                "len": id.len(),
                "hyphens": id.matches('-').count(),
                "version_nibble": id.chars().nth(14),
            })
        })
        .collect();

    let seeded = RuntimeSessionSpec {
        base_seed: Some(1234),
        max_episodes: Some(2),
        ..one_episode_spec()
    };
    let mut runs = Vec::new();
    let mut hook_seeds = Vec::new();
    for _ in 0..2 {
        let env = TestEnv::default();
        let hooks = Arc::new(RecordingHooks::default());
        new_driver(
            seeded.clone(),
            env.clone(),
            TestModel::default(),
            hooks.clone(),
        )
        .run()
        .await
        .expect("the seeded route completes");
        runs.push(
            env.reset_seeds
                .lock()
                .expect("reset seed lock poisoned")
                .clone(),
        );
        hook_seeds.push(json!({
            "started": json!(*hooks.started_seeds.lock().expect("started seed lock poisoned")),
            "completed": json!(*hooks.completed_seeds.lock().expect("completed seed lock poisoned")),
        }));
    }

    let declared_env = TestEnv::default();
    let mut declared_spec = trial_spec(3, &["trial_index"]);
    declared_spec.trial_index_base = Some(100);
    let declared = new_driver(
        declared_spec,
        declared_env.clone(),
        TestModel::default(),
        Arc::new(RecordingHooks::default()),
    )
    .run()
    .await
    .expect("the declaring route completes");
    let undeclared_env = TestEnv::default();
    let undeclared = new_driver(
        trial_spec(2, &[]),
        undeclared_env.clone(),
        TestModel::default(),
        Arc::new(RecordingHooks::default()),
    )
    .run()
    .await
    .expect("the undeclared route completes");

    let record = json!({
        "reset_adapter_calls": evicted.len(),
        "minted_episode_ids": minted,
        "deterministic_seeds": {
            "reset_seeds": runs,
            "hook_seeds": hook_seeds,
        },
        "declared_env": {
            "delivered_ordinals": declared_env
                .reset_options
                .lock()
                .expect("reset option lock poisoned")
                .iter()
                .map(recorded_trial)
                .collect::<Vec<_>>(),
            "reported_ordinals": declared.episodes.iter().map(|episode| episode.trial_index).collect::<Vec<_>>(),
        },
        "undeclared_env": {
            "reset_options": option_records(&undeclared_env.reset_options.lock().expect("reset option lock poisoned")),
            "reported_ordinals": undeclared.episodes.iter().map(|episode| episode.trial_index).collect::<Vec<_>>(),
        },
    });
    assert_frozen("09-episode-id-and-trial-authority", &record);
}

#[tokio::test]
async fn scenario_10_refusal_set() {
    let same_step = RuntimeSessionSpec {
        env_contract: rlmesh_proto::core::v1::EnvContract {
            autoreset_mode: rlmesh_proto::core::v1::AutoresetMode::SameStep as i32,
            ..one_episode_spec().env_contract
        },
        ..one_episode_spec()
    };
    let unknown_autoreset = RuntimeSessionSpec {
        env_contract: rlmesh_proto::core::v1::EnvContract {
            autoreset_mode: 99,
            ..one_episode_spec().env_contract
        },
        ..one_episode_spec()
    };
    let lockstep_vector = RuntimeSessionSpec {
        env_contract: rlmesh_proto::core::v1::EnvContract {
            autoreset_mode: rlmesh_proto::core::v1::AutoresetMode::Disabled as i32,
            ..vector_spec(2, 2).env_contract
        },
        ..vector_spec(2, 2)
    };
    let record = json!({
        "same_step_autoreset": refusal_prefix(same_step).await,
        "unknown_autoreset_mode": refusal_prefix(unknown_autoreset).await,
        "lockstep_vector_without_next_step": refusal_prefix(lockstep_vector).await,
        "unknown_edition": unknown_edition_refusal_prefix("2020.01"),
    });
    assert_frozen("10-refusal-set", &record);
}
