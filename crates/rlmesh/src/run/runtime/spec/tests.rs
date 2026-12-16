use std::time::Duration;

use rlmesh_spaces::{AutoresetMode, EnvContract, MetaMap, MetaValue, SpaceSpec};
use serde_json::json;

use crate::editions::DriverDefaults;

use super::{
    ENV_REQUIRES_EPISODE_CAP_KEY, ENV_RESET_OPTIONS_KEY, RuntimeLimits, RuntimeSessionSpec,
    TRIAL_INDEX_OPTION, declares_reset_option, reset_options_for,
};

fn valid_spec() -> RuntimeSessionSpec {
    RuntimeSessionSpec {
        session_id: "session".to_string(),
        env_id: "env-id".to_string(),
        env_component_id: "env".to_string(),
        model_component_id: "model".to_string(),
        driver_defaults: DriverDefaults::unpublished(),
        env_contract: EnvContract {
            observation_space: Some(SpaceSpec::default()),
            action_space: Some(SpaceSpec::default()),
            num_envs: 1,
            ..Default::default()
        },
        num_envs: 1,
        episode_seeds: Vec::new(),
        base_seed: None,
        seed_key: String::new(),
        max_episodes: Some(1),
        trial_index_base: None,
        max_episode_steps: None,
        max_episode_seconds: None,
        close_env_on_end: true,
        close_model_on_end: false,
        subset_step: false,
        limits: RuntimeLimits::default(),
    }
}

#[test]
fn validate_rejects_a_trial_base_the_env_owns_the_resets_for() {
    let mut spec = valid_spec();
    spec.trial_index_base = Some(5);
    assert!(spec.validate().is_ok());

    spec.env_contract.autoreset_mode = AutoresetMode::NextStep;
    let error = spec.validate().unwrap_err();
    assert!(
        error.contains("trial_index_base requires an env with autoreset disabled"),
        "expected the driver-owned-reset rule, got: {error}"
    );
}

#[test]
fn validate_refuses_an_uncapped_run_against_an_env_that_requires_a_cap() {
    let mut spec = valid_spec();
    let declared = |flag: bool| -> MetaMap {
        [(
            ENV_REQUIRES_EPISODE_CAP_KEY.to_string(),
            MetaValue::Bool(flag),
        )]
        .into()
    };
    spec.env_contract.metadata = Some(declared(false));
    assert!(spec.validate().is_ok());

    spec.env_contract.metadata = Some(declared(true));
    let error = spec.validate().unwrap_err();
    assert!(error.contains("requires_episode_cap"), "got: {error}");

    spec.max_episode_steps = Some(520);
    assert!(spec.validate().is_ok());
}

#[test]
fn validate_accepts_the_default_trial_base_under_next_step() {
    let mut spec = valid_spec();
    spec.env_contract.autoreset_mode = AutoresetMode::NextStep;
    for base in [None, Some(0)] {
        spec.trial_index_base = base;
        assert_eq!(spec.trial_index_base(), 0);
        assert!(spec.validate().is_ok(), "base {base:?} must validate");
    }
}

#[test]
fn reset_options_key_is_the_published_string() {
    assert_eq!(super::ENV_RESET_OPTIONS_KEY, "rlmesh.env.v1.reset_options");
}

#[test]
fn space_accessors_return_none_on_unvalidated_spec() {
    let mut spec = valid_spec();
    spec.env_contract = EnvContract::default();

    assert!(spec.observation_space().is_none());
    assert!(spec.action_space().is_none());
}

#[test]
fn space_accessors_return_some_on_populated_spec() {
    let spec = valid_spec();
    assert!(spec.observation_space().is_some());
    assert!(spec.action_space().is_some());
}

#[test]
fn validate_accepts_vectorized_next_step_runtime_sessions() {
    let mut spec = valid_spec();
    spec.num_envs = 4;
    spec.env_contract.num_envs = 4;
    spec.env_contract.autoreset_mode = AutoresetMode::NextStep;

    assert!(spec.validate().is_ok());
}

#[test]
fn validate_rejects_disabled_vectorized_sessions() {
    let mut spec = valid_spec();
    spec.num_envs = 4;
    spec.env_contract.num_envs = 4;
    spec.env_contract.autoreset_mode = AutoresetMode::Disabled;

    let error = spec.validate().unwrap_err();
    assert!(
        error.contains("NEXT_STEP"),
        "expected a NEXT_STEP-guidance rejection, got: {error}"
    );
}

#[test]
fn validate_rejects_same_step_autoreset() {
    let mut spec = valid_spec();
    spec.env_contract.autoreset_mode = AutoresetMode::SameStep;

    let error = spec.validate().unwrap_err();
    assert!(
        error.contains("SAME_STEP"),
        "expected SAME_STEP rejection, got: {error}"
    );
}

#[test]
fn runtime_limits_json_uses_explicit_millisecond_fields() {
    let value = serde_json::to_value(RuntimeLimits::default()).unwrap();

    assert_eq!(value["envConnectTimeoutMs"], json!(60_000));
    assert_eq!(value["modelConnectTimeoutMs"], json!(600_000));
    assert_eq!(value["configureRouteTimeoutMs"], json!(600_000));
    assert_eq!(value["envResetTimeoutMs"], json!(300_000));
    assert_eq!(value["modelPredictTimeoutMs"], json!(300_000));
    assert_eq!(value["envStepTimeoutMs"], json!(300_000));
    assert_eq!(value["serviceCloseTimeoutMs"], json!(5_000));
    assert_eq!(value["telemetryWindowMs"], json!(1_000));
    assert!(value.get("envConnectTimeout").is_none());

    let parsed: RuntimeLimits = serde_json::from_value(json!({
        "envConnectTimeoutMs": 1,
        "modelConnectTimeoutMs": 2,
        "configureRouteTimeoutMs": 3,
        "envResetTimeoutMs": 4,
        "modelPredictTimeoutMs": 5,
        "envStepTimeoutMs": 6,
        "serviceCloseTimeoutMs": 7,
        "telemetryWindowMs": 8
    }))
    .unwrap();

    assert_eq!(parsed.env_connect_timeout, Duration::from_millis(1));
    assert_eq!(parsed.model_connect_timeout, Duration::from_millis(2));
    assert_eq!(parsed.configure_route_timeout, Duration::from_millis(3));
    assert_eq!(parsed.env_reset_timeout, Duration::from_millis(4));
    assert_eq!(parsed.model_predict_timeout, Duration::from_millis(5));
    assert_eq!(parsed.env_step_timeout, Duration::from_millis(6));
    assert_eq!(parsed.service_close_timeout, Duration::from_millis(7));
    assert_eq!(parsed.telemetry_window, Duration::from_millis(8));
}

#[test]
fn runtime_limits_reject_legacy_unsuffixed_fields() {
    let error = serde_json::from_value::<RuntimeLimits>(json!({
        "envConnectTimeout": 1
    }))
    .unwrap_err();

    assert!(error.to_string().contains("envConnectTimeout"));
}

fn contract_declaring(declared: MetaValue) -> EnvContract {
    EnvContract {
        metadata: Some([(ENV_RESET_OPTIONS_KEY.to_string(), declared)].into()),
        ..Default::default()
    }
}

fn text(value: &str) -> MetaValue {
    MetaValue::String(value.to_string())
}

fn list(items: Vec<MetaValue>) -> MetaValue {
    MetaValue::List(items)
}

#[test]
fn declares_reset_option_reads_a_list_or_a_bare_string() {
    assert!(declares_reset_option(
        &contract_declaring(list(vec![text("other"), text(TRIAL_INDEX_OPTION)])),
        TRIAL_INDEX_OPTION,
    ));
    assert!(declares_reset_option(
        &contract_declaring(text(TRIAL_INDEX_OPTION)),
        TRIAL_INDEX_OPTION,
    ));
    assert!(!declares_reset_option(
        &contract_declaring(list(vec![text("other")])),
        TRIAL_INDEX_OPTION,
    ));
    assert!(!declares_reset_option(
        &contract_declaring(MetaValue::Int(1)),
        TRIAL_INDEX_OPTION,
    ));
    assert!(!declares_reset_option(
        &EnvContract::default(),
        TRIAL_INDEX_OPTION,
    ));
}

#[test]
fn reset_options_for_sends_an_integer_per_lane_and_a_list_for_many() {
    let contract = contract_declaring(list(vec![text(TRIAL_INDEX_OPTION)]));

    use MetaValue::{Int, List};
    let single =
        reset_options_for(&contract, TRIAL_INDEX_OPTION, &[7]).expect("single-lane options");
    assert_eq!(single.get(TRIAL_INDEX_OPTION), Some(&Int(7)));

    let many =
        reset_options_for(&contract, TRIAL_INDEX_OPTION, &[7, 8, 9]).expect("multi-lane options");
    assert_eq!(
        many.get(TRIAL_INDEX_OPTION),
        Some(&List(vec![Int(7), Int(8), Int(9)])),
    );
}

#[test]
fn reset_options_for_withholds_without_trials_or_a_declaration() {
    let contract = contract_declaring(list(vec![text(TRIAL_INDEX_OPTION)]));

    assert_eq!(reset_options_for(&contract, TRIAL_INDEX_OPTION, &[]), None);
    assert_eq!(
        reset_options_for(
            &contract_declaring(list(vec![text("other")])),
            TRIAL_INDEX_OPTION,
            &[7]
        ),
        None,
    );
    assert_eq!(
        reset_options_for(&EnvContract::default(), TRIAL_INDEX_OPTION, &[7]),
        None
    );
}
