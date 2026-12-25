use super::native::{PendingAction, RelayState, take_pending};
use crate::Value;
use crate::run::runtime::hooks::{ActionReceivedEvent, RuntimeEnvContext};
use crate::run::runtime::{NoopRuntimeHooks, RuntimeHooks, StreamNeeds};

fn event(episode: &str, step: i64) -> ActionReceivedEvent {
    ActionReceivedEvent {
        session_id: String::new(),
        route: RuntimeEnvContext::default(),
        episode_id: episode.into(),
        episode_record_id: String::new(),
        episode_ids: vec![episode.into()],
        episode_record_ids: Vec::new(),
        step,
        env_index: 0,
        action_space: std::sync::Arc::default(),
        action: None,
        raw_action: None,
    }
}

fn pending(episode: &str, step: i64) -> PendingAction {
    PendingAction {
        episode_ids: vec![episode.into()],
        step,
        actions: vec![Value::Int(step)],
    }
}

#[test]
fn transforms_run_ahead_pair_each_action_with_its_own_tick() {
    let mut state = RelayState::default();
    state.pending_actions.entry(0).or_default().extend([
        pending("a", 1),
        pending("a", 2),
        pending("a", 3),
    ]);
    assert_eq!(
        take_pending(&mut state, &event("a", 1)),
        Some(vec![Value::Int(1)])
    );
    assert_eq!(
        take_pending(&mut state, &event("a", 2)),
        Some(vec![Value::Int(2)])
    );
    assert_eq!(take_pending(&mut state, &event("b", 1)), None);
    assert!(state.pending_actions[&0].is_empty());
}

#[test]
fn an_observer_needs_every_tick_and_no_stream_unless_it_says_otherwise() {
    struct Silent;
    #[async_trait::async_trait]
    impl RuntimeHooks for Silent {}
    let route = RuntimeEnvContext::default();
    assert_eq!(Silent.stream_needs(&route), StreamNeeds::unknown());
    assert!(StreamNeeds::unknown().reaches_env);
    assert!(StreamNeeds::unknown().every_tick);
    assert_eq!(NoopRuntimeHooks.stream_needs(&route), StreamNeeds::none());
    assert!(!StreamNeeds::none().every_tick);
}
