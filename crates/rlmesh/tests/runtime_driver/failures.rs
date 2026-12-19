use futures::StreamExt;
use futures::channel::mpsc;
use tokio_util::sync::CancellationToken;

use super::*;

struct Failed {
    error: RuntimeError,
    env: TestEnv,
    model: TestModel,
    hooks: Arc<RecordingHooks>,
}

impl Failed {
    fn started_ids(&self) -> Vec<String> {
        self.hooks
            .events
            .lock()
            .expect("event recorder lock poisoned")
            .iter()
            .filter(|(kind, _)| *kind == "started")
            .flat_map(|(_, ids)| ids.clone())
            .collect()
    }

    fn assert_shut_down(&self, evicted: Vec<Vec<String>>) {
        assert!(self.model.closed.load(Ordering::SeqCst), "model released");
        assert!(self.env.closed.load(Ordering::SeqCst), "env closed");
        assert_eq!(
            *self
                .hooks
                .failure_reasons
                .lock()
                .expect("failure reasons poisoned"),
            [self.error.to_string()]
        );
        assert_eq!(self.hooks.ended.load(Ordering::SeqCst), 0);
        assert_eq!(
            *self
                .model
                .reset_adapters
                .lock()
                .expect("evictions poisoned"),
            evicted
        );
        assert!(self.hooks.completed_ids().is_empty());
    }
}

async fn fail_with(env: TestEnv, cancellation: CancellationToken) -> Failed {
    let mut spec = one_episode_spec();
    spec.env_contract.autoreset_mode = rlmesh_spaces::AutoresetMode::Disabled;
    let model = TestModel::default();
    let hooks = Arc::new(RecordingHooks::default());
    let error = new_driver(spec, env.clone(), model.clone(), hooks.clone())
        .run_with_cancellation_reason(cancellation, "operator stop")
        .await
        .expect_err("the route fails");
    Failed {
        error,
        env,
        model,
        hooks,
    }
}

#[tokio::test]
async fn a_failed_reset_releases_the_model_closes_the_env_and_fails_the_session() {
    let failed = fail_with(
        TestEnv {
            fail_reset: true,
            ..Default::default()
        },
        CancellationToken::new(),
    )
    .await;

    let RuntimeError::EnvRpc {
        operation, step, ..
    } = &failed.error
    else {
        panic!("expected EnvRpc, got {:?}", failed.error);
    };
    assert_eq!((*operation, *step), ("env.reset", 0));
    assert!(
        std::error::Error::source(&failed.error)
            .and_then(|source| source.downcast_ref::<FakeTransportError>())
            .is_some()
    );
    assert!(failed.started_ids().is_empty());
    failed.assert_shut_down(Vec::new());
}

#[tokio::test]
async fn a_step_failing_mid_episode_evicts_the_episode_and_fails_the_session_at_that_step() {
    let failed = fail_with(
        TestEnv {
            terminal_after: 5,
            fail_step_at: Some(4),
            ..Default::default()
        },
        CancellationToken::new(),
    )
    .await;

    let RuntimeError::EnvRpc {
        operation, step, ..
    } = &failed.error
    else {
        panic!("expected EnvRpc, got {:?}", failed.error);
    };
    assert_eq!((*operation, *step), ("env.step", 4));
    let shown = failed.error.to_string();
    assert!(
        shown.starts_with("environment env.step failed at runtime step 4: "),
        "{shown}"
    );
    assert_eq!(failed.hooks.step_flags.lock().unwrap().len(), 3);
    failed.assert_shut_down(vec![failed.started_ids()]);
}

#[tokio::test]
async fn a_panicking_env_step_fails_the_session_as_a_failed_env_task() {
    let failed = fail_with(
        TestEnv {
            terminal_after: 5,
            panic_step_at: Some(2),
            ..Default::default()
        },
        CancellationToken::new(),
    )
    .await;

    let RuntimeError::Protocol(message) = &failed.error else {
        panic!("expected Protocol, got {:?}", failed.error);
    };
    assert!(
        message.starts_with("env operation task failed: ") && message.contains("panicked"),
        "{message}"
    );
    assert_eq!(failed.hooks.step_flags.lock().unwrap().len(), 1);
    failed.assert_shut_down(vec![failed.started_ids()]);
}

#[tokio::test]
async fn a_cancel_during_an_in_flight_step_drops_the_step_and_evicts_the_episode() {
    let (entered, mut steps_entered) = mpsc::unbounded();
    let (_release, gate) = oneshot::channel();
    let env = TestEnv {
        terminal_after: 5,
        step_gate: Some(StepGate {
            at: 2,
            entered,
            release: gate.shared(),
        }),
        ..Default::default()
    };
    let cancellation = CancellationToken::new();
    let cancel_once_entered = async {
        steps_entered.next().await.expect("step 2 is entered");
        cancellation.cancel();
    };
    let (failed, ()) = tokio::join!(fail_with(env, cancellation.clone()), cancel_once_entered);

    let RuntimeError::RouteCancelled { step, reason, .. } = &failed.error else {
        panic!("expected RouteCancelled, got {:?}", failed.error);
    };
    assert_eq!((*step, reason.as_str()), (1, "operator stop"));
    assert_eq!(failed.env.step_count.load(Ordering::SeqCst), 2);
    assert_eq!(failed.hooks.step_flags.lock().unwrap().len(), 1);
    failed.assert_shut_down(vec![failed.started_ids()]);
}
