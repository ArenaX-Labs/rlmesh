use futures::StreamExt;
use futures::channel::mpsc;

use super::*;

fn paced(steps: &[u64], length: usize) -> LaneTestEnv {
    let lanes = steps.iter().map(|&ms| (length, Duration::from_millis(ms)));
    LaneTestEnv::new(lanes.collect())
}

fn twenty_ms() -> TestModel {
    TestModel {
        predict_delay: Some(Duration::from_millis(20)),
        ..TestModel::default()
    }
}

fn sizes(model: &TestModel) -> Vec<usize> {
    let batches = model.batches.lock().expect("batch recorder poisoned");
    batches.iter().map(Vec::len).collect()
}

#[tokio::test(start_paused = true)]
async fn copies_that_step_evenly_share_every_predict_once_their_pace_is_known() {
    let mut scores = Vec::new();
    for shares in [false, true] {
        let model = twenty_ms();
        let hooks = Arc::new(RecordingHooks::default());
        let env = paced(&[5; 8], 20);
        let spec = lane_spec(8, 8, (0..8).collect());
        let mut driver = new_driver(spec, env, model.clone(), hooks);
        if shares {
            driver = driver.share_predicts();
        }
        let report = driver.run().await.unwrap();
        let rows = &report.telemetry.rows;
        let waited = rows.iter().any(|row| row.source.op == "runner.wait");
        assert_eq!(waited, shares);
        let sizes = sizes(&model);
        assert_eq!(sizes.iter().sum::<usize>(), 160, "{sizes:?}");
        let split = sizes.iter().filter(|&&size| size < 8).count();
        assert!(if shares { split <= 8 } else { split >= 38 }, "{sizes:?}");
        let mut episodes: Vec<_> = report
            .episodes
            .iter()
            .map(|e| (e.seed, e.step_count, e.cumulative_reward.to_bits()))
            .collect();
        episodes.sort_unstable();
        scores.push(episodes);
    }
    assert_eq!(scores[0], scores[1]);
}

#[tokio::test(start_paused = true)]
async fn a_cancel_ends_a_wait_at_once() {
    let (arrivals, mut arrived) = mpsc::unbounded();
    let model = TestModel {
        arrivals: Some(arrivals),
        ..twenty_ms()
    };
    let env = paced(&[1, 12], 1000);
    let cancellation = tokio_util::sync::CancellationToken::new();
    let hooks = Arc::new(RecordingHooks::default());
    let run = new_driver(
        lane_spec(2, 2, vec![0, 1]),
        env.clone(),
        model.clone(),
        hooks,
    )
    .share_predicts()
    .run_with_cancellation(cancellation.clone());
    let steps = || env.inner.lock().expect("lane env").step.clone();
    let cancel = async {
        for _ in 0..20 {
            arrived.next().await.expect("a predict");
        }
        // The predict lands after 20 ms, one copy is back at 21 and the other at 32.
        let next = tokio::time::timeout(Duration::from_millis(25), arrived.next());
        assert!(next.await.is_err(), "the copy that is back waits");
        let seen = (sizes(&model), steps());
        cancellation.cancel();
        seen
    };
    let (ended, (before, stepped)) = tokio::join!(run, cancel);
    assert!(ended.is_err(), "the run was cancelled");
    assert_eq!(before.last(), Some(&2), "{before:?}");
    assert_eq!(
        (sizes(&model), steps()),
        (before, stepped),
        "nothing ran after it"
    );
}
