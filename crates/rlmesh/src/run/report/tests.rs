use super::*;
use crate::recorder::{Recorder, RecorderAddOptions};

#[test]
fn wilson95_matches_reference_intervals() {
    for (successes, trials, expected) in [
        (0, 10, Some((0.0, 0.277533))),
        (5, 10, Some((0.236593, 0.763407))),
        (10, 10, Some((0.722467, 1.0))),
        (80, 100, Some((0.711171, 0.866633))),
        (43, 50, Some((0.738138, 0.930492))),
        (0, 0, None),
    ] {
        let got = wilson95(successes, trials);
        assert_eq!(got.is_some(), expected.is_some(), "{successes}/{trials}");
        if let (Some((lo, hi)), Some((want_lo, want_hi))) = (got, expected) {
            assert!(
                (lo - want_lo).abs() < 1e-6 && (hi - want_hi).abs() < 1e-6,
                "{successes}/{trials}: ({lo}, {hi})"
            );
        }
    }
}

fn run(outcomes: &[Option<bool>], telemetry: (i64, f64)) -> RunResult {
    RunResult {
        episodes: outcomes
            .iter()
            .map(|&success| EpisodeResult {
                steps: 10,
                duration_s: 0.5,
                success,
                ..Default::default()
            })
            .collect(),
        telemetry: vec![TelemetryRow {
            op: "env.step".into(),
            component: "env".into(),
            metric: "rpc.total".into(),
            unit: "ms".into(),
            count: telemetry.0,
            avg: telemetry.1,
            p50: telemetry.1,
            p95: telemetry.1 * 2.0,
            p99: telemetry.1 * 3.0,
        }],
        ..Default::default()
    }
}

fn add(recorder: &mut Recorder, model: &str, suite: Option<&str>, task: &str, result: &RunResult) {
    let config = suite.map(|s| {
        [(SUITE_CONFIG_KEY, crate::Value::from(s))]
            .into_iter()
            .collect()
    });
    let options = RecorderAddOptions {
        task: Some(task.into()),
        config,
        ..Default::default()
    };
    recorder.add(result, model, "env", options).unwrap();
}

#[test]
fn bundles_load_and_report_per_task_suite_and_model() {
    let dir = tempfile::tempdir().unwrap();
    let export = |recorder: Recorder, name: &str| {
        recorder
            .export_(dir.path().join(name), Default::default())
            .unwrap()
    };
    let mut two = Recorder::new(Default::default()).unwrap();
    add(
        &mut two,
        "a",
        Some("s1"),
        "t1",
        &run(&[Some(true), Some(false)], (1, 10.0)),
    );
    add(
        &mut two,
        "a",
        Some("s1"),
        "t2",
        &run(&[Some(true)], (3, 30.0)),
    );
    export(two, "1-two");
    let mut one = Recorder::new(Default::default()).unwrap();
    add(
        &mut one,
        "a",
        Some("s2"),
        "t1",
        &run(&[None, Some(true)], (0, 99.0)),
    );
    let excluded = RecorderAddOptions {
        task: Some("t1".into()),
        included_in_metrics: false,
        ..Default::default()
    };
    one.add(&run(&[None], (0, 0.0)), "a", "env", excluded)
        .unwrap();
    export(one, "2-one.zip");
    let mut staged = Recorder::new(Default::default()).unwrap();
    add(
        &mut staged,
        "a",
        Some("s2"),
        "t1",
        &run(&[Some(true)], (0, 0.0)),
    );
    export(staged, ".a__t1.partial");

    let loaded = RunResult::load(dir.path()).unwrap();
    assert_eq!(
        loaded
            .episodes
            .iter()
            .map(|e| (e.index, e.success))
            .collect::<Vec<_>>(),
        [
            (0, Some(true)),
            (1, Some(false)),
            (2, Some(true)),
            (3, None),
            (4, Some(true))
        ]
    );
    assert_eq!(loaded.success_rate(), Some(0.6));
    let row = &loaded.telemetry[..];
    assert_eq!(row.len(), 1);
    assert_eq!((row[0].count, row[0].avg, row[0].p95), (4, 25.0, 50.0));

    let report = EvalReport::load([dir.path()]).unwrap();
    let [model] = &report.models[..] else {
        panic!("one model")
    };
    let rates = |groups: Vec<(String, &Outcomes)>| {
        groups
            .into_iter()
            .map(|(key, o)| (key, o.episodes, o.successes, o.unknown, o.success_rate()))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        rates(
            model
                .tasks
                .iter()
                .map(|((s, t), o)| (format!("{s:?}/{t}"), o))
                .collect()
        ),
        [
            ("Some(\"s1\")/t1".into(), 2, 1, 0, Some(0.5)),
            ("Some(\"s1\")/t2".into(), 1, 1, 0, Some(1.0)),
            ("Some(\"s2\")/t1".into(), 2, 1, 1, Some(0.5)),
        ]
    );
    assert_eq!(
        rates(model.suites.iter().map(|(s, o)| (s.clone(), o)).collect()),
        [
            ("s1".into(), 3, 2, 0, Some(2.0 / 3.0)),
            ("s2".into(), 2, 1, 1, Some(0.5))
        ]
    );
    assert_eq!(
        (
            model.overall.episodes,
            model.overall.steps,
            model.overall.duration_s
        ),
        (5, 50, 2.5)
    );
    assert_eq!(model.overall.ci95(), wilson95(3, 5));
    assert_eq!(model.overall.success_rate(), loaded.success_rate());

    let mut other = Recorder::new(Default::default()).unwrap();
    add(&mut other, "b", None, "t1", &run(&[Some(false)], (1, 1.0)));
    export(other, "3-other");
    let report = EvalReport::load([dir.path()]).unwrap();
    assert_eq!(
        report
            .models
            .iter()
            .map(|m| m.model.as_str())
            .collect::<Vec<_>>(),
        ["a", "b"]
    );
    assert!(report.models[1].suites.is_empty());
    let error = RunResult::load(dir.path()).unwrap_err();
    assert_eq!(error.class(), crate::ErrorClass::ValueError);
}
