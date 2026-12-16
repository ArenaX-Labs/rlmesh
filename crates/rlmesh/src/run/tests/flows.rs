use super::*;

#[derive(Default)]
struct Asks {
    on_step: Vec<((i64, i64), Flow)>,
    on_start: Vec<(i64, Flow)>,
    flags: Vec<(i64, i64, bool, bool)>,
    ended: Vec<EpisodeResult>,
    run_ends: Vec<RunResult>,
}

impl RunHooks for Asks {
    fn on_episode_start(&mut self, episode: i64, _seed: Option<i64>) -> Result<Flow> {
        Ok(self
            .on_start
            .iter()
            .find(|(at, _)| *at == episode)
            .map_or(Flow::Continue, |(_, flow)| flow.clone()))
    }
    fn on_step(&mut self, event: &StepEvent) -> Result<Flow> {
        self.flags
            .push((event.episode, event.step, event.terminated, event.truncated));
        Ok(self
            .on_step
            .iter()
            .find(|(at, _)| *at == (event.episode, event.step))
            .map_or(Flow::Continue, |(_, flow)| flow.clone()))
    }
    fn on_episode_end(&mut self, result: &EpisodeResult) -> Result<()> {
        self.ended.push(result.clone());
        Ok(())
    }
    fn on_run_end(&mut self, result: &RunResult) -> Result<()> {
        self.run_ends.push(result.clone());
        Ok(())
    }
}

type Outcome = (i64, bool, bool, Option<&'static str>);

const DONE: Outcome = (3, true, false, None);

fn outcomes(result: &RunResult) -> Vec<(i64, bool, bool, Option<&str>)> {
    result
        .episodes
        .iter()
        .map(|e| (e.steps, e.terminated, e.truncated, e.end_reason.as_deref()))
        .collect()
}

#[test]
fn a_hook_flow_ends_its_episode_truncated_or_stops_the_run_cleanly() {
    let cases: Vec<(&str, Asks, Vec<Outcome>, Option<&str>)> = vec![
        (
            "end at a step",
            Asks {
                on_step: vec![((0, 1), Flow::end_episode("unsafe"))],
                ..Default::default()
            },
            vec![(2, false, true, Some("unsafe")), DONE, DONE],
            None,
        ),
        (
            "end with no reason",
            Asks {
                on_step: vec![((1, 0), Flow::EndEpisode(None))],
                ..Default::default()
            },
            vec![DONE, (1, false, true, Some("ended by a run hook")), DONE],
            None,
        ),
        (
            "end at the step the env ended",
            Asks {
                on_step: vec![((0, 2), Flow::end_episode("late"))],
                ..Default::default()
            },
            vec![DONE, DONE, DONE],
            None,
        ),
        (
            "end before the first step",
            Asks {
                on_start: vec![(1, Flow::end_episode("skip"))],
                ..Default::default()
            },
            vec![DONE, (0, false, true, Some("skip")), DONE],
            None,
        ),
        (
            "stop at a step",
            Asks {
                on_step: vec![((1, 0), Flow::stop("enough"))],
                ..Default::default()
            },
            vec![DONE, (1, false, true, Some("enough"))],
            Some("enough"),
        ),
        (
            "stop at the step the env ended",
            Asks {
                on_step: vec![((0, 2), Flow::Stop(None))],
                ..Default::default()
            },
            vec![DONE],
            Some("stopped by a run hook"),
        ),
        (
            "stop before the first step",
            Asks {
                on_start: vec![(2, Flow::stop("budget"))],
                ..Default::default()
            },
            vec![DONE, DONE, (0, false, true, Some("budget"))],
            Some("budget"),
        ),
    ];
    let model = ones();
    for (name, mut asks, expected, stop_reason) in cases {
        let mut env = Steps::new();
        let result = model
            .run(
                &mut env,
                RunOptions {
                    episodes: Some(3),
                    hooks: Some(&mut asks),
                    ..Default::default()
                },
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(outcomes(&result), expected, "{name}");
        assert_eq!(result.stop_reason.as_deref(), stop_reason, "{name}");
        assert_eq!(asks.ended, result.episodes, "{name}: on_episode_end");
        assert_eq!(asks.run_ends, vec![result], "{name}: on_run_end once");
    }
}

#[test]
fn a_step_event_carries_the_steps_own_end_flags() {
    let model = ones();
    for (cap, expected) in [
        (
            None,
            vec![
                (0, 0, false, false),
                (0, 1, false, false),
                (0, 2, true, false),
            ],
        ),
        (Some(2), vec![(0, 0, false, false), (0, 1, false, true)]),
    ] {
        let mut asks = Asks::default();
        let mut env = Steps::new();
        model
            .run(
                &mut env,
                RunOptions {
                    max_episode_steps: cap,
                    hooks: Some(&mut asks),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(asks.flags, expected, "max_episode_steps={cap:?}");
    }
}

#[test]
fn ending_one_lanes_episode_leaves_the_other_lanes_running() {
    let model = ones();
    let server = EnvServer::lanes(vec![Steps::new(), Steps::new()], quick()).unwrap();
    server.start().unwrap();
    let mut asks = Asks {
        on_step: vec![((0, 0), Flow::end_episode("lane"))],
        ..Default::default()
    };
    let result = model
        .run(
            server.address(),
            RunOptions {
                episodes: Some(4),
                hooks: Some(&mut asks),
                ..Default::default()
            },
        )
        .unwrap();
    server.shutdown().unwrap();
    let mut by_index = result.episodes.clone();
    by_index.sort_by_key(|e| e.index);
    let outcomes: Vec<_> = by_index
        .iter()
        .map(|e| (e.steps, e.terminated, e.truncated, e.end_reason.as_deref()))
        .collect();
    assert_eq!(
        outcomes,
        vec![(1, false, true, Some("lane")), DONE, DONE, DONE]
    );
}

#[test]
fn an_env_that_resets_its_own_lanes_refuses_to_end_one_but_stops() {
    let model = Model::new(
        |observation: Value| {
            let lanes = match &observation {
                Value::Tensor(tensor) => tensor.shape().first().copied().unwrap_or(1),
                _ => 1,
            };
            Ok(Value::List(vec![Value::Int(1); lanes]))
        },
        ModelOptions::default(),
    )
    .unwrap();
    let run = |flow: Flow| {
        let mut env = envs::Lanes::new(2);
        let mut asks = Asks {
            on_step: vec![((0, 1), flow)],
            ..Default::default()
        };
        model.run(
            EnvTarget::vector(&mut env),
            RunOptions {
                episodes: Some(4),
                hooks: Some(&mut asks),
                ..Default::default()
            },
        )
    };
    let error = run(Flow::end_episode("unsafe")).unwrap_err();
    assert!(
        error.to_string().contains("resets its own lanes"),
        "{error}"
    );
    let stopped = run(Flow::stop("enough")).unwrap();
    assert_eq!(stopped.stop_reason.as_deref(), Some("enough"));
    assert_eq!(
        outcomes(&stopped),
        vec![
            (2, false, true, Some("enough")),
            (2, false, true, Some("enough"))
        ]
    );
}

#[test]
fn merging_results_keeps_end_reasons_and_the_first_stop_reason() {
    let ended = EpisodeResult {
        end_reason: Some("unsafe".into()),
        ..Default::default()
    };
    let results = [
        RunResult {
            episodes: vec![EpisodeResult::default()],
            ..Default::default()
        },
        RunResult {
            episodes: vec![ended],
            stop_reason: Some("first".into()),
            ..Default::default()
        },
        RunResult {
            stop_reason: Some("second".into()),
            ..Default::default()
        },
    ];
    let merged = crate::binding::routes::merge_results(&results);
    let reasons: Vec<_> = merged
        .episodes
        .iter()
        .map(|e| (e.index, e.end_reason.as_deref()))
        .collect();
    assert_eq!(reasons, vec![(0, None), (1, Some("unsafe"))]);
    assert_eq!(merged.stop_reason.as_deref(), Some("first"));
}
