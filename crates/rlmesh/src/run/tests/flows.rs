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
    for (row, length, cap, expected) in [
        (
            "the env ends",
            3,
            None,
            vec![
                (0, 0, false, false),
                (0, 1, false, false),
                (0, 2, true, false),
            ],
        ),
        (
            "a cap ends an endless env",
            100,
            Some(3),
            vec![
                (0, 0, false, false),
                (0, 1, false, false),
                (0, 2, false, true),
            ],
        ),
        (
            "a cap ends it before the env would",
            3,
            Some(2),
            vec![(0, 0, false, false), (0, 1, false, true)],
        ),
    ] {
        let mut asks = Asks::default();
        let mut env = Counter::new(length, &Arc::default());
        let result = model
            .run(
                &mut env,
                RunOptions {
                    max_episode_steps: cap,
                    hooks: Some(&mut asks),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(asks.flags, expected, "{row}");
        assert_eq!(result.episodes[0].truncated, cap.is_some(), "{row}");
    }
}

#[test]
fn a_bindings_step_event_carries_the_steps_own_end_flags() {
    let model = ones();
    for (row, truncates, last) in [
        ("the env terminates", false, (0, 2, true, false)),
        ("the env truncates", true, (0, 2, false, true)),
    ] {
        let mut asks = Asks::default();
        let mut env = Counter {
            truncates,
            ..Counter::new(3, &Arc::default())
        };
        let options = BindOptions {
            hooks: Some(&mut asks),
            ..Default::default()
        };
        let mut binding = model.bind(&mut env, options).unwrap();
        binding.reset(None, None).unwrap();
        while !binding.done() {
            binding.step(None).unwrap();
        }
        binding.close().unwrap();
        drop(binding);
        assert_eq!(
            asks.flags,
            vec![(0, 0, false, false), (0, 1, false, false), last],
            "{row}"
        );
        assert_eq!(asks.ended[0].truncated, truncates, "{row}");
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

struct Counter {
    length: i64,
    truncates: bool,
    step: i64,
    played: Arc<Mutex<Vec<Vec<i64>>>>,
}

impl Counter {
    fn new(length: i64, played: &Arc<Mutex<Vec<Vec<i64>>>>) -> Counter {
        Counter {
            length,
            truncates: false,
            step: 0,
            played: Arc::clone(played),
        }
    }
}

impl Env for Counter {
    fn observation_space(&self) -> Space {
        Discrete::new(100, DiscreteOptions::default())
            .unwrap()
            .into()
    }
    fn action_space(&self) -> Space {
        Discrete::new(1000, DiscreteOptions::default())
            .unwrap()
            .into()
    }
    fn reset(&mut self, _: Option<i64>, _: Option<&InfoDict>) -> Result<(Value, InfoDict)> {
        self.step = 0;
        self.played.lock().unwrap().push(Vec::new());
        Ok((Value::Int(0), InfoDict::new()))
    }
    fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        let Some(Value::Int(action)) = action else {
            return Err(Error::invalid_argument("not an int action"));
        };
        self.played.lock().unwrap().last_mut().unwrap().push(action);
        self.step += 1;
        let ended = self.step >= self.length;
        Ok((
            Value::Int(self.step),
            0.0,
            ended && !self.truncates,
            ended && self.truncates,
            InfoDict::new(),
        ))
    }
}

/// Answers the observation of step `k` with the chunk `10k, 10k + 1, ...`.
struct Tens(Arc<Mutex<Vec<i64>>>);

impl crate::Policy for Tens {
    const CORNERS: crate::Corners = crate::Corners::PREDICT.union(crate::Corners::PREDICT_CHUNK);
    fn predict(&mut self, _: Value) -> Result<Value> {
        Err(Error::Internal("a chunked run predicts chunks".into()))
    }
    fn predict_chunk(&mut self, observation: Value, horizon: u32) -> Result<Value> {
        let Value::Int(observation) = observation else {
            return Err(Error::invalid_argument("not an int"));
        };
        self.0.lock().unwrap().push(observation);
        Ok(Value::List(
            (0..i64::from(horizon))
                .map(|offset| Value::Int(observation * 10 + offset))
                .collect(),
        ))
    }
}

#[test]
fn a_hook_ending_an_episode_drops_the_delayed_chunk_in_flight() {
    let seen = Arc::default();
    let played = Arc::default();
    let model = Model::new(Tens(Arc::clone(&seen)), ModelOptions::default()).unwrap();
    let mut env = Counter::new(10, &played);
    let mut asks = Asks {
        on_step: vec![((0, 4), Flow::end_episode("unsafe"))],
        ..Default::default()
    };
    let result = model
        .run(
            &mut env,
            RunOptions {
                episodes: Some(2),
                execution_horizon: Some(3),
                inference_delay: 2,
                hooks: Some(&mut asks),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        outcomes(&result),
        vec![(5, false, true, Some("unsafe")), (10, true, false, None)]
    );
    assert_eq!(
        *played.lock().unwrap(),
        vec![
            vec![0, 1, 2, 10, 11],
            vec![0, 1, 2, 10, 11, 12, 40, 41, 42, 70],
        ],
        "the chunk computed from step 4 never plays: the next episode plans on its own reset"
    );
    assert_eq!(*seen.lock().unwrap(), vec![0, 1, 4, 0, 1, 4, 7]);
}

#[test]
fn a_hook_ending_one_lanes_episode_leaves_the_other_lanes_chunks_in_place() {
    let model = Model::new(Tens(Arc::default()), ModelOptions::default()).unwrap();
    let (short, long) = (Arc::default(), Arc::default());
    let server = EnvServer::lanes(
        vec![Counter::new(10, &short), Counter::new(7, &long)],
        quick(),
    )
    .unwrap();
    server.start().unwrap();
    let mut asks = Asks {
        on_step: vec![((0, 4), Flow::end_episode("unsafe"))],
        ..Default::default()
    };
    let result = model
        .run(
            server.address(),
            RunOptions {
                episodes: Some(2),
                execution_horizon: Some(3),
                inference_delay: 2,
                hooks: Some(&mut asks),
                ..Default::default()
            },
        )
        .unwrap();
    server.shutdown().unwrap();
    let mut by_index = result.episodes.clone();
    by_index.sort_by_key(|e| e.index);
    let ends: Vec<_> = by_index
        .iter()
        .map(|e| (e.steps, e.end_reason.as_deref()))
        .collect();
    assert_eq!(ends, vec![(5, Some("unsafe")), (7, None)]);
    assert_eq!(short.lock().unwrap()[0], vec![0, 1, 2, 10, 11]);
    assert_eq!(long.lock().unwrap()[0], vec![0, 1, 2, 10, 11, 12, 40]);
}
