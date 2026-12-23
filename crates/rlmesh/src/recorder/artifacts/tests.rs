use std::collections::BTreeSet;
use std::path::Path;

use arrow_schema::DataType;
use serde_json::{Value as Json, json};

use super::schema::*;
use crate::adapters::*;
use crate::recorder::{Recorder, RecorderCaptureOptions, RecorderExportOptions, RecorderOptions};
use crate::spaces::{Box as BoxSpace, Dict, Space};
use crate::{DType, Env, InfoDict, Model, ModelOptions, Result, RunHooks, RunOptions, Tensor};
use crate::{RunContext, RunResult, StepEvent, Value};

const SIDE: usize = 16;

struct Scene {
    episode: i64,
    step: u8,
}
impl Env for Scene {
    fn observation_space(&self) -> Space {
        let camera = BoxSpace::new(
            0.,
            255.,
            vec![SIDE as i64, SIDE as i64, 3],
            crate::spaces::BoxOptions {
                dtype: DType::Uint8,
            },
        )
        .unwrap();
        let state = BoxSpace::new(-1., 1., vec![3], Default::default()).unwrap();
        Dict::new([("agentview", Space::from(camera)), ("eef", state.into())])
            .unwrap()
            .into()
    }
    fn action_space(&self) -> Space {
        BoxSpace::new(-1., 1., vec![1], Default::default())
            .unwrap()
            .into()
    }
    fn reset(&mut self, _: Option<i64>, _: Option<&InfoDict>) -> Result<(Value, InfoDict)> {
        self.episode += 1;
        self.step = 0;
        Ok((self.observation(), InfoDict::new()))
    }
    fn step(&mut self, _: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        self.step += 1;
        let done = self.step == 4;
        let mut info = InfoDict::new();
        if done {
            info.insert("is_success", self.episode % 2 == 1);
        }
        Ok((self.observation(), 0.5, done, false, info))
    }
}
impl Scene {
    fn observation(&self) -> Value {
        let pixels = vec![self.step * 10; SIDE * SIDE * 3];
        let state = [0.25f32, -0.5, 1.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        Value::Dict(
            [
                (
                    "agentview",
                    Value::Tensor(Tensor::new(&pixels, &[SIDE, SIDE, 3], DType::Uint8).unwrap()),
                ),
                (
                    "eef",
                    Value::Tensor(Tensor::new(&state, &[3], DType::Float32).unwrap()),
                ),
            ]
            .into_iter()
            .collect(),
        )
    }
}

struct Inverted(Box<dyn RunHooks>);
impl RunHooks for Inverted {
    fn on_run_start(&mut self, context: std::sync::Arc<dyn RunContext>) -> Result<()> {
        self.0.on_run_start(context)
    }
    fn on_episode_start(&mut self, episode: i64, seed: Option<i64>) -> Result<crate::Flow> {
        self.0.on_episode_start(episode, seed)
    }
    fn on_step(&mut self, event: &StepEvent) -> Result<crate::Flow> {
        self.0.on_step(event)
    }
    fn on_episode_end(&mut self, result: &crate::EpisodeResult) -> Result<()> {
        self.0.on_episode_end(result)
    }
    fn on_run_end(&mut self, result: &RunResult) -> Result<()> {
        self.0.on_run_end(result)
    }
    fn artifacts(&mut self) -> Option<super::ArtifactTap> {
        self.0.artifacts()
    }
    fn transform_observation(&mut self, _: i64, _: i64, obs: &Value) -> Result<Option<Value>> {
        let mut obs = obs.as_dict()?.clone();
        let Some(Value::Tensor(camera)) = obs.get("agentview") else {
            return Ok(None);
        };
        let inverted = camera.buffer().iter().map(|p| 255 - p).collect::<Vec<_>>();
        obs.insert(
            "agentview",
            Value::Tensor(Tensor::new(&inverted, &[SIDE, SIDE, 3], DType::Uint8)?),
        );
        Ok(Some(Value::Dict(obs)))
    }
}

fn files(root: &Path) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                out.insert(super::video::relative(&path, root));
            }
        }
    }
    out
}

fn keys(value: &Json) -> BTreeSet<&str> {
    value
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect()
}

fn read_json(path: &Path) -> Json {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn a_recorded_run_writes_the_managed_episode_layout() {
    let mut recorder = Recorder::new(RecorderOptions::default()).unwrap();
    let record: RecordSpec = serde_json::from_value(json!({
        "video": {"raw": ["primary"], "perturbed": ["primary"], "every": 2},
        "trajectory": {"obs": "both", "action": "both", "when": "failures"},
    }))
    .unwrap();
    let capture = recorder
        .capture(
            "policy",
            "scene",
            RecorderCaptureOptions {
                task: Some("scene-0".into()),
                record: Some(record),
                ..Default::default()
            },
        )
        .unwrap();
    let mut hooks = Inverted(capture);
    let mut env = tag(
        Scene {
            episode: 0,
            step: 0,
        },
        &EnvTags {
            observation: ObsNode::Dict(
                [
                    ("agentview".to_owned(), ImageTag::new(IMAGE_PRIMARY).into()),
                    ("eef".to_owned(), StateTag::new(EEF_POS).into()),
                ]
                .into(),
            ),
            action: Action::new([Actuator {
                role: Some(ACTION_GRIPPER.into()),
                dim: 1,
                ..Default::default()
            }]),
        },
        Default::default(),
    )
    .unwrap();
    let model = Model::new(
        |_: Value| Ok(Value::List(vec![Value::Float(0.)])),
        ModelOptions {
            spec: Some(crate::NO_ADAPTER),
            ..Default::default()
        },
    )
    .unwrap();
    model
        .run(
            &mut env,
            RunOptions {
                episodes: Some(3),
                seeds: Some(vec![11, 12, 13]),
                hooks: Some(&mut hooks),
                ..Default::default()
            },
        )
        .unwrap();
    let out = tempfile::tempdir().unwrap();
    let bundle = recorder
        .export_(out.path().join("bundle"), RecorderExportOptions::default())
        .unwrap();

    let result = read_json(&bundle.join("result.json"));
    let workload = &result["workloads"][0];
    assert_eq!(workload["artifactRoot"], "workloads/c0001/attempts/a001");
    assert_eq!(workload["phases"][0]["phase"], "warmup");
    assert_eq!(result["stamp"]["runnerVersion"], crate::VERSION);
    let root = bundle.join("workloads/c0001/attempts/a001");

    assert_eq!(
        files(&root),
        [
            "episodes/ep000001/episode.json",
            "episodes/ep000001/video/primary.perturbed.mp4",
            "episodes/ep000001/video/primary.raw.mp4",
            "episodes/ep000002/episode.json",
            "episodes/ep000002/trajectory.parquet",
            "episodes/ep000003/episode.json",
            "episodes/ep000003/video/primary.perturbed.mp4",
            "episodes/ep000003/video/primary.raw.mp4",
            "telemetry/windows.jsonl",
        ]
        .map(String::from)
        .into(),
    );

    let episode = read_json(&root.join("episodes/ep000001/episode.json"));
    assert_eq!(
        keys(&episode),
        keys(&json!({
            "schema": 0, "taskId": 0, "workloadId": 0, "workloadArtifactId": 0, "attempt": 0,
            "episodeIndex": 0, "envIndex": 0, "seed": 0, "trialIndex": 0, "reward": 0,
            "steps": 0, "timing": 0, "verdict": 0, "terminated": 0, "truncated": 0,
            "files": 0, "recordings": 0, "flags": 0, "firstFrameHash": 0,
        }))
    );
    assert_eq!(
        [
            &episode["schema"],
            &episode["taskId"],
            &episode["workloadId"],
            &episode["episodeIndex"],
            &episode["seed"],
            &episode["verdict"],
            &episode["steps"],
        ],
        [
            &json!("rlmesh.episode.v1"),
            &json!("scene-0"),
            &json!("c0001"),
            &json!(1),
            &json!(11),
            &json!("success"),
            &json!(4),
        ]
    );
    assert_eq!(
        keys(&episode["timing"]),
        keys(&json!({"startedAt": 0, "completedAt": 0, "durationMs": 0}))
    );
    let recording = |stream: &str| {
        episode["recordings"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["stream"] == stream)
            .unwrap()
            .clone()
    };
    assert_eq!(
        recording("raw"),
        json!({"camera": "primary", "stream": "raw", "path": "episodes/ep000001/video/primary.raw.mp4", "frames": 5, "fps": 30, "width": 16, "height": 16})
    );
    assert_eq!(
        recording("perturbed")["path"],
        "episodes/ep000001/video/primary.perturbed.mp4"
    );
    for file in episode["files"].as_array().unwrap() {
        assert_eq!(
            keys(file),
            keys(&json!({"path": 0, "kind": 0, "sizeBytes": 0}))
        );
        assert_eq!(file["kind"], "recording");
    }
    let failed = read_json(&root.join("episodes/ep000002/episode.json"));
    assert_eq!(failed["verdict"], "failure");
    assert_eq!(failed["files"][0]["kind"], "trajectory");
    assert_eq!(failed["recordings"], json!([]));

    let trajectory =
        std::fs::File::open(root.join("episodes/ep000002/trajectory.parquet")).unwrap();
    let reader =
        parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(trajectory).unwrap();
    assert_eq!(
        reader
            .schema()
            .fields()
            .iter()
            .map(|f| (f.name().as_str(), f.data_type().clone()))
            .collect::<Vec<_>>(),
        [
            ("step", DataType::Int64),
            ("t_ns", DataType::Int64),
            ("predict_ms", DataType::Float64),
            ("step_ms", DataType::Float64),
            ("reward", DataType::Float64),
            ("info", DataType::Utf8),
            ("obs_raw", DataType::Binary),
            ("obs_raw_images", DataType::Binary),
            ("obs_perturbed", DataType::Binary),
            ("obs_perturbed_images", DataType::Binary),
            ("action_raw", DataType::Binary),
            ("action_perturbed", DataType::Binary),
            ("final_obs", DataType::Binary),
            ("final_obs_images", DataType::Binary),
        ]
    );
    let batches = reader
        .build()
        .unwrap()
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();
    let rows = &batches[0];
    assert_eq!(rows.num_rows(), 4);
    let column = |name: &str| {
        rows.column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<arrow_array::BinaryArray>()
            .unwrap()
            .value(0)
            .to_vec()
    };
    let obs: Json = serde_json::from_slice(&column("obs_raw")).unwrap();
    assert_eq!(
        obs,
        json!({
            "agentview": {"shape": [16, 16, 3], "dtype": "uint8", "offset": 0, "len": 768},
            "eef": {"shape": [3], "data": [0.25, -0.5, 1.0]},
        })
    );
    assert_eq!(column("obs_raw_images"), vec![0; 768]);
    assert_eq!(column("obs_perturbed_images"), vec![255; 768]);
    let action: Json = serde_json::from_slice(&column("action_raw")).unwrap();
    assert_eq!(action, json!({"shape": [1], "data": [0.0]}));
    let finals = rows
        .column_by_name("final_obs")
        .unwrap()
        .as_any()
        .downcast_ref::<arrow_array::BinaryArray>()
        .unwrap()
        .clone();
    assert_eq!(
        (0..arrow_array::Array::len(&finals))
            .map(|row| arrow_array::Array::is_valid(&finals, row))
            .collect::<Vec<_>>(),
        [false, false, false, true],
        "only the step that ended the episode carries its final observation"
    );
    let last: Json = serde_json::from_slice(finals.value(3)).unwrap();
    assert_eq!(last["eef"], obs["eef"]);

    let windows = std::fs::read_to_string(root.join("telemetry/windows.jsonl")).unwrap();
    let session = windows
        .lines()
        .map(|line| serde_json::from_str::<Json>(line).unwrap())
        .find(|row| row["horizon"] == "session")
        .unwrap();
    assert_eq!(
        keys(&session),
        keys(&json!({
            "horizon": 0, "sessionId": 0, "envId": 0, "taskId": 0, "windowSeconds": 0,
            "emittedAtMs": 0, "rows": 0,
        }))
    );

    let media = &workload["episodes"][0]["media"];
    assert_eq!(
        media[0]["path"],
        "workloads/c0001/attempts/a001/episodes/ep000001/video/primary.raw.mp4"
    );
    assert_eq!(media[0]["camera"], "primary.raw");
}

#[test]
fn selection_and_when_rules() {
    assert!(selected(1, 0) && selected(1, 1) && selected(1, 2) && selected(3, 2));
    assert!(!selected(2, 2) && selected(1, 5) && selected(6, 5) && !selected(5, 5));
    for verdict in [Verdict::Success, Verdict::Failure, Verdict::Unknown] {
        assert!(RecordWhen::All.keeps(verdict));
    }
    assert!(RecordWhen::Failures.keeps(Verdict::Failure));
    assert!(RecordWhen::Failures.keeps(Verdict::Unknown));
    assert!(!RecordWhen::Failures.keeps(Verdict::Success));
    assert!(RecordWhen::Successes.keeps(Verdict::Success));
    assert!(!RecordWhen::Successes.keeps(Verdict::Failure));
    assert!(!RecordWhen::Successes.keeps(Verdict::Unknown));
    assert_eq!(episode_dir(12), "episodes/ep000012");
}

struct Staggered {
    counts: [u32; 2],
    ended: [bool; 2],
}
impl crate::VectorEnv for Staggered {
    fn num_envs(&self) -> u64 {
        2
    }
    fn single_observation_space(&self) -> Space {
        BoxSpace::new(-1., 1., vec![1], Default::default())
            .unwrap()
            .into()
    }
    fn single_action_space(&self) -> Space {
        BoxSpace::new(-1., 1., vec![1], Default::default())
            .unwrap()
            .into()
    }
    fn reset(
        &mut self,
        _: Option<crate::VectorSeed>,
        _: Option<&InfoDict>,
    ) -> Result<(Value, InfoDict)> {
        *self = Self {
            counts: [0; 2],
            ended: [false; 2],
        };
        Ok((lanes(2), InfoDict::new()))
    }
    fn step(&mut self, _: Value) -> Result<(Value, Vec<f64>, Vec<bool>, Vec<bool>, InfoDict)> {
        let mut terminated = vec![false; 2];
        for (lane, length) in [1, 3].into_iter().enumerate() {
            if self.ended[lane] {
                (self.counts[lane], self.ended[lane]) = (0, false);
            } else {
                self.counts[lane] += 1;
                self.ended[lane] = self.counts[lane] == length;
                terminated[lane] = self.ended[lane];
            }
        }
        let counted = |count: &u32| Value::Int(i64::from(*count));
        let mut info = InfoDict::new();
        info.insert(
            "tick",
            Value::List(self.counts.iter().map(counted).collect()),
        );
        info.insert(
            "lost",
            Value::List(vec![Value::Bool(true), Value::Bool(false)]),
        );
        info.insert(
            "_lost",
            Value::List(vec![Value::Bool(true), Value::Bool(false)]),
        );
        Ok((lanes(2), vec![1.; 2], terminated, vec![false; 2], info))
    }
    fn metadata(&self) -> Option<crate::Metadata> {
        let mut metadata = crate::Metadata::new();
        metadata.insert("autoreset_mode", Value::Text("NextStep".into()));
        Some(metadata)
    }
}

fn lanes(count: usize) -> Value {
    Value::Tensor(Tensor::new(&vec![0; 4 * count], &[count, 1], DType::Float32).unwrap())
}

#[test]
fn a_next_step_autoreset_roll_is_not_a_trajectory_row_and_hides_no_other_lane_s_info() {
    let mut recorder = Recorder::new(RecorderOptions::default()).unwrap();
    let record: RecordSpec = serde_json::from_value(
        json!({"trajectory": {"action": "raw", "obs": "raw", "info": true}}),
    )
    .unwrap();
    let mut capture = recorder
        .capture(
            "policy",
            "staggered",
            RecorderCaptureOptions {
                record: Some(record),
                ..Default::default()
            },
        )
        .unwrap();
    let model = Model::new(
        |_: Value| Ok(lanes(2)),
        ModelOptions {
            spec: Some(crate::NO_ADAPTER),
            ..Default::default()
        },
    )
    .unwrap();
    model
        .run(
            crate::EnvTarget::vector(&mut Staggered {
                counts: [0; 2],
                ended: [false; 2],
            }),
            RunOptions {
                episodes: Some(4),
                hooks: Some(&mut *capture),
                ..Default::default()
            },
        )
        .unwrap();
    let out = tempfile::tempdir().unwrap();
    let bundle = recorder
        .export_(out.path().join("bundle"), RecorderExportOptions::default())
        .unwrap();
    let root = bundle.join("workloads/c0001/attempts/a001/episodes");
    let mut rows = BTreeSet::new();
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 4);
    for dir in std::fs::read_dir(&root).unwrap() {
        let dir = dir.unwrap().path();
        let episode = read_json(&dir.join("episode.json"));
        let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
            std::fs::File::open(dir.join("trajectory.parquet")).unwrap(),
        )
        .unwrap()
        .build()
        .unwrap();
        let mut steps: Vec<i64> = Vec::new();
        let mut finals: Vec<bool> = Vec::new();
        let mut infos: Vec<Json> = Vec::new();
        for batch in reader {
            let batch = batch.unwrap();
            steps.extend(
                batch
                    .column_by_name("step")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<arrow_array::Int64Array>()
                    .unwrap()
                    .values()
                    .iter(),
            );
            let info = batch.column_by_name("info").unwrap();
            let info = info
                .as_any()
                .downcast_ref::<arrow_array::StringArray>()
                .unwrap();
            infos.extend(
                info.iter()
                    .map(|row| serde_json::from_str(row.unwrap()).unwrap()),
            );
            let column = batch.column_by_name("final_obs").unwrap();
            finals.extend((0..column.len()).map(|row| column.is_valid(row)));
        }
        let mut last = vec![false; steps.len()];
        *last.last_mut().unwrap() = true;
        assert_eq!(
            finals, last,
            "only an episode's last row has its final observation"
        );
        let lane = episode["envIndex"].as_i64().unwrap();
        let own = |&step: &i64| match lane {
            0 => json!({"tick": step, "lost": true}),
            _ => json!({"tick": step}),
        };
        assert_eq!(infos, steps.iter().map(own).collect::<Vec<_>>());
        rows.insert((lane, steps));
    }
    assert_eq!(
        rows,
        [(0, vec![1]), (1, vec![1, 2, 3])].into_iter().collect()
    );
}

fn episode_rows(root: &Path) -> Vec<(i64, usize)> {
    let mut rows = Vec::new();
    for dir in std::fs::read_dir(root.join("episodes")).unwrap() {
        let dir = dir.unwrap().path();
        let episode = read_json(&dir.join("episode.json"));
        let count = std::fs::File::open(dir.join("trajectory.parquet")).map_or(0, |file| {
            parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                .unwrap()
                .build()
                .unwrap()
                .map(|batch| batch.unwrap().num_rows())
                .sum()
        });
        rows.push((episode["envIndex"].as_i64().unwrap(), count));
    }
    rows.sort_unstable();
    rows
}

struct PairedScene {
    scene: Scene,
    resets: std::sync::Arc<std::sync::Barrier>,
}
impl Env for PairedScene {
    fn observation_space(&self) -> Space {
        self.scene.observation_space()
    }
    fn action_space(&self) -> Space {
        self.scene.action_space()
    }
    fn reset(
        &mut self,
        seed: Option<i64>,
        options: Option<&InfoDict>,
    ) -> Result<(Value, InfoDict)> {
        self.resets.wait();
        self.scene.reset(seed, options)
    }
    fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        self.scene.step(action)
    }
}

#[test]
fn episodes_of_a_lane_endpoint_record_their_own_lane() {
    let resets = std::sync::Arc::new(std::sync::Barrier::new(2));
    let server = crate::EnvServer::lanes(
        (0..2)
            .map(|_| PairedScene {
                scene: Scene {
                    episode: 0,
                    step: 0,
                },
                resets: resets.clone(),
            })
            .collect(),
        crate::EnvServerOptions {
            address: Some(crate::tests::ENV_ADDRESS.into()),
            options: Some(crate::tests::env_serve_options()),
            ..Default::default()
        },
    )
    .unwrap();
    server.start().unwrap();
    let mut recorder = Recorder::new(RecorderOptions::default()).unwrap();
    let record: RecordSpec =
        serde_json::from_value(json!({"trajectory": {"action": "raw"}})).unwrap();
    let mut capture = recorder
        .capture(
            "policy",
            "scene",
            RecorderCaptureOptions {
                record: Some(record),
                ..Default::default()
            },
        )
        .unwrap();
    let model = Model::new(
        |_: Value| Ok(Value::List(vec![Value::Float(0.)])),
        ModelOptions {
            spec: Some(crate::NO_ADAPTER),
            ..Default::default()
        },
    )
    .unwrap();
    model
        .run(
            server.address(),
            RunOptions {
                episodes: Some(4),
                hooks: Some(&mut *capture),
                ..Default::default()
            },
        )
        .unwrap();
    server.shutdown().unwrap();
    let out = tempfile::tempdir().unwrap();
    let bundle = recorder
        .export_(out.path().join("bundle"), RecorderExportOptions::default())
        .unwrap();
    assert_eq!(
        episode_rows(&bundle.join("workloads/c0001/attempts/a001")),
        [(0, 4), (0, 4), (1, 4), (1, 4)]
    );
}

/// Fails the run at the end of the episode of seed 1, before the recorder hears of it.
struct Failing(Box<dyn RunHooks>);
impl RunHooks for Failing {
    fn on_run_start(&mut self, context: std::sync::Arc<dyn RunContext>) -> Result<()> {
        self.0.on_run_start(context)
    }
    fn on_episode_start(&mut self, episode: i64, seed: Option<i64>) -> Result<crate::Flow> {
        self.0.on_episode_start(episode, seed)
    }
    fn on_episode_end(&mut self, result: &crate::EpisodeResult) -> Result<()> {
        if result.seed == Some(1) {
            return Err(crate::Error::Runtime("boom".into()));
        }
        self.0.on_episode_end(result)
    }
    fn artifacts(&mut self) -> Option<super::ArtifactTap> {
        self.0.artifacts()
    }
}

#[test]
fn a_run_after_a_failed_one_overwrites_no_episode_and_lists_its_own() {
    let mut recorder = Recorder::new(RecorderOptions::default()).unwrap();
    let capture = recorder
        .capture(
            "policy",
            "scene",
            RecorderCaptureOptions {
                record: Some(RecordSpec::default()),
                ..Default::default()
            },
        )
        .unwrap();
    let mut hooks = Failing(capture);
    let mut run = |seeds: Vec<i64>| {
        let mut env = Scene {
            episode: 0,
            step: 0,
        };
        still().run(
            &mut env,
            RunOptions {
                seeds: Some(seeds),
                hooks: Some(&mut hooks),
                ..Default::default()
            },
        )
    };
    run(vec![0, 1, 2]).unwrap_err();
    run(vec![10, 11]).unwrap();

    let out = tempfile::tempdir().unwrap();
    let bundle = recorder
        .export_(out.path().join("bundle"), RecorderExportOptions::default())
        .unwrap();
    let root = bundle.join("workloads/c0001/attempts/a001/episodes");
    let kept = [(1, 0), (3, 10), (4, 11)];
    for (number, seed) in kept {
        let episode = read_json(&root.join(format!("ep{number:06}/episode.json")));
        assert_eq!(episode["seed"], seed);
    }
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), kept.len());
    let listed: Vec<_> = recorder.workloads()[0]
        .episodes
        .iter()
        .map(|episode| (episode.index + 1, episode.seed))
        .collect();
    assert_eq!(listed, kept.map(|(number, seed)| (number, Some(seed))));
}

struct Seeded(Scene);
impl Env for Seeded {
    fn observation_space(&self) -> Space {
        self.0.observation_space()
    }
    fn action_space(&self) -> Space {
        self.0.action_space()
    }
    fn reset(
        &mut self,
        seed: Option<i64>,
        options: Option<&InfoDict>,
    ) -> Result<(Value, InfoDict)> {
        let (observation, mut info) = self.0.reset(seed, options)?;
        info.insert("seed", 7_i64);
        Ok((observation, info))
    }
    fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        self.0.step(action)
    }
}

#[test]
fn an_episode_is_recorded_under_the_runs_seed_before_the_envs() {
    for (seeds, recorded) in [(Some(vec![41]), 41), (None, 7)] {
        let mut recorder = Recorder::new(RecorderOptions::default()).unwrap();
        let mut capture = recorder
            .capture(
                "policy",
                "scene",
                RecorderCaptureOptions {
                    record: Some(RecordSpec::default()),
                    ..Default::default()
                },
            )
            .unwrap();
        let mut env = Seeded(Scene {
            episode: 0,
            step: 0,
        });
        still()
            .run(
                &mut env,
                RunOptions {
                    seeds,
                    hooks: Some(&mut *capture),
                    ..Default::default()
                },
            )
            .unwrap();
        let out = tempfile::tempdir().unwrap();
        let bundle = recorder
            .export_(out.path().join("bundle"), RecorderExportOptions::default())
            .unwrap();
        let episode = "workloads/c0001/attempts/a001/episodes/ep000001/episode.json";
        assert_eq!(read_json(&bundle.join(episode))["seed"], recorded);
        let result = &read_json(&bundle.join("result.json"))["workloads"][0];
        assert_eq!(result["episodes"][0]["seed"], recorded);
    }
}

fn still() -> Model {
    Model::new(
        |_: Value| Ok(Value::List(vec![Value::Float(0.)])),
        ModelOptions {
            spec: Some(crate::NO_ADAPTER),
            ..Default::default()
        },
    )
    .unwrap()
}

struct Ending(Box<dyn RunHooks>);
impl RunHooks for Ending {
    fn on_run_start(&mut self, context: std::sync::Arc<dyn RunContext>) -> Result<()> {
        self.0.on_run_start(context)
    }
    fn on_episode_start(&mut self, episode: i64, seed: Option<i64>) -> Result<crate::Flow> {
        self.0.on_episode_start(episode, seed)
    }
    fn on_step(&mut self, event: &StepEvent) -> Result<crate::Flow> {
        self.0.on_step(event)?;
        Ok(match (event.episode, event.step) {
            (0, 1) => crate::Flow::end_episode("unsafe"),
            (1, 0) => crate::Flow::stop("enough"),
            _ => crate::Flow::Continue,
        })
    }
    fn on_episode_end(&mut self, result: &crate::EpisodeResult) -> Result<()> {
        self.0.on_episode_end(result)
    }
    fn on_run_end(&mut self, result: &RunResult) -> Result<()> {
        self.0.on_run_end(result)
    }
    fn artifacts(&mut self) -> Option<super::ArtifactTap> {
        self.0.artifacts()
    }
}

#[test]
fn a_bundle_keeps_the_reasons_a_hook_ended_episodes_and_stopped_the_run() {
    let mut recorder = Recorder::new(RecorderOptions::default()).unwrap();
    let record: RecordSpec =
        serde_json::from_value(json!({"trajectory": {"action": "raw"}})).unwrap();
    let capture = recorder
        .capture(
            "policy",
            "scene",
            RecorderCaptureOptions {
                record: Some(record),
                ..Default::default()
            },
        )
        .unwrap();
    let mut hooks = Ending(capture);
    let model = Model::new(
        |_: Value| Ok(Value::List(vec![Value::Float(0.)])),
        ModelOptions {
            spec: Some(crate::NO_ADAPTER),
            ..Default::default()
        },
    )
    .unwrap();
    let mut env = Scene {
        episode: 0,
        step: 0,
    };
    model
        .run(
            &mut env,
            RunOptions {
                episodes: Some(3),
                hooks: Some(&mut hooks),
                ..Default::default()
            },
        )
        .unwrap();
    let out = tempfile::tempdir().unwrap();
    let bundle = recorder
        .export_(out.path().join("bundle"), RecorderExportOptions::default())
        .unwrap();
    let mut reasons: Vec<_> =
        std::fs::read_dir(bundle.join("workloads/c0001/attempts/a001/episodes"))
            .unwrap()
            .map(|dir| {
                let episode = read_json(&dir.unwrap().path().join("episode.json"));
                (
                    episode["episodeIndex"].as_i64().unwrap(),
                    episode.get("endReason").cloned(),
                )
            })
            .collect();
    reasons.sort_by_key(|(index, _)| *index);
    assert_eq!(
        reasons,
        [(1, Some(json!("unsafe"))), (2, Some(json!("enough")))]
    );
    let loaded = RunResult::load(&bundle).unwrap();
    let ends: Vec<_> = loaded
        .episodes
        .iter()
        .map(|e| (e.steps, e.end_reason.as_deref()))
        .collect();
    assert_eq!(ends, [(2, Some("unsafe")), (1, Some("enough"))]);
    assert_eq!(loaded.stop_reason.as_deref(), Some("enough"));
}

#[test]
fn a_later_envs_camera_keeps_its_name_and_is_turned_upright() {
    let scene = Scene {
        episode: 0,
        step: 0,
    };
    let camera = |later: fn(&mut Json)| {
        let mut tags = json!({
            "observation": {
                "agentview": {"type": "image", "role": "image/primary", "upside_down": true},
            },
            "action": {"components": [{"role": "action/gripper", "dim": 1}]},
        });
        later(&mut tags);
        let mut metadata = crate::Metadata::new();
        metadata.insert(EnvTags::KEY, crate::specs::json_to_value(tags));
        let contract = crate::specs::EnvContract::new(
            "Later-v0".into(),
            scene.observation_space().spec().clone(),
            scene.action_space().spec().clone(),
            None,
            1,
            Some(metadata),
            rlmesh_spaces::AutoresetMode::Disabled,
        );
        let spec = VideoRecordSpec {
            raw: vec!["primary".into()],
            ..Default::default()
        };
        super::video::Video::resolve(&spec, Default::default(), &contract.to_wire().unwrap())
            .unwrap()
            .cameras
            .into_iter()
            .map(|(_, camera)| (camera.name, camera.upside_down))
            .collect::<Vec<_>>()
    };
    let today = camera(|_| {});
    assert_eq!(today, [("primary".to_string(), true)]);
    for later in [
        (|tags| tags["later"] = json!(1)) as fn(&mut Json),
        |tags| tags["action"]["later"] = json!(1),
        |tags| tags["observation"]["agentview"]["later"] = json!(1),
        |tags| tags["observation"]["x-note"] = json!({"type": "pinhole"}),
    ] {
        assert_eq!(camera(later), today);
    }
}
