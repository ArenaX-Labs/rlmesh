//! Compiles an evaluation request into the workloads one machine runs;
//! `conformance/eval_plans.v1.json` pins the results.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use rlmesh::binding::{TRIAL_INDEX_OPTION, episode_seed};
use rlmesh::{Error, Result};

pub const MAKE_KWARGS_VAR: &str = "RLMESH_MAKE_KWARGS";

const DEFAULT_SEED: i64 = 0;

const MAX_DEFAULT_WORKERS: i64 = 300;

const EPISODE_CAP_KEYS: [&str; 2] = ["max_episode_steps", "max_steps"];

const SHARD_KEYS: [&str; 3] = [
    "episodeShardIndex",
    "episodeShardCount",
    "episodeShardOffset",
];

const REQUEST_FIELDS: &[&str] = &[
    "models",
    "tasks",
    "replanEvery",
    "inferenceDelay",
    "metadata",
    "tags",
];
const RENAMED: &[(&str, &str)] = &[
    (
        "asyncPrefetchLead",
        "it is inferenceDelay in rlmesh 0.2, the simulated inference delay in steps (a lead of n \
         is an inferenceDelay of n + 1)",
    ),
    (
        "maxActionChunk",
        "it is replanEvery in rlmesh 0.2, the steps between a model's replans (the same number)",
    ),
];
const MODEL_FIELDS: &[&str] = &["model", "checkpoint", "envVars"];
const TASK_FIELDS: &[&str] = &[
    "taskId", "env", "episodes", "models", "seed", "seeds", "envVars", "metadata", "workers",
    "pairing",
];

const BATCHER: &str = "a local model container batches with its own defaults (rlmesh.BatchOptions)";
const RECORD: &str = "local runs do not record media yet";

const PLATFORM_ONLY: &[(&str, &str)] = &[
    ("projectId", "projects scope evaluations on the platform"),
    (
        "managed",
        "placement and scaling (clusterId, maxParallelWorkloads, modelReplicas, \
         accelerator, requireVerified) are the platform's",
    ),
    (
        "resources",
        "container sizing is the platform's; a local container takes what the host gives it",
    ),
    (
        "residentKeepAliveSeconds",
        "resident models are a platform feature",
    ),
    ("timeoutSeconds", "the run deadline is the platform's"),
    ("maxAttempts", "attempt retries are the platform's"),
    ("maxBatchSize", BATCHER),
    ("batchWindowMs", BATCHER),
    ("maxInFlightBatches", BATCHER),
    (
        "clientsPerServer",
        "model server admission is the platform's",
    ),
    ("record", RECORD),
];
const MODEL_PLATFORM_ONLY: &[(&str, &str)] = &[
    (
        "variant",
        "compute variants are chosen by the platform's placement",
    ),
    ("resources", "container sizing is the platform's"),
];
const TASK_PLATFORM_ONLY: &[(&str, &str)] = &[
    ("record", RECORD),
    ("perturbation", "perturbations run on the platform"),
    (
        "variant",
        "environment profiles are chosen by the platform's placement",
    ),
];

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelRef {
    pub model: String,
    #[serde(default)]
    pub checkpoint: Option<String>,
    #[serde(default)]
    pub env_vars: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskRef {
    pub task_id: String,
    pub env: String,
    pub episodes: i64,
    /// `model` or `model@checkpoint`; all when empty.
    #[serde(default)]
    pub models: Vec<String>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub seeds: Vec<i64>,
    #[serde(default)]
    pub env_vars: BTreeMap<String, String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
    #[serde(default)]
    pub workers: Option<i64>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalRequest {
    pub models: Vec<ModelRef>,
    pub tasks: Vec<TaskRef>,
    #[serde(default)]
    pub replan_every: Option<u32>,
    #[serde(default)]
    pub inference_delay: Option<u32>,
}

impl EvalRequest {
    /// Every field a local run cannot honour is refused by name, all at once.
    pub fn parse(document: &Value) -> Result<Self> {
        let mut refused = Vec::new();
        refuse_fields(document, "", REQUEST_FIELDS, PLATFORM_ONLY, &mut refused);
        let entries = |key: &str| document[key].as_array().cloned().unwrap_or_default();
        for (i, model) in entries("models").iter().enumerate() {
            let at = format!("models[{i}].");
            refuse_fields(model, &at, MODEL_FIELDS, MODEL_PLATFORM_ONLY, &mut refused);
            refuse_env_vars(model, &at, "model", &mut refused);
            if model["checkpoint"]
                .as_str()
                .is_some_and(|c| c.contains("://"))
            {
                // TODO: fetch checkpoint URIs locally once eval run downloads artifacts.
                refused.push(format!(
                    "{at}checkpoint: a checkpoint URI is fetched by the platform; name one the \
                     model's package label declares"
                ));
            }
        }
        for (i, task) in entries("tasks").iter().enumerate() {
            let at = format!("tasks[{i}].");
            refuse_fields(task, &at, TASK_FIELDS, TASK_PLATFORM_ONLY, &mut refused);
            refuse_env_vars(task, &at, "env", &mut refused);
            match task["pairing"].as_str() {
                None | Some("" | "native") => {}
                Some("transfer") => refused.push(format!(
                    "{at}pairing: transfer runs are not in local runs yet"
                )),
                Some(other) => {
                    refused.push(format!("{at}pairing: {other:?} is not native or transfer"))
                }
            }
        }
        if !refused.is_empty() {
            return Err(Error::invalid_argument(format!(
                "this request cannot run locally:\n  {}",
                refused.join("\n  ")
            )));
        }
        let request: Self = serde_json::from_value(document.clone())
            .map_err(|err| Error::invalid_argument(format!("evaluation request: {err}")))?;
        request.validate()?;
        Ok(request)
    }

    fn validate(&self) -> Result<()> {
        let invalid = |message: String| Err(Error::invalid_argument(message));
        if self.models.is_empty() {
            return invalid("at least one model is required".into());
        }
        if self.tasks.is_empty() {
            return invalid("at least one task is required".into());
        }
        let mut seen = BTreeSet::new();
        for model in &self.models {
            if !seen.insert((&model.model, &model.checkpoint)) {
                return invalid(format!(
                    "model {} appears twice with the same checkpoint",
                    model.model
                ));
            }
        }
        for task in &self.tasks {
            let id = &task.task_id;
            if id.trim().is_empty() {
                return invalid("every task requires a taskId".into());
            }
            if task.episodes <= 0 {
                return invalid(format!("task {id}: episodes must be greater than zero"));
            }
            if !task.seeds.is_empty() {
                if task.seed.is_some() {
                    return invalid(format!("task {id}: seed and seeds are mutually exclusive"));
                }
                if task.seeds.len() as i64 != task.episodes {
                    return invalid(format!(
                        "task {id}: seeds has {} entries, want {} (one per episode)",
                        task.seeds.len(),
                        task.episodes
                    ));
                }
            }
            if let Some(workers) = task.workers {
                if workers < 1 {
                    return invalid(format!("task {id}: workers must be at least 1"));
                }
                if workers > task.episodes {
                    return invalid(format!(
                        "task {id}: workers ({workers}) exceeds episodes ({})",
                        task.episodes
                    ));
                }
                if let Some(key) = SHARD_KEYS.iter().find(|k| task.metadata.contains_key(**k)) {
                    return invalid(format!(
                        "task {id}: metadata key {key} is set by the plan when workers is given"
                    ));
                }
            }
            for name in &task.models {
                let model = name.split_once('@').map_or(name.as_str(), |(m, _)| m);
                if !self.models.iter().any(|m| m.model == model) {
                    return invalid(format!(
                        "task {id}: models filter names {name:?}, which is not in request.models"
                    ));
                }
            }
        }
        Ok(())
    }
}

fn refuse_fields(
    object: &Value,
    at: &str,
    accepted: &[&str],
    platform_only: &[(&str, &str)],
    refused: &mut Vec<String>,
) {
    for key in object.as_object().into_iter().flat_map(Map::keys) {
        if accepted.contains(&key.as_str()) {
            continue;
        }
        if let Some((_, why)) = RENAMED.iter().find(|(name, _)| name == key) {
            refused.push(format!("{at}{key}: {why}"));
            continue;
        }
        match platform_only.iter().find(|(name, _)| name == key) {
            Some((_, why)) => refused.push(format!("{at}{key}: {why}")),
            None => refused.push(format!("{at}{key}: not an evaluation request field")),
        }
    }
}

fn refuse_env_vars(object: &Value, at: &str, side: &str, refused: &mut Vec<String>) {
    for key in object["envVars"]
        .as_object()
        .into_iter()
        .flat_map(Map::keys)
    {
        if key != MAKE_KWARGS_VAR {
            refused.push(format!(
                "{at}envVars.{key}: a local {side} container gets no env vars besides \
                 {MAKE_KWARGS_VAR}"
            ));
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ImageEntry {
    pub image: String,
    #[serde(default)]
    pub package: Value,
    #[serde(default)]
    pub describe: Value,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct Images {
    pub models: BTreeMap<String, ImageEntry>,
    pub envs: BTreeMap<String, ImageEntry>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlanModel {
    pub label: String,
    pub model: String,
    pub checkpoint: Option<String>,
    pub image: String,
    pub params: Map<String, Value>,
    pub gpu: bool,
    /// `None` leaves it to the model's own cadence, else the env's chunk.
    pub replan: Option<Replan>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Replan {
    /// In steps.
    pub every: u32,
    pub from: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shard {
    /// 0-based.
    pub index: u64,
    pub count: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Workload {
    pub id: String,
    /// Index into [`Plan::models`].
    pub model: usize,
    pub task: String,
    pub shard: Option<Shard>,
    pub env: String,
    pub env_image: String,
    pub env_params: Map<String, Value>,
    pub env_gpu: bool,
    pub scenario: Option<String>,
    pub suite: Option<String>,
    pub episodes: u64,
    pub seed: Option<i64>,
    pub seeds: Vec<i64>,
    /// The env and its scenario, never the model.
    pub seed_key: String,
    pub seed_slot_offset: u64,
    /// For an env whose `resetOptions` name `trial_index`.
    pub trial_index_base: Option<u64>,
    pub max_episode_steps: Option<u64>,
}

impl Workload {
    pub fn episode_seeds(&self) -> Vec<i64> {
        if !self.seeds.is_empty() {
            return self.seeds.clone();
        }
        let base = self.seed.unwrap_or(DEFAULT_SEED);
        (0..self.episodes)
            .map(|i| episode_seed(base, &self.seed_key, self.seed_slot_offset + i))
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Plan {
    pub models: Vec<PlanModel>,
    /// Models × tasks × shards, in that order.
    pub workloads: Vec<Workload>,
    pub inference_delay: Option<u32>,
    pub warnings: Vec<String>,
}

struct TaskShard<'a> {
    task: &'a TaskRef,
    id: String,
    episodes: i64,
    seed: Option<i64>,
    seeds: Vec<i64>,
    metadata: BTreeMap<String, String>,
}

pub fn compile(request: &EvalRequest, images: &Images) -> Result<Plan> {
    let shards = expand_workers(&request.tasks);
    let split = checkpoint_split(&request.models);
    let mut plan = Plan {
        models: Vec::new(),
        workloads: Vec::new(),
        inference_delay: request.inference_delay,
        warnings: Vec::new(),
    };
    let mut matched = BTreeSet::new();
    let mut ids = BTreeSet::new();
    for model_ref in &request.models {
        let entry = images.models.get(&model_ref.model).ok_or_else(|| {
            Error::invalid_argument(format!("no image for model {}", model_ref.model))
        })?;
        let package = &entry.package;
        let checkpoints = list(&package["checkpoints"]);
        let checkpoint = resolve_checkpoint(model_ref, &checkpoints)?;
        let label = match (&checkpoint, split.contains(&model_ref.model)) {
            (Some(checkpoint), true) => format!("{}@{checkpoint}", model_ref.model),
            _ => model_ref.model.clone(),
        };
        for key in package["envVars"]
            .as_object()
            .into_iter()
            .flat_map(Map::keys)
        {
            if key != MAKE_KWARGS_VAR {
                plan.warnings.push(format!(
                    "{}: its package sets {key}, which a local container does not get",
                    model_ref.model
                ));
            }
        }
        let replan = match request.replan_every {
            Some(every) if every > 0 => Some(Replan {
                every,
                from: "as given".into(),
            }),
            _ => {
                let (replan, cut) = labelled_replan(entry, checkpoint.as_deref());
                plan.warnings
                    .extend(cut.map(|cut| format!("{}: {cut}", model_ref.model)));
                replan
            }
        };
        let model_index = plan.models.len();
        plan.models.push(PlanModel {
            label: label.clone(),
            model: model_ref.model.clone(),
            checkpoint: checkpoint.clone(),
            image: entry.image.clone(),
            params: model_params(model_ref, package, &checkpoints, checkpoint.as_deref())?,
            gpu: package["resourceClass"] == "gpu",
            replan,
        });
        for shard in &shards {
            let task = shard.task;
            let env = images.envs.get(&task.env).ok_or_else(|| {
                Error::invalid_argument(format!(
                    "task {}: no image for env {}",
                    task.task_id, task.env
                ))
            })?;
            let groups = scenario_groups(env);
            let scenario = resolve_scenario(&groups, task, &shard.id)?;
            if !task.models.is_empty() {
                if !task_models_match(&task.models, &model_ref.model, checkpoint.as_deref()) {
                    continue;
                }
                matched.insert(task.task_id.clone());
            }
            refuse_unscoped_checkpoint(model_ref, task, &checkpoints, &checkpoint, &scenario)?;
            let binding = bind_env(package, env, &groups, &scenario, task, &shard.id, model_ref)?;

            let mut seed_env = shard
                .metadata
                .get("environmentId")
                .filter(|id| !id.is_empty())
                .cloned()
                .unwrap_or_else(|| match &scenario {
                    Some(s) => format!("{}:{}", task.env, s.key),
                    None => task.env.clone(),
                });
            let delivers_trial = list(&env.package["resetOptions"])
                .iter()
                .any(|option| option == TRIAL_INDEX_OPTION);
            let (offset, trial) = match shard.metadata.get("episodeShardIndex") {
                None => (0, Some(0)),
                Some(index) => match shard
                    .metadata
                    .get("episodeShardOffset")
                    .and_then(|offset| offset.parse::<u64>().ok())
                {
                    Some(offset) => (offset, Some(offset)),
                    None => {
                        seed_env = format!("{seed_env}#{index}");
                        (0, None)
                    }
                },
            };
            let id = format!("{}__{}", file_safe(&label), file_safe(&shard.id));
            if !ids.insert(id.clone()) {
                return Err(Error::invalid_argument(format!(
                    "two workloads of the request are both named {id}"
                )));
            }
            let shard_of = |key: &str| shard.metadata.get(key).and_then(|v| v.parse::<u64>().ok());
            plan.workloads.push(Workload {
                id,
                model: model_index,
                task: task.task_id.clone(),
                shard: shard_of(SHARD_KEYS[0])
                    .zip(shard_of(SHARD_KEYS[1]))
                    .map(|(index, count)| Shard { index, count }),
                env: task.env.clone(),
                env_image: env.image.clone(),
                env_params: binding.params,
                env_gpu: env.package["resourceClass"] == "gpu",
                suite: scenario
                    .as_ref()
                    .map(|s| s.key.split('/').next().unwrap_or_default().to_string()),
                scenario: scenario.map(|s| s.key),
                episodes: shard.episodes as u64,
                seed: shard.seed,
                seeds: shard.seeds.clone(),
                seed_key: seed_env,
                seed_slot_offset: offset,
                trial_index_base: trial.filter(|_| delivers_trial),
                max_episode_steps: binding.cap,
            });
        }
    }
    for task in &request.tasks {
        if !task.models.is_empty() && !matched.contains(&task.task_id) {
            return Err(Error::invalid_argument(format!(
                "task {}: models filter {:?} matches no request model@checkpoint",
                task.task_id, task.models
            )));
        }
    }
    Ok(plan)
}

/// The checkpoint's interval in the package label, else the model's; 1 or less is unset. One past
/// the model's chunk is cut to it, with a warning.
fn labelled_replan(
    model: &ImageEntry,
    checkpoint: Option<&str>,
) -> (Option<Replan>, Option<String>) {
    let capabilities = &model.package["capabilities"];
    let own = checkpoint.and_then(|name| {
        let interval = capabilities["checkpointActionHorizon"].get(name)?;
        Some((interval, format!("checkpoint {name} in its package label")))
    });
    let (interval, from) =
        own.unwrap_or_else(|| (&capabilities["actionHorizon"], "its package label".into()));
    let Some(every) = positive_int32(interval).filter(|every| *every > 1) else {
        return (None, None);
    };
    let chunk = positive_int32(&model.describe["native_chunk"]).unwrap_or(every);
    let cut = (every > chunk).then(|| {
        format!(
            "its package label replans every {every} steps, but one predict returns {chunk} \
             actions, so it replans every {chunk}"
        )
    });
    let every = every.min(chunk) as u32;
    (Some(Replan { every, from }), cut)
}

fn expand_workers(tasks: &[TaskRef]) -> Vec<TaskShard<'_>> {
    let total: i64 = tasks.iter().map(|t| t.episodes).sum();
    let per_worker = ((total + MAX_DEFAULT_WORKERS - 1) / MAX_DEFAULT_WORKERS).max(1);
    let mut shards = Vec::new();
    for task in tasks {
        let seed = match (task.seed, task.seeds.is_empty()) {
            (None, true) => Some(DEFAULT_SEED),
            (seed, _) => seed,
        };
        let workers = match task.workers {
            Some(workers) => workers,
            None if task.episodes > per_worker => (task.episodes + per_worker - 1) / per_worker,
            None => 1,
        };
        if workers <= 1 || task.episodes < workers {
            shards.push(TaskShard {
                task,
                id: task.task_id.clone(),
                episodes: task.episodes,
                seed,
                seeds: task.seeds.clone(),
                metadata: task.metadata.clone(),
            });
            continue;
        }
        let (each, remainder) = (task.episodes / workers, task.episodes % workers);
        let mut offset = 0;
        for i in 0..workers {
            let episodes = each + i64::from(i < remainder);
            let mut metadata = task.metadata.clone();
            for (key, value) in SHARD_KEYS.iter().zip([i, workers, offset]) {
                metadata.insert((*key).to_string(), value.to_string());
            }
            shards.push(TaskShard {
                task,
                id: format!("{}--s{}", task.task_id, i + 1),
                episodes,
                seed,
                seeds: task
                    .seeds
                    .get(offset as usize..(offset + episodes) as usize)
                    .map(<[i64]>::to_vec)
                    .unwrap_or_default(),
                metadata,
            });
            offset += episodes;
        }
    }
    shards
}

fn checkpoint_split(models: &[ModelRef]) -> BTreeSet<String> {
    let mut checkpoints: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for model in models {
        checkpoints
            .entry(&model.model)
            .or_default()
            .insert(model.checkpoint.as_deref().unwrap_or_default());
    }
    checkpoints
        .into_iter()
        .filter(|(_, set)| set.len() > 1)
        .map(|(model, _)| model.to_string())
        .collect()
}

fn resolve_checkpoint(model: &ModelRef, checkpoints: &[Value]) -> Result<Option<String>> {
    for checkpoint in checkpoints {
        let name = checkpoint["name"].as_str().unwrap_or_default();
        if !list(&checkpoint["scenarios"]).is_empty() || checkpoint.get("entrypoint").is_some() {
            // TODO: port checkpointForScenario's per-scenario pick and the entrypoint override.
            return Err(Error::invalid_argument(format!(
                "model {}: checkpoint {name} declares scenarios or an entrypoint, which local \
                 runs do not pick by yet",
                model.model
            )));
        }
    }
    let names: Vec<&str> = checkpoints
        .iter()
        .filter_map(|c| c["name"].as_str())
        .collect();
    match &model.checkpoint {
        Some(requested) if names.contains(&requested.as_str()) => Ok(Some(requested.clone())),
        Some(requested) => Err(Error::invalid_argument(format!(
            "model {} declares no checkpoint {requested:?}",
            model.model
        ))),
        None => Ok(checkpoints
            .iter()
            .find(|c| c["default"] == true)
            .and_then(|c| c["name"].as_str())
            .or(names.first().copied())
            .map(str::to_string)),
    }
}

fn refuse_unscoped_checkpoint(
    model: &ModelRef,
    task: &TaskRef,
    checkpoints: &[Value],
    chosen: &Option<String>,
    scenario: &Option<Scenario>,
) -> Result<()> {
    let names_one = task.models.iter().any(|entry| {
        entry.contains('@')
            && task_models_match(std::slice::from_ref(entry), &model.model, chosen.as_deref())
    });
    if model.checkpoint.is_some() || scenario.is_none() || checkpoints.len() < 2 || names_one {
        return Ok(());
    }
    let names: Vec<&str> = checkpoints
        .iter()
        .filter_map(|c| c["name"].as_str())
        .collect();
    Err(Error::invalid_argument(format!(
        "task {}: model {} declares checkpoints {} but not which scenarios they fit, so its \
         default {} would run them unchecked; set models[].checkpoint to the one trained for them",
        task.task_id,
        model.model,
        names.join(", "),
        chosen.as_deref().unwrap_or_default()
    )))
}

fn model_params(
    model: &ModelRef,
    package: &Value,
    checkpoints: &[Value],
    checkpoint: Option<&str>,
) -> Result<Map<String, Value>> {
    let raw = model
        .env_vars
        .get(MAKE_KWARGS_VAR)
        .map(String::as_str)
        .or(package["envVars"][MAKE_KWARGS_VAR].as_str());
    let mut params = match raw {
        Some(raw) => kwargs(raw, &format!("model {}", model.model))?,
        None => Map::new(),
    };
    if let Some(found) = checkpoints
        .iter()
        .find(|c| c["name"].as_str() == checkpoint)
    {
        for (key, value) in found["params"].as_object().into_iter().flatten() {
            params.insert(key.clone(), value.clone());
        }
    }
    Ok(params)
}

fn task_models_match(filter: &[String], model: &str, checkpoint: Option<&str>) -> bool {
    filter.iter().any(|entry| match entry.split_once('@') {
        Some((name, at)) => name == model && Some(at) == checkpoint,
        None => entry == model,
    })
}

#[derive(Clone, Debug)]
struct Scenario {
    key: String,
    params: Option<Map<String, Value>>,
}

/// In the env's order; an id without a group is in `tasks`.
pub fn scenarios(env: &ImageEntry) -> Vec<(String, Vec<String>)> {
    scenario_groups(env)
        .into_iter()
        .map(|(group, scenarios)| (group, scenarios.into_iter().map(|(_, s)| s.key).collect()))
        .collect()
}

fn scenario_groups(env: &ImageEntry) -> Vec<(String, Vec<(String, Scenario)>)> {
    let mut groups: Vec<(String, Vec<(String, Scenario)>)> = Vec::new();
    let packaged = list(&env.package["scenarioGroups"]);
    if !packaged.is_empty() {
        for group in packaged {
            let id = text(&group["id"]);
            let scenarios = list(&group["scenarios"])
                .iter()
                .map(|s| {
                    let params = s["envVars"][MAKE_KWARGS_VAR]
                        .as_str()
                        .and_then(|raw| serde_json::from_str(raw).ok());
                    let key = format!("{id}/{}", text(&s["id"]));
                    (text(&s["id"]), Scenario { key, params })
                })
                .collect();
            groups.push((id, scenarios));
        }
        return groups;
    }
    for variant in list(&env.describe["variants"]["catalog"]) {
        if variant.get("error").is_some() {
            continue;
        }
        let id = match &variant["id"] {
            Value::Null => continue,
            Value::String(id) => id.clone(),
            other => other.to_string(),
        };
        let (group, scenario) = match id.rfind('/') {
            Some(0) => ("tasks".to_string(), id[1..].to_string()),
            Some(cut) => (id[..cut].to_string(), id[cut + 1..].to_string()),
            None => ("tasks".to_string(), id.clone()),
        };
        if scenario.is_empty() {
            continue;
        }
        let params = variant["params"]
            .as_object()
            .filter(|p| !p.is_empty())
            .cloned();
        let entry = (
            scenario.clone(),
            Scenario {
                key: format!("{group}/{scenario}"),
                params,
            },
        );
        match groups.iter_mut().find(|(g, _)| *g == group) {
            Some((_, scenarios)) => scenarios.push(entry),
            None => groups.push((group, vec![entry])),
        }
    }
    groups
}

fn resolve_scenario(
    groups: &[(String, Vec<(String, Scenario)>)],
    task: &TaskRef,
    shard_id: &str,
) -> Result<Option<Scenario>> {
    if groups.is_empty() {
        return Ok(None);
    }
    let mut key = shard_id.split("--").next().unwrap_or_default();
    if let Some(tag) = task
        .metadata
        .get("environmentId")
        .and_then(|id| id.strip_prefix(&format!("{}:", task.env)))
    {
        key = tag;
    }
    let mut bare = Vec::new();
    for (_, scenarios) in groups {
        for (id, scenario) in scenarios {
            if scenario.key == key {
                return Ok(Some(scenario.clone()));
            }
            if id == key {
                bare.push(scenario);
            }
        }
    }
    if bare.len() == 1 {
        return Ok(Some(bare[0].clone()));
    }
    if task.env_vars.contains_key(MAKE_KWARGS_VAR) {
        return Ok(None);
    }
    if bare.len() > 1 {
        return Err(Error::invalid_argument(format!(
            "task {}: scenario {key:?} is ambiguous on environment {}; name it as \
             <group>/<scenario>",
            task.task_id, task.env
        )));
    }
    let want = key.split('/').next().unwrap_or_default();
    let examples: Vec<&str> = groups
        .iter()
        .find(|(id, scenarios)| id == want && !scenarios.is_empty())
        .map(|(_, scenarios)| scenarios.iter().map(|(_, s)| s.key.as_str()).collect())
        .unwrap_or_else(|| {
            groups
                .iter()
                .filter_map(|(_, s)| s.first().map(|(_, s)| s.key.as_str()))
                .collect()
        });
    Err(Error::invalid_argument(format!(
        "task {}: environment {} has no scenario {key:?}; taskId names one as \
         <group>/<scenario> (e.g. {}), or envVars pins {MAKE_KWARGS_VAR}",
        task.task_id,
        task.env,
        examples.first().copied().unwrap_or_default()
    )))
}

struct Binding {
    params: Map<String, Value>,
    cap: Option<u64>,
}

fn bind_env(
    model_package: &Value,
    env: &ImageEntry,
    groups: &[(String, Vec<(String, Scenario)>)],
    scenario: &Option<Scenario>,
    task: &TaskRef,
    task_id: &str,
    model: &ModelRef,
) -> Result<Binding> {
    let invalid = |message: String| Error::invalid_argument(format!("task {task_id}: {message}"));
    let present = match task.env_vars.get(MAKE_KWARGS_VAR) {
        Some(raw) => Some(kwargs(raw, &format!("task {task_id}"))?),
        None => scenario.as_ref().and_then(|s| s.params.clone()),
    };
    let pairing = pairing_for(model_package, &task.env, &env.package).map_err(invalid)?;
    let mut scenario_key = scenario.as_ref().map(|s| s.key.clone());
    if scenario_key.is_none() && pairing.is_some_and(|p| !obj(&p["scenarios"]).is_empty()) {
        scenario_key = present.as_ref().and_then(|want| {
            groups
                .iter()
                .flat_map(|(_, s)| s)
                .find(|(_, s)| s.params.as_ref().is_some_and(|p| same_kwargs(want, p)))
                .map(|(_, s)| s.key.clone())
        });
        if scenario_key.is_none() {
            return Err(invalid(format!(
                "pins {MAKE_KWARGS_VAR} that matches no scenario of {}, but {} declares \
                 per-scenario pairing params for it; name the scenario as <group>/<scenario>",
                task.env, model.model
            )));
        }
    }
    let mut bound = Map::new();
    if let Some(pairing) = pairing {
        bound.extend(obj(&pairing["params"]));
        if let Some(key) = &scenario_key {
            let group = key.split('/').next().unwrap_or_default();
            for layer in [group, key.as_str()] {
                if !layer.is_empty() {
                    bound.extend(obj(&pairing["scenarios"][layer]));
                }
            }
        }
    }
    let mut cap = take_cap(&mut bound, &model.model).map_err(invalid)?;
    let mut present = present.unwrap_or_default();
    if let Some(pinned) = take_cap(&mut present, &format!("task {task_id}")).map_err(invalid)? {
        cap = Some(pinned);
    }
    if cap.is_none() && env.package["requiresEpisodeCap"] == true {
        return Err(invalid(format!(
            "{} has no episode horizon of its own (requiresEpisodeCap), and {} pairs no \
             max_episode_steps for it under any of its names ({}); bind one in the model's \
             compatibility.envParams",
            task.env,
            model.model,
            env_names(&task.env, &env.package).concat().join(", ")
        )));
    }
    if let Some(cap) = cap
        && env_declares_param(&env.describe, EPISODE_CAP_KEYS[0])
    {
        bound.insert(EPISODE_CAP_KEYS[0].to_string(), cap.into());
    }
    let discriminants = discriminants(&env.describe);
    let mut keys: Vec<&String> = bound.keys().collect();
    keys.sort();
    for key in keys {
        let value = &bound[key];
        match present.get(key) {
            None => {
                present.insert(key.clone(), value.clone());
            }
            Some(existing) if same_param(existing, value) => {}
            Some(existing) if discriminants.contains(key) => {
                return Err(invalid(format!(
                    "pins {key}={existing}, but {} pairs {key} with {key}={value}; a \
                     discriminant decides which contract the environment serves, so the two \
                     cannot both hold",
                    model.model
                )));
            }
            Some(_) => {}
        }
    }
    Ok(Binding {
        params: present,
        cap,
    })
}

fn env_names(env: &str, package: &Value) -> Vec<Vec<String>> {
    let id = repository(env);
    let leaf = id.rsplit('/').next().unwrap_or_default().to_string();
    let name = package["name"].as_str().unwrap_or(id).to_string();
    let gym = package["gymId"]
        .as_str()
        .map_or(leaf.clone(), str::to_string);
    vec![
        vec![id.to_string()],
        vec![name, id.replace('/', "-"), leaf],
        vec![gym],
    ]
}

fn pairing_for<'a>(
    model_package: &'a Value,
    env: &str,
    env_package: &Value,
) -> std::result::Result<Option<&'a Value>, String> {
    let table = &model_package["compatibility"]["envParams"];
    for tier in env_names(env, env_package) {
        let mut hits: Vec<&String> = Vec::new();
        for name in &tier {
            if !name.is_empty() && table.get(name).is_some() && !hits.contains(&name) {
                hits.push(name);
            }
        }
        match hits.as_slice() {
            [] => {}
            [one] => return Ok(Some(&table[one.as_str()])),
            many => {
                let mut many: Vec<&str> = many.iter().map(|s| s.as_str()).collect();
                many.sort_unstable();
                return Err(format!(
                    "the model pairs environment {env} under {}; keep one",
                    many.join(" and ")
                ));
            }
        }
    }
    Ok(None)
}

fn take_cap(
    bound: &mut Map<String, Value>,
    owner: &str,
) -> std::result::Result<Option<u64>, String> {
    let mut cap = None;
    for key in EPISODE_CAP_KEYS {
        let Some(value) = bound.remove(key) else {
            continue;
        };
        let steps = positive_int32(&value).ok_or_else(|| {
            format!("{owner} pairs {key}={value}, which is not a positive step count")
        })?;
        if cap.is_some_and(|c| c != steps) {
            return Err(format!(
                "{owner} pairs both max_episode_steps and max_steps with different values; keep one"
            ));
        }
        cap = Some(steps);
    }
    Ok(cap)
}

fn env_declares_param(describe: &Value, name: &str) -> bool {
    let params = &describe["params"];
    let spec = &params["param_spec"];
    if !spec.is_object() || spec["extra"] == "passthrough" {
        return false;
    }
    list(&spec["params"])
        .iter()
        .chain(&list(&params["signature_tier"]))
        .any(|entry| entry["name"] == name)
}

fn discriminants(describe: &Value) -> Vec<String> {
    let contracts = &describe["env_contracts"];
    if contracts.get("error").is_some() {
        return Vec::new();
    }
    list(&contracts["discriminants"])
        .iter()
        .filter_map(|d| d.as_str().map(str::to_string))
        .collect()
}

fn positive_int32(value: &Value) -> Option<u64> {
    let n = match value {
        Value::Number(n) => n.as_i64().or_else(|| {
            n.as_f64()
                .filter(|f| f.fract() == 0.0 && f.abs() < 1e18)
                .map(|f| f as i64)
        })?,
        Value::String(s) => s.parse::<i32>().ok()?.into(),
        _ => return None,
    };
    (1..=i64::from(i32::MAX)).contains(&n).then_some(n as u64)
}

fn same_param(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same_param(a, b))
        }
        _ => a == b,
    }
}

fn same_kwargs(a: &Map<String, Value>, b: &Map<String, Value>) -> bool {
    !a.is_empty()
        && a.len() == b.len()
        && a.iter()
            .all(|(k, v)| b.get(k).is_some_and(|o| same_param(v, o)))
}

fn kwargs(raw: &str, owner: &str) -> Result<Map<String, Value>> {
    serde_json::from_str(raw).map_err(|err| {
        Error::invalid_argument(format!(
            "{owner}: {MAKE_KWARGS_VAR} must be a JSON object: {err}"
        ))
    })
}

fn repository(image: &str) -> &str {
    let image = image.split('@').next().unwrap_or(image);
    match image.rfind(':') {
        Some(colon) if !image[colon..].contains('/') => &image[..colon],
        _ => image,
    }
}

fn file_safe(name: &str) -> String {
    name.chars()
        .map(|c| match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '.' | '-' | '_' => c,
            _ => '_',
        })
        .collect()
}

fn list(value: &Value) -> Vec<Value> {
    value.as_array().cloned().unwrap_or_default()
}

fn obj(value: &Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

fn text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same_json(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::Object(x), Value::Object(y)) => {
                x.len() == y.len()
                    && x.iter()
                        .all(|(k, v)| y.get(k).is_some_and(|o| same_json(v, o)))
            }
            (Value::Array(x), Value::Array(y)) => {
                x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same_json(a, b))
            }
            _ => same_param(a, b),
        }
    }

    #[test]
    fn eval_plans_match_the_cross_language_fixture() {
        let fixture: Value =
            serde_json::from_str(include_str!("../conformance/eval_plans.v1.json")).unwrap();
        let images: Images = serde_json::from_value(fixture["images"].clone()).unwrap();
        let cases = fixture["cases"].as_array().unwrap();
        assert!(!cases.is_empty());
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let request = EvalRequest::parse(&case["request"]).unwrap();
            let outcome = compile(&request, &images);
            if let Some(error) = case["error"].as_str() {
                let message = outcome.err().map(|e| e.to_string()).unwrap_or_default();
                assert!(
                    message.contains(error),
                    "{name}: {message:?} lacks {error:?}"
                );
                continue;
            }
            let plan = outcome.unwrap_or_else(|err| panic!("{name}: {err}"));
            let got: Vec<Value> = plan
                .workloads
                .iter()
                .map(|w| {
                    serde_json::json!({
                        "model": plan.models[w.model].model,
                        "task": w.task,
                        "shard": w.shard.map(|s| s.index),
                        "episodes": w.episodes,
                        "seed": w.seed,
                        "seedKey": w.seed_key,
                        "seedSlotOffset": w.seed_slot_offset,
                        "trialIndexBase": w.trial_index_base,
                        "maxEpisodeSteps": w.max_episode_steps,
                        "envParams": w.env_params,
                        "episodeSeeds": w.episode_seeds(),
                    })
                })
                .collect();
            let want = case["workloads"].as_array().unwrap();
            assert_eq!(got.len(), want.len(), "{name}: workload count");
            for (got, want) in got.iter().zip(want) {
                assert!(same_json(got, want), "{name}:\n got {got}\nwant {want}");
            }
        }
    }

    #[test]
    fn a_model_replans_as_asked_else_as_its_checkpoints_label_else_as_its_own() {
        let labels = serde_json::json!({
            "actionHorizon": 10,
            "checkpointActionHorizon": {"goal": 15, "unset": 1, "long": 80},
        });
        let plan = |capabilities: &Value, checkpoint: &str, asked: Option<u32>, chunk: u32| {
            let model = serde_json::json!({
                "image": "m",
                "package": {"capabilities": capabilities, "checkpoints": [{"name": checkpoint}]},
                "describe": {"native_chunk": chunk},
            });
            let images = serde_json::json!({"models": {"m": model}, "envs": {"e": {"image": "e"}}});
            let request = serde_json::json!({
                "models": [{"model": "m"}],
                "tasks": [{"taskId": "t", "env": "e", "episodes": 1}],
                "replanEvery": asked,
            });
            let request = EvalRequest::parse(&request).unwrap();
            let plan = compile(&request, &serde_json::from_value(images).unwrap()).unwrap();
            let replan = plan.models[0].replan.clone();
            let replan = replan.map(|r| format!("{} {}", r.every, r.from));
            (replan.unwrap_or_default(), !plan.warnings.is_empty())
        };
        for (checkpoint, asked, chunk, want, cut) in [
            ("goal", Some(4), 50, "4 as given", false),
            ("goal", Some(1), 50, "1 as given", false),
            ("goal", Some(80), 50, "80 as given", false),
            ("other", Some(0), 50, "10 its package label", false),
            ("other", None, 50, "10 its package label", false),
            (
                "goal",
                None,
                50,
                "15 checkpoint goal in its package label",
                false,
            ),
            ("unset", None, 50, "", false),
            (
                "long",
                None,
                50,
                "50 checkpoint long in its package label",
                true,
            ),
            (
                "long",
                None,
                0,
                "80 checkpoint long in its package label",
                false,
            ),
        ] {
            let got = plan(&labels, checkpoint, asked, chunk);
            assert_eq!(got, (want.into(), cut), "{checkpoint} {asked:?} {chunk}");
        }
        for unset in [Value::Null, serde_json::json!({"actionHorizon": 1})] {
            assert_eq!(plan(&unset, "goal", None, 50).0, "", "{unset}");
        }
    }

    #[test]
    fn legacy_shard_metadata_without_an_offset_keys_on_the_shard_index() {
        let fixture: Value =
            serde_json::from_str(include_str!("../conformance/eval_plans.v1.json")).unwrap();
        let images: Images = serde_json::from_value(fixture["images"].clone()).unwrap();
        let request = EvalRequest::parse(&serde_json::json!({
            "models": [{"model": "prebuilt/noop/base"}],
            "tasks": [{
                "taskId": "libero_spatial/0",
                "env": "prebuilt/libero",
                "episodes": 1,
                "metadata": {"episodeShardIndex": "1", "episodeShardCount": "2"},
            }],
        }))
        .unwrap();
        let plan = compile(&request, &images).unwrap();
        let workload = &plan.workloads[0];
        assert!(workload.seed_key.ends_with("#1"), "{}", workload.seed_key);
        assert_eq!(workload.seed_slot_offset, 0);
        assert_eq!(workload.trial_index_base, None);
    }

    #[test]
    fn fields_a_local_run_cannot_honour_are_refused_by_name() {
        let base = serde_json::json!({
            "models": [{"model": "m"}],
            "tasks": [{"taskId": "t", "env": "e", "episodes": 2}],
        });
        for (edit, named) in [
            ("/managed", "managed:"),
            ("/maxBatchSize", "maxBatchSize:"),
            ("/projectId", "projectId:"),
            ("/name", "name: not an evaluation request field"),
            ("/models/0/variant", "models[0].variant:"),
            ("/models/0/envVars", "models[0].envVars.HF_TOKEN:"),
            ("/tasks/0/perturbation", "tasks[0].perturbation:"),
            ("/tasks/0/pairing", "tasks[0].pairing: transfer"),
        ] {
            let mut request = base.clone();
            let (parent, key) = edit.rsplit_once('/').unwrap();
            let value = match key {
                "envVars" => serde_json::json!({"HF_TOKEN": "x"}),
                "pairing" => "transfer".into(),
                _ => serde_json::json!({"clusterId": "c"}),
            };
            request.pointer_mut(parent).unwrap()[key] = value;
            let error = EvalRequest::parse(&request).unwrap_err().to_string();
            assert!(error.contains(named), "{edit}: {error}");
        }
        assert!(EvalRequest::parse(&base).is_ok());
    }
}
