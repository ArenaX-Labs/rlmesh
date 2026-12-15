//! `rlmesh eval run`: an evaluation on this machine, in Docker.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::eval_plan::{self as plan, EvalRequest, ImageEntry, Images, Plan, Workload};
use anyhow::{Context, Result, bail};
use rlmesh::binding::report::{EvalReport, read_bundles};
use serde_json::{Value, json};

use crate::check::{describe_run_args, docker_inspect, python_command, run_describe};
use crate::cli::EvalRunArgs;
use crate::image_check::{DESCRIBE_LABEL, ImageConfig, PACKAGE_LABEL};

const CATALOG_PREFIX: &str = "prebuilt/";
const CATALOG_REGISTRY: &str = "registry.rlmesh.dev";
const INDEX_SCHEMA: &str = "rlmesh.eval-run.v1";
const RUN_MODULE: &str = "rlmesh._eval_run";

pub(crate) fn eval_run(
    args: &EvalRunArgs,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Result<i32> {
    let mut resolver = Resolver::new(&args.tag);
    let document = match &args.file {
        Some(path) => crate::platform::read_request(path)?,
        None => {
            let Some((env, models @ [_, ..])) = args.names.split_last() else {
                bail!("name one or more models, then the env");
            };
            let env = request_name(env);
            let offered = plan::scenarios(resolver.entry(true, &env, stderr)?);
            build_request(args, models, &env, &offered)?
        }
    };
    if args.print_request {
        writeln!(stdout, "{}", serde_json::to_string_pretty(&document)?)?;
        return Ok(0);
    }
    let request = one_worker_per_task(EvalRequest::parse(&document)?);
    let (images, ids) = resolver.all(&request, stderr)?;
    let plan = plan::compile(&request, &images)?;
    for warning in &plan.warnings {
        writeln!(stderr, "warning: {warning}")?;
    }
    let gpus = match &args.gpus {
        Some(gpus) => Some(gpus.clone()),
        None => default_gpus(&plan, stderr)?,
    };

    let index_path = args.out.join("index.json");
    if index_path.exists() {
        if !args.resume {
            bail!(
                "{} holds a previous run; pass --resume to continue it, or another --out",
                args.out.display()
            );
        }
        let previous: Value = serde_json::from_str(&std::fs::read_to_string(&index_path)?)
            .with_context(|| format!("reading {}", index_path.display()))?;
        if let Some(changed) = changed_since(&previous, &document, &plan, &ids)? {
            bail!(
                "{} holds {changed}; --resume continues only the same run",
                args.out.display()
            );
        }
    }
    std::fs::create_dir_all(args.out.join("workloads"))?;
    let mut status: BTreeMap<String, Value> = BTreeMap::new();
    for workload in &plan.workloads {
        let bundle = bundle_dir(&args.out, workload);
        if args.resume && recorded(&bundle, workload) {
            status.insert(
                workload.id.clone(),
                json!({"status": "done", "resumed": true}),
            );
        } else if bundle.exists() {
            std::fs::remove_dir_all(&bundle)?;
        }
    }
    let pending: Vec<&str> = plan
        .workloads
        .iter()
        .map(|w| w.id.as_str())
        .filter(|id| !status.contains_key(*id))
        .collect();
    write_index(&index_path, &document, &plan, &ids, &status)?;
    let mut runner = None;
    if !pending.is_empty() {
        writeln!(
            stderr,
            "eval run: {} of {} workloads to run, {} recorded",
            pending.len(),
            plan.workloads.len(),
            plan.workloads.len() - pending.len()
        )?;
        let (verdicts, exit) = run_workloads(args, gpus.as_deref(), &plan, &ids, &pending)?;
        status.extend(verdicts);
        runner = exit_code(exit);
    }
    for id in pending {
        status.entry(id.to_string()).or_insert_with(
            || json!({"status": "failed", "error": "the runner exited without a verdict"}),
        );
    }
    write_index(&index_path, &document, &plan, &ids, &status)?;

    let done: Vec<PathBuf> = plan
        .workloads
        .iter()
        .filter(|w| status[&w.id]["status"] == "done")
        .map(|w| bundle_dir(&args.out, w))
        .collect();
    let report = EvalReport::load(&done)?;
    if args.json {
        writeln!(
            stdout,
            "{}",
            serde_json::to_string_pretty(&report.to_json())?
        )?;
    } else {
        writeln!(stdout, "{}", report.format_table())?;
    }
    let failed: Vec<(&String, &Value)> = status
        .iter()
        .filter(|(_, s)| s["status"] != "done")
        .collect();
    for (id, s) in &failed {
        writeln!(
            stderr,
            "failed: {id}: {}",
            s["error"].as_str().unwrap_or_default()
        )?;
    }
    Ok(runner.unwrap_or(i32::from(!failed.is_empty())))
}

/// `request` with every task that names no `workers` on one env container.
fn one_worker_per_task(mut request: EvalRequest) -> EvalRequest {
    for task in &mut request.tasks {
        task.workers.get_or_insert(1);
    }
    request
}

/// The request a model or env name stands for: an image reference as given,
/// else a catalog name.
fn request_name(name: &str) -> String {
    let reference = name.starts_with("docker://")
        || name.starts_with("sha256:")
        || name.contains("@sha256:")
        || name
            .split_once('/')
            .is_some_and(|(host, _)| host.contains(['.', ':']) || host == "localhost");
    match reference {
        true => name.strip_prefix("docker://").unwrap_or(name).to_string(),
        false => format!("{CATALOG_PREFIX}{}", shown(name)),
    }
}

/// A request name as a person typed it.
fn shown(name: &str) -> &str {
    name.strip_prefix(CATALOG_PREFIX).unwrap_or(name)
}

fn build_request(
    args: &EvalRunArgs,
    models: &[String],
    env: &str,
    offered: &[(String, Vec<String>)],
) -> Result<Value> {
    if args.checkpoint.is_some() && models.len() != 1 {
        bail!("--checkpoint needs exactly one model, not {}", models.len());
    }
    let models: Vec<Value> = models
        .iter()
        .map(|model| {
            let mut entry = json!({"model": request_name(model)});
            if let Some(checkpoint) = &args.checkpoint {
                entry["checkpoint"] = json!(checkpoint);
            }
            entry
        })
        .collect();
    let tasks: Vec<Value> = expand_tasks(env, offered, &args.tasks)?
        .into_iter()
        .map(|task| {
            let mut entry = json!({"taskId": task, "env": env, "episodes": args.episodes});
            if let Some(workers) = args.workers {
                entry["workers"] = json!(workers);
            }
            if let Some(seed) = args.seed {
                entry["seed"] = json!(seed);
            }
            entry
        })
        .collect();
    Ok(json!({"models": models, "tasks": tasks}))
}

/// The task ids `asked` names on an env offering `offered`: a scenario as
/// given, a group as each of its scenarios. An env without scenarios runs
/// one task named after it.
fn expand_tasks(
    env: &str,
    offered: &[(String, Vec<String>)],
    asked: &[String],
) -> Result<Vec<String>> {
    let display = shown(env);
    if offered.is_empty() {
        return Ok(match asked.is_empty() {
            true => vec![display.to_string()],
            false => asked.to_vec(),
        });
    }
    let listing = || {
        let groups: Vec<String> = offered
            .iter()
            .map(|(group, scenarios)| {
                let first = scenarios[..scenarios.len().min(4)].join(", ");
                match scenarios.len() {
                    0..=4 => format!("  {group}: {first}"),
                    all => format!("  {group}: {first}, ... ({all} in all)"),
                }
            })
            .collect();
        groups.join("\n")
    };
    if asked.is_empty() {
        bail!(
            "environment {display} marks no default task; pass --task with one of its groups \
             or scenarios:\n{}",
            listing()
        );
    }
    let mut tasks: Vec<String> = Vec::new();
    for task in asked {
        let bare = offered
            .iter()
            .flat_map(|(group, scenarios)| {
                scenarios.iter().filter(move |s| {
                    s.strip_prefix(group.as_str())
                        .and_then(|s| s.strip_prefix('/'))
                        == Some(task)
                })
            })
            .count();
        let scenario = bare == 1
            || offered
                .iter()
                .any(|(_, scenarios)| scenarios.contains(task));
        let found = match offered.iter().find(|(group, _)| group == task) {
            _ if scenario => vec![task.clone()],
            Some((_, scenarios)) => scenarios.clone(),
            None => bail!(
                "environment {display} has no single scenario or group {task:?}; it offers:\n{}",
                listing()
            ),
        };
        for task in found {
            if !tasks.contains(&task) {
                tasks.push(task);
            }
        }
    }
    Ok(tasks)
}

/// `all` when an image of the plan needs a GPU and Docker here has one.
fn default_gpus(plan: &Plan, stderr: &mut impl Write) -> Result<Option<String>> {
    let mut needs = plan
        .models
        .iter()
        .filter(|m| m.gpu)
        .map(|m| &m.model)
        .chain(plan.workloads.iter().filter(|w| w.env_gpu).map(|w| &w.env));
    let Some(name) = needs.next() else {
        return Ok(None);
    };
    let info = docker(&["info", "--format", "{{json .}}"]).unwrap_or_default();
    if !has_gpus(&serde_json::from_str(&info).unwrap_or_default()) {
        bail!("{name} needs a GPU (its package declares resourceClass gpu); pass --gpus all");
    }
    writeln!(
        stderr,
        "eval run: {} needs a GPU; running with --gpus all",
        shown(name)
    )?;
    Ok(Some("all".into()))
}

fn exit_code(exit: std::process::ExitStatus) -> Option<i32> {
    #[cfg(unix)]
    if let Some(signal) = std::os::unix::process::ExitStatusExt::signal(&exit) {
        return Some(128 + signal);
    }
    (!exit.success()).then(|| exit.code().unwrap_or(1))
}

fn read_verdicts(text: &str, exit: std::process::ExitStatus) -> Result<BTreeMap<String, Value>> {
    let mut verdicts = BTreeMap::new();
    let lines: Vec<&str> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    for (index, line) in lines.iter().enumerate() {
        let mut verdict: Value = match serde_json::from_str(line) {
            Ok(verdict) => verdict,
            Err(_) if !exit.success() && index + 1 == lines.len() => break,
            Err(err) => return Err(err).context("reading the runner's status"),
        };
        if let Some(id) = verdict
            .as_object_mut()
            .and_then(|v| v.remove("workload"))
            .and_then(|id| id.as_str().map(str::to_string))
        {
            verdicts.insert(id, verdict);
        }
    }
    Ok(verdicts)
}

fn changed_since(
    previous: &Value,
    request: &Value,
    plan: &Plan,
    ids: &BTreeMap<String, String>,
) -> Result<Option<&'static str>> {
    Ok(if previous["request"] != *request {
        Some("a run of another request")
    } else if previous["images"].is_null() {
        Some("a run that recorded no image ids, so its images cannot be verified")
    } else if previous["images"] != serde_json::to_value(ids)? {
        Some("a run of other images (one was rebuilt or retagged since)")
    } else if previous["plan"] != serde_json::to_value(plan)? {
        Some("a run of another plan")
    } else {
        None
    })
}

fn bundle_dir(out: &Path, workload: &Workload) -> PathBuf {
    out.join("workloads").join(&workload.id)
}

fn recorded(bundle: &Path, workload: &Workload) -> bool {
    let Ok(bundles) = read_bundles([bundle]) else {
        return false;
    };
    let [recorded] = bundles.as_slice() else {
        return false;
    };
    if recorded.episodes.len() as u64 != workload.episodes {
        return false;
    }
    let mut seeds: Vec<Option<i64>> = recorded.episodes.iter().map(|e| e.seed).collect();
    if seeds.iter().all(Option::is_none) {
        return true;
    }
    let mut want: Vec<Option<i64>> = workload.episode_seeds().into_iter().map(Some).collect();
    seeds.sort_unstable();
    want.sort_unstable();
    seeds == want
}

fn write_index(
    path: &Path,
    request: &Value,
    plan: &Plan,
    ids: &BTreeMap<String, String>,
    status: &BTreeMap<String, Value>,
) -> Result<()> {
    let workloads: Vec<Value> = plan
        .workloads
        .iter()
        .map(|w| {
            let mut entry = json!({"id": w.id, "bundle": format!("workloads/{}", w.id)});
            let state = status
                .get(&w.id)
                .cloned()
                .unwrap_or(json!({"status": "pending"}));
            for (key, value) in state.as_object().into_iter().flatten() {
                entry[key] = value.clone();
            }
            entry
        })
        .collect();
    let index = json!({
        "schema": INDEX_SCHEMA,
        "request": request,
        "plan": plan,
        "images": ids,
        "workloads": workloads,
    });
    let partial = path.with_extension("json.partial");
    std::fs::write(&partial, serde_json::to_vec_pretty(&index)?)?;
    std::fs::rename(&partial, path)?;
    Ok(())
}

fn run_workloads(
    args: &EvalRunArgs,
    gpus: Option<&str>,
    plan: &Plan,
    ids: &BTreeMap<String, String>,
    pending: &[&str],
) -> Result<(BTreeMap<String, Value>, std::process::ExitStatus)> {
    let status_path = args.out.join("status.jsonl");
    if status_path.exists() {
        std::fs::remove_file(&status_path)?;
    }
    let job = json!({
        "plan": plan,
        "images": ids,
        "seeds": route_seeds(plan),
        "pending": pending,
        "out": args.out,
        "gpus": gpus,
        "volumes": args.volumes,
        "maxEnvs": args.max_envs,
        "status": status_path,
    });
    let mut child = python_command()?
        .arg("-m")
        .arg(RUN_MODULE)
        .stdin(Stdio::piped())
        .spawn()
        .with_context(|| format!("running python -m {RUN_MODULE}"))?;
    child
        .stdin
        .take()
        .context("runner stdin")?
        .write_all(&serde_json::to_vec(&job)?)?;
    let exit = child.wait()?;
    let verdicts = match std::fs::read_to_string(&status_path) {
        Ok(text) => read_verdicts(&text, exit)?,
        Err(_) => BTreeMap::new(),
    };
    Ok((verdicts, exit))
}

/// The runtime walks seeds from the trial base, so a workload whose slot offset is not its trial
/// base runs its plan's seeds.
fn route_seeds(plan: &Plan) -> BTreeMap<&str, Vec<i64>> {
    plan.workloads
        .iter()
        .filter(|w| w.seeds.is_empty() && w.trial_index_base.unwrap_or(0) != w.seed_slot_offset)
        .map(|w| (w.id.as_str(), w.episode_seeds()))
        .collect()
}

/// What a request's model and env names run, resolved once each.
struct Resolver<'a> {
    tag: &'a str,
    labelled: Option<Vec<Labelled>>,
    images: Images,
    ids: BTreeMap<String, String>,
}

/// A local image whose package label names a catalog entry.
struct Labelled {
    image: String,
    name: String,
    id: String,
}

impl<'a> Resolver<'a> {
    fn new(tag: &'a str) -> Self {
        Self {
            tag,
            labelled: None,
            images: Images::default(),
            ids: BTreeMap::new(),
        }
    }

    fn all(
        mut self,
        request: &EvalRequest,
        stderr: &mut impl Write,
    ) -> Result<(Images, BTreeMap<String, String>)> {
        for model in &request.models {
            self.entry(false, &model.model, stderr)?;
        }
        for task in &request.tasks {
            self.entry(true, &task.env, stderr)?;
        }
        Ok((self.images, self.ids))
    }

    fn entry(&mut self, env: bool, name: &str, stderr: &mut impl Write) -> Result<&ImageEntry> {
        if !self.resolved(env).contains_key(name) {
            let image = self.pin(if env { "env" } else { "model" }, name, stderr)?;
            let id = &self.ids[&image];
            let config = docker_inspect(id)?;
            let entry = ImageEntry {
                package: package_label(&image, &config)?,
                describe: match env {
                    true => describe(&image, id, &config, stderr)?,
                    false => Value::Null,
                },
                image,
            };
            self.resolved(env).insert(name.to_string(), entry);
        }
        Ok(&self.resolved(env)[name])
    }

    fn resolved(&mut self, env: bool) -> &mut BTreeMap<String, ImageEntry> {
        match env {
            true => &mut self.images.envs,
            false => &mut self.images.models,
        }
    }

    fn pin(&mut self, kind: &str, name: &str, stderr: &mut impl Write) -> Result<String> {
        if self.labelled.is_none() && name.starts_with(CATALOG_PREFIX) {
            self.labelled = Some(labelled_images()?);
        }
        let labelled = self.labelled.as_deref().unwrap_or_default();
        let (image, how) = locate(name, self.tag, labelled, |image| image_id(image).is_some())?;
        let id = image_id(&image);
        let pulling = if id.is_none() { ", pulling" } else { "" };
        writeln!(
            stderr,
            "eval run: {kind} {} -> {image} ({how}{pulling})",
            shown(name)
        )?;
        let id = match id {
            Some(id) => id,
            None => {
                pull(&image)?;
                image_id(&image).with_context(|| format!("docker pull {image} left no image"))?
            }
        };
        self.ids.insert(image.clone(), id);
        Ok(image)
    }
}

/// The image a request name runs, and how it was found. A catalog name
/// (`prebuilt/<name>`) is the local image whose package label names it at
/// `tag`, else a local image of exactly `<name>`, else the registry's; any
/// other name is an image reference as given.
fn locate(
    name: &str,
    tag: &str,
    labelled: &[Labelled],
    exists: impl Fn(&str) -> bool,
) -> Result<(String, &'static str)> {
    let Some(path) = name.strip_prefix(CATALOG_PREFIX) else {
        return Ok((
            name.strip_prefix("docker://").unwrap_or(name).to_string(),
            "as given",
        ));
    };
    if path.contains('@') {
        return Ok((format!("{CATALOG_REGISTRY}/{name}"), "registry"));
    }
    let (repo, own_tag) = match path.rsplit_once(':') {
        Some((repo, tag)) => (repo, Some(tag)),
        None => (path, None),
    };
    let label = repo.replace('/', "-");
    let want = own_tag.unwrap_or(tag);
    let mut builds: Vec<&Labelled> = labelled
        .iter()
        .filter(|l| l.name == label && l.image.rsplit_once(':').is_some_and(|(_, t)| t == want))
        .collect();
    if builds
        .iter()
        .any(|l| !l.image.starts_with(CATALOG_REGISTRY))
    {
        builds.retain(|l| !l.image.starts_with(CATALOG_REGISTRY));
    }
    builds.sort_by(|a, b| a.image.cmp(&b.image));
    if builds.iter().any(|l| l.id != builds[0].id) {
        let images: Vec<&str> = builds.iter().map(|l| l.image.as_str()).collect();
        bail!(
            "several local images are {label}:{want} by their {PACKAGE_LABEL} label ({}); \
             name one as docker://IMAGE",
            images.join(", ")
        );
    }
    if let Some(build) = builds.first() {
        return Ok((build.image.clone(), "local build"));
    }
    if exists(path) {
        return Ok((path.to_string(), "local image"));
    }
    Ok((
        format!(
            "{CATALOG_REGISTRY}/prebuilt/{repo}:{}",
            own_tag.unwrap_or("latest")
        ),
        "registry",
    ))
}

fn labelled_images() -> Result<Vec<Labelled>> {
    let filter = format!("label={PACKAGE_LABEL}");
    let listed = docker(&[
        "image",
        "ls",
        "--filter",
        &filter,
        "--format",
        "{{.Repository}}:{{.Tag}}",
    ])?;
    let images: Vec<&str> = listed.lines().filter(|i| !i.contains("<none>")).collect();
    if images.is_empty() {
        return Ok(Vec::new());
    }
    let format = format!("{{{{.Id}}}} {{{{json (index .Config.Labels \"{PACKAGE_LABEL}\")}}}}");
    let mut inspect = vec!["image", "inspect", "--format", &format];
    inspect.extend(&images);
    let inspected = docker(&inspect)?;
    let mut labelled = Vec::new();
    for (image, line) in images.iter().zip(inspected.lines()) {
        let (id, label) = line.split_once(' ').unwrap_or_default();
        let package: Value = serde_json::from_str::<String>(label)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default();
        if let Some(name) = package["name"].as_str() {
            labelled.push(Labelled {
                image: (*image).to_string(),
                name: name.to_string(),
                id: id.to_string(),
            });
        }
    }
    Ok(labelled)
}

fn docker(args: &[&str]) -> Result<String> {
    let output = Command::new("docker")
        .args(args)
        .stdin(Stdio::null())
        .output()
        .context("running docker (is it installed?)")?;
    if !output.status.success() {
        bail!(
            "docker {} failed: {}",
            args[..2].join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn image_id(image: &str) -> Option<String> {
    docker(&["image", "inspect", "--format", "{{.Id}}", image])
        .ok()
        .map(|id| id.trim().to_string())
        .filter(|id| !id.is_empty())
}

fn pull(image: &str) -> Result<()> {
    let pulled = Command::new("docker")
        .args(["pull", image])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .status()
        .context("running docker pull")?;
    if !pulled.success() {
        bail!("docker pull {image} failed");
    }
    Ok(())
}

/// Whether Docker here can run `--gpus`: an `nvidia` runtime, or a CDI NVIDIA GPU.
fn has_gpus(info: &Value) -> bool {
    info["Runtimes"].get("nvidia").is_some()
        || info["DiscoveredDevices"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|d| {
                d["ID"]
                    .as_str()
                    .is_some_and(|id| id.starts_with("nvidia.com/gpu"))
            })
}

fn package_label(image: &str, config: &ImageConfig) -> Result<Value> {
    config
        .labels
        .get(PACKAGE_LABEL)
        .map_or(Ok(Value::Null), |raw| {
            serde_json::from_str(raw)
                .with_context(|| format!("{image}: {PACKAGE_LABEL} is not JSON"))
        })
}

fn describe(image: &str, id: &str, config: &ImageConfig, stderr: &mut impl Write) -> Result<Value> {
    let raw = match config.labels.get(DESCRIBE_LABEL) {
        Some(raw) => raw.clone(),
        None => {
            let args = describe_run_args(id, config, None).with_context(|| image.to_owned())?;
            writeln!(stderr, "eval run: describing {image}")?;
            run_describe(&args).with_context(|| image.to_owned())?
        }
    };
    serde_json::from_str(&raw)
        .with_context(|| format!("{image}: its describe envelope is not JSON"))
}

#[cfg(test)]
mod tests;
