//! A wall-clock run's cadence, and the controller spec it binds the robot's parts with: every
//! part the model reads, by its exact path, at its latest sample, and every commanded part on
//! one action grid.

use std::collections::BTreeSet;
use std::time::Duration;

use rlmesh_session::spec::{ControllerSpec, RunOptions};
use rlmesh_session::wire::path::is_identifier;
use rlmesh_session::wire::{FieldSpec, PartSpec, ParticipantId};
use serde_json::{Map, Value as Json, json};

use crate::clock::Wall;
use crate::{Error, Result};

/// How a wall-clock run paces its model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cadence {
    /// The action grid's rate: ticks per second.
    pub(crate) tick_hz: f64,
    /// Whether the clock gave the rate, rather than the spec.
    pub(crate) tick_hz_given: bool,
    /// Ticks between starts.
    pub(crate) replan_every: u32,
    /// Actions in each chunk the run sends.
    pub(crate) chunk: u32,
}

impl Cadence {
    /// Starts per second.
    pub(crate) fn replan_hz(&self) -> f64 {
        self.tick_hz / f64::from(self.replan_every)
    }
}

/// The action grid's rate, and what to say of it: the clock's `tick_hz`, else the rate the
/// spec's `timing` says the model was trained at. Two that differ are refused unless `change`
/// allows it. A robot's own rate is not the model's.
pub(crate) fn tick_rate(
    wall: &Wall,
    timing: Option<f64>,
    change: bool,
    robot: &str,
    commanded: &[&PartSpec],
) -> Result<(f64, Option<String>)> {
    if let Some(hz) = wall.tick_hz_given() {
        if !(hz.is_finite() && hz > 0.0) {
            return Err(Error::invalid_argument(format!(
                "tick_hz {hz} is not a positive number of ticks per second"
            )));
        }
        let Some(own) = timing.filter(|own| *own != hz) else {
            return Ok((hz, None));
        };
        let times = super::finished::shown(hz / own);
        let said = format!(
            "the clock's tick_hz is {hz} and the spec's timing says the model gives {own} actions \
             a second, so the robot goes through its actions {times} times as fast as it was \
             trained to"
        );
        return match change {
            true => Ok((hz, Some(said))),
            false => Err(Error::invalid_argument(format!(
                "{said}. Leave tick_hz out of the clock, or, to run it at that speed on purpose, \
                 add \"change_rate\" to the spec's allow"
            ))),
        };
    }
    if let Some(hz) = timing {
        return Ok((hz, None));
    }
    let parts: Vec<String> = commanded
        .iter()
        .map(|p| format!("{} at {} Hz", p.path, p.control_hz))
        .collect();
    Err(Error::invalid_argument(format!(
        "nothing says how many actions a second this model gives. Set the clock's tick_hz, or \
         tick_hz in the spec's timing, to the rate the model was trained to act at. Robot {robot} \
         takes commands for {}: that is the robot's rate, and a model run at another rate than its \
         own moves the robot too fast or too slowly",
        parts.join(", ")
    )))
}

/// The names a run gives its inputs and actions: each part's path with `/` as `_`, else
/// `prefix` and its place.
fn entry_names(prefix: &str, paths: &[&str]) -> Vec<String> {
    let mut taken = BTreeSet::new();
    paths
        .iter()
        .enumerate()
        .map(|(i, path)| {
            let joined = path.replace('/', "_");
            let name = if is_identifier(&joined, 32) && !taken.contains(&joined) {
                joined
            } else {
                format!("{prefix}{i}")
            };
            taken.insert(name.clone());
            name
        })
        .collect()
}

/// The field schema a custom kind (`ns/name`) binds with: `{name: [dtype, shape]}`.
fn schema(fields: &[FieldSpec]) -> Json {
    let fields = fields
        .iter()
        .map(|f| (f.name.clone(), json!([f.dtype.name(), f.shape])));
    Json::Object(fields.collect())
}

/// Where an observed entry's value comes from: a controller input, which reads a part of
/// these fields.
pub(crate) struct Source {
    pub(crate) entry: String,
    pub(crate) input: String,
    pub(crate) fields: Vec<FieldSpec>,
}

/// A wall-clock run's controller spec and bind options, each observed entry's source, and the
/// name of each commanded part's action, in the parts' order.
pub(crate) struct Controlled {
    pub(crate) spec: ControllerSpec,
    pub(crate) options: RunOptions,
    pub(crate) entries: Vec<Source>,
    pub(crate) actions: Vec<String>,
}

/// The controller spec that reads `read` (each part by its contract entry) at its latest
/// sample, no older than `max_age`, and commands `commanded` on `cadence`'s grid.
pub(crate) fn controlled(
    name: &str,
    robot: &ParticipantId,
    read: &[(&str, &PartSpec)],
    commanded: &[&PartSpec],
    cadence: &Cadence,
    max_age: Option<Duration>,
) -> Result<Controlled> {
    let refused = |why: String| Error::invalid_argument(format!("robot {robot}: {why}"));
    let mut options = RunOptions::named(name)
        .robot(robot.as_str())
        .map_err(refused)?;
    let read_paths: Vec<&str> = read.iter().map(|(_, p)| p.path.as_str()).collect();
    let driven_paths: Vec<&str> = commanded.iter().map(|p| p.path.as_str()).collect();
    let in_names = entry_names("input", &read_paths);
    let actions = entry_names("action", &driven_paths);
    let mut inputs = Map::new();
    let mut entries = Vec::with_capacity(read.len());
    for (name, (observed, part)) in in_names.into_iter().zip(read) {
        let mut entry = json!({"kind": part.kind});
        if part.kind.contains('/') {
            entry["fields"] = schema(&part.fields);
        }
        // Taxels have no unit to convert to, so the model's own function reads the part's.
        if part.kind == "tactile" {
            let units = part.fields.iter().map(|f| (f.name.clone(), json!(f.unit)));
            entry["units"] = Json::Object(units.collect());
        }
        if let Some(age) = max_age {
            entry["max_age_ms"] = json!(age.as_secs_f64() * 1000.0);
        }
        inputs.insert(name.clone(), entry);
        options.at.insert(name.clone(), part.path.clone());
        entries.push(Source {
            entry: (*observed).to_string(),
            input: name,
            fields: part.fields.clone(),
        });
    }
    let mut outputs = Map::new();
    for (name, part) in actions.iter().zip(commanded) {
        let Some(command) = &part.command else {
            continue;
        };
        let mut entry = json!({
            "kind": part.kind,
            "command": command.mode,
            "hz": cadence.tick_hz,
            "chunk": cadence.chunk,
        });
        if part.kind.contains('/') {
            entry["fields"] = schema(&command.fields);
        }
        if let Some(rotation) = command.fields.iter().find(|f| !f.rotation.is_empty()) {
            entry["rotation"] = json!(rotation.rotation);
        }
        outputs.insert(name.clone(), entry);
        options.at.insert(name.clone(), part.path.clone());
    }
    // The model meets every value in SI, whatever unit the part declares it in.
    let text = json!({"hz": cadence.replan_hz(), "inputs": inputs, "actions": outputs,
                      "allow": ["units"]});
    Ok(Controlled {
        spec: ControllerSpec::parse(&text.to_string()).map_err(refused)?,
        options,
        entries,
        actions,
    })
}
