//! A wall-clock run's cadence, and the controller spec it binds the robot's parts with: every
//! part the model reads, by its exact path, at its latest sample, and every commanded part on
//! one action grid.

use std::collections::BTreeSet;
use std::time::Duration;

use rlmesh_session::spec::{ControllerSpec, RunOptions};
use rlmesh_session::wire::path::is_identifier;
use rlmesh_session::wire::{FieldSpec, PartPath, PartSpec, ParticipantId};
use serde_json::{Map, Value as Json, json};

use crate::clock::{Span, Wall};
use crate::{Error, Result};

/// How a wall-clock run paces its model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cadence {
    /// The action grid's rate: ticks per second.
    pub(crate) tick_hz: f64,
    /// Whether the clock gave the rate rather than the commanded parts.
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

    /// The time between starts.
    pub(crate) fn replan_period(&self) -> Duration {
        Duration::from_secs_f64(1.0 / self.replan_hz())
    }
}

/// The action grid's rate: the clock's `tick_hz`, else the control rate every commanded part
/// shares.
pub(crate) fn tick_rate(wall: &Wall, robot: &str, commanded: &[&PartSpec]) -> Result<(f64, bool)> {
    if let Some(hz) = wall.tick_hz_given() {
        if !(hz.is_finite() && hz > 0.0) {
            return Err(Error::invalid_argument(format!(
                "tick_hz {hz} is not a positive number of ticks per second"
            )));
        }
        return Ok((hz, true));
    }
    let rates: BTreeSet<u64> = commanded.iter().map(|p| p.control_hz.to_bits()).collect();
    match rates.iter().copied().collect::<Vec<_>>().as_slice() {
        [one] if f64::from_bits(*one) > 0.0 => Ok((f64::from_bits(*one), false)),
        _ => {
            let parts: Vec<String> = commanded
                .iter()
                .map(|p| format!("{} at {} Hz", p.path, p.control_hz))
                .collect();
            Err(Error::invalid_argument(format!(
                "robot {robot}'s parts this model drives take commands at different rates ({}), and a \
                 model's chunk has one: set the clock's tick_hz to the rate of the model's \
                 actions",
                parts.join(", ")
            )))
        }
    }
}

/// `span` in ticks at `tick_hz`: refused unless it is a whole, positive number of them.
pub(crate) fn ticks(span: Span, tick_hz: f64) -> Result<u32> {
    let ticks = match span {
        Span::Ticks(ticks) => ticks,
        Span::Time(time) => {
            let exact = time.as_secs_f64() * tick_hz;
            let whole = exact.round();
            if (exact - whole).abs() > 1e-6 || whole < 1.0 || whole > f64::from(u32::MAX) {
                return Err(Error::invalid_argument(format!(
                    "replan_every {span} is {exact} ticks at {tick_hz} Hz: give a whole number \
                     of ticks, or a time that is one"
                )));
            }
            whole as u32
        }
    };
    if ticks == 0 {
        return Err(Error::invalid_argument(
            "replan_every 0: a wall-clock run starts a chunk every 1 tick or more",
        ));
    }
    Ok(ticks)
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

/// A wall-clock run's controller spec and bind options, and each input's and action's name
/// beside the contract entry it stands for.
pub(crate) struct Controlled {
    pub(crate) spec: ControllerSpec,
    pub(crate) options: RunOptions,
    pub(crate) inputs: Vec<(String, String)>,
    pub(crate) actions: Vec<(String, String)>,
}

/// The controller spec that reads `read` (each part by its contract entry) at its latest
/// sample, no older than `max_age`, and commands `commanded` on `cadence`'s grid.
pub(crate) fn controlled(
    name: &str,
    robot: &ParticipantId,
    read: &[(&str, &PartSpec)],
    commanded: &[(&str, &PartSpec)],
    cadence: &Cadence,
    max_age: Option<Duration>,
) -> Result<Controlled> {
    let refused = |why: String| Error::invalid_argument(format!("robot {robot}: {why}"));
    let mut options = RunOptions::named(name)
        .robot(robot.as_str())
        .map_err(refused)?;
    let in_names = entry_names(
        "input",
        &read
            .iter()
            .map(|(_, p)| p.path.as_str())
            .collect::<Vec<_>>(),
    );
    let out_names = entry_names(
        "action",
        &commanded
            .iter()
            .map(|(_, p)| p.path.as_str())
            .collect::<Vec<_>>(),
    );
    let mut inputs = Map::new();
    for (name, (_, part)) in in_names.iter().zip(read) {
        let mut entry = json!({"kind": part.kind});
        if part.kind.contains('/') {
            entry["fields"] = schema(&part.fields);
        }
        if let Some(age) = max_age {
            entry["max_age_ms"] = json!(age.as_secs_f64() * 1000.0);
        }
        inputs.insert(name.clone(), entry);
        options.at.insert(name.clone(), part.path.clone());
    }
    let mut actions = Map::new();
    for (name, (_, part)) in out_names.iter().zip(commanded) {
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
        actions.insert(name.clone(), entry);
        let path: PartPath = part.path.clone();
        options.at.insert(name.clone(), path);
    }
    let text = Json::Object(Map::from_iter([
        ("hz".to_string(), json!(cadence.replan_hz())),
        ("inputs".to_string(), Json::Object(inputs)),
        ("actions".to_string(), Json::Object(actions)),
    ]))
    .to_string();
    let spec = ControllerSpec::parse(&text).map_err(refused)?;
    Ok(Controlled {
        spec,
        options,
        inputs: in_names
            .into_iter()
            .zip(read.iter().map(|(entry, _)| (*entry).to_string()))
            .collect(),
        actions: out_names
            .into_iter()
            .zip(commanded.iter().map(|(entry, _)| (*entry).to_string()))
            .collect(),
    })
}
