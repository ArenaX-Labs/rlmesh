use crate::prelude::*;

use core::time::Duration;

use crate::spec::view::Place;
use crate::wire::part::PartSpec;
use crate::wire::{ActionGrid, ChannelId, Fingerprint, ParticipantId, StreamContract};
use serde_json::{Value, json};

use crate::spec::canonical;
use crate::spec::controller::ChunkStart;
use crate::spec::plan::{Delivery, Plan};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dir {
    In,
    Out,
}

impl Dir {
    pub(super) fn word(self) -> &'static str {
        match self {
            Self::In => "input",
            Self::Out => "action",
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Self::In => "in",
            Self::Out => "out",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Status {
    Bound,
    Override,
    Blank,
    Dropped,
}

impl Status {
    pub fn name(self) -> &'static str {
        match self {
            Self::Bound => "bound",
            Self::Override => "override",
            Self::Blank => "blank",
            Self::Dropped => "dropped",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct InputRow {
    pub entry: String,
    pub kind: String,
    /// `None`: blank.
    pub part: Option<PartSpec>,
    pub channel: Option<ChannelId>,
    pub applied: bool,
    pub status: Status,
    pub plan: Plan,
    pub delivers: Delivery,
    pub history: u32,
    pub source_hz: f64,
    pub max_age: Option<Duration>,
    pub max_age_explicit: bool,
    pub required: bool,
    pub hold: bool,
    pub warmup: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ActionRow {
    pub entry: String,
    pub kind: String,
    /// `None`: dropped.
    pub part: Option<PartSpec>,
    pub status: Status,
    pub plan: Plan,
    pub delivers: Delivery,
    /// The replan rate unless `grid_declared`.
    pub grid_hz: f64,
    pub grid_declared: bool,
    pub dt: Duration,
    pub chunk: u32,
    /// `min(chunk × dt, ttl)`.
    pub valid: Duration,
    pub t0: ChunkStart,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Binding {
    pub controller: String,
    /// `scene` when it bound against the view.
    pub robot: ParticipantId,
    /// Empty: one robot.
    pub places: Vec<Place>,
    pub under: Option<String>,
    pub captures: Vec<(String, String)>,
    pub replan_hz: f64,
    pub inputs: Vec<InputRow>,
    pub actions: Vec<ActionRow>,
    pub contracts: Vec<StreamContract>,
    pub warnings: Vec<String>,
    pub fingerprint: Fingerprint,
}

impl Binding {
    pub fn channels(&self) -> Vec<ChannelId> {
        self.actions
            .iter()
            .filter_map(|a| a.part.as_ref().map(|p| p.channel))
            .collect()
    }

    pub fn grids(&self) -> Vec<ActionGrid> {
        self.actions
            .iter()
            .filter_map(|a| {
                a.part.as_ref().map(|p| ActionGrid {
                    channel: p.channel,
                    dt: a.dt,
                    chunk: a.chunk,
                })
            })
            .collect()
    }

    pub fn input(&self, entry: &str) -> Option<&InputRow> {
        self.inputs.iter().find(|r| r.entry == entry)
    }

    pub fn action(&self, entry: &str) -> Option<&ActionRow> {
        self.actions.iter().find(|r| r.entry == entry)
    }

    /// What `DeclareBinding` carries and the fingerprint is taken over.
    pub fn table_json(&self) -> Value {
        table_value(self)
    }

    pub fn table_text(&self) -> String {
        canonical::to_string(&self.table_json())
    }
}

fn table_value(b: &Binding) -> Value {
    let robot = |row: &mut Value, part: &Option<PartSpec>| {
        if !b.places.is_empty() {
            row["robot"] = json!(part.as_ref().map(|p| p.owner.as_str()));
        }
    };
    let inputs: Vec<Value> = b
        .inputs
        .iter()
        .map(|r| {
            let mut row = json!({
                "entry": r.entry,
                "kind": r.kind,
                "part": r.part.as_ref().map(|p| p.path.to_string()),
                "channel": r.channel.map(|c| c.0),
                "source": if r.applied { "applied" } else { "published" },
                "status": r.status.name(),
                "plan": r.plan.steps.iter().map(ToString::to_string).collect::<Vec<_>>(),
                "notes": r.plan.notes,
                "delivers": r.delivers.to_string(),
                "history": r.history,
                "max_age_ms": r.max_age.map(|d| d.as_secs_f64() * 1e3),
                "max_age_explicit": r.max_age_explicit,
                "required": r.required,
                "hold": r.hold,
                "warmup": r.warmup,
            });
            robot(&mut row, &r.part);
            row
        })
        .collect();
    let actions: Vec<Value> = b
        .actions
        .iter()
        .map(|r| {
            let mut row = json!({
                "entry": r.entry,
                "kind": r.kind,
                "part": r.part.as_ref().map(|p| p.path.to_string()),
                "channel": r.part.as_ref().map(|p| p.channel.0),
                "status": r.status.name(),
                "plan": r.plan.steps.iter().map(ToString::to_string).collect::<Vec<_>>(),
                "delivers": r.delivers.to_string(),
                "dt_ns": u64::try_from(r.dt.as_nanos()).unwrap_or(u64::MAX),
                "chunk": r.chunk,
                "valid_ns": u64::try_from(r.valid.as_nanos()).unwrap_or(u64::MAX),
                "t0": match r.t0 { ChunkStart::Snapshot => "snapshot", ChunkStart::Send => "send" },
            });
            robot(&mut row, &r.part);
            row
        })
        .collect();
    json!({
        "controller": b.controller,
        "robot": b.robot.as_str(),
        "under": b.under,
        "captures": b.captures.iter().map(|(k, v)| (k.clone(), Value::String(v.clone()))).collect::<serde_json::Map<_, _>>(),
        "replan_hz": b.replan_hz,
        "inputs": inputs,
        "actions": actions,
    })
}
