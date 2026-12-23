mod action;
mod custom;
mod image;
mod state;
mod text;

use std::collections::{BTreeMap, BTreeSet};

use crate::advisory::Advisory;
use crate::binder::describe;
use crate::binder::path::{NodePath, PathSeg};
use crate::spec::StackPad;
use rlmesh_protocol::spec::projection::Projection;

pub use action::{ActionPlan, ActionSegment};

pub const OBS_ROOT_KEY: &str = "<obs>";

/// A source that does not start with a Dict key reads the whole observation.
pub fn envelope_key(source: &NodePath) -> String {
    match source.first() {
        Some(PathSeg::Key(key)) => key.clone(),
        _ => OBS_ROOT_KEY.to_owned(),
    }
}
pub use custom::CustomPlan;
pub use image::{CropPlan, ImagePlan};
pub use state::{PreviousAction, StatePiece, StatePlan};
pub use text::TextPlan;

#[derive(Debug, Clone, PartialEq)]
#[allow(
    clippy::large_enum_variant,
    reason = "one plan per model input, built once at resolve and read per step; \
              boxing the image arm would add an indirection to the hot path to save \
              a few hundred bytes that are allocated a handful of times per route"
)]
pub enum ObsPlan {
    Image(ImagePlan),
    State(StatePlan),
    Text(TextPlan),
    Custom(CustomPlan),
}

#[derive(Debug, Clone, PartialEq)]
pub struct StackedPlacement {
    pub placement: NodePath,
    pub key: String,
    pub depth: u32,
    pub plan_index: usize,
    pub offsets: Option<Vec<i32>>,
    /// Consecutive frames held to reach the oldest offset.
    pub span: u32,
    pub stack_pad: StackPad,
    pub frame_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryWindow {
    pub key: String,
    pub span: u32,
    /// `0` when the env's camera size is unknown.
    pub frame_bytes: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Binding {
    pub obs_plans: Vec<ObsPlan>,
    pub action_plan: ActionPlan,
    /// Computed from `obs_plans` by [`Binding::new`]: stale if those change.
    stacked: Vec<StackedPlacement>,
    previous: Vec<String>,
    resolve_advisories: Vec<Advisory>,
    quiet_advisories: Vec<Advisory>,
    projections: Vec<AppliedProjection>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppliedProjection {
    pub projection: Projection,
    pub target: String,
}

impl Binding {
    pub(crate) fn new(
        obs_plans: Vec<ObsPlan>,
        action_plan: ActionPlan,
        resolve_advisories: Vec<Advisory>,
        quiet_advisories: Vec<Advisory>,
    ) -> Self {
        let stacked = obs_plans
            .iter()
            .enumerate()
            .filter_map(|(plan_index, plan)| match plan {
                ObsPlan::Image(image) if image.stack > 1 => Some(StackedPlacement {
                    placement: image.placement.clone(),
                    key: image.placement.to_string(),
                    depth: image.stack,
                    plan_index,
                    offsets: image.offsets.clone(),
                    span: image
                        .offsets
                        .as_ref()
                        .and_then(|offsets| offsets.first())
                        .map_or(image.stack, |&oldest| (1 - oldest) as u32),
                    stack_pad: image.stack_pad,
                    frame_bytes: image.frame_bytes,
                }),
                _ => None,
            })
            .collect();
        let previous = obs_plans
            .iter()
            .filter_map(|plan| match plan {
                ObsPlan::State(state)
                    if state.pieces.iter().any(|piece| piece.previous.is_some()) =>
                {
                    Some(state.placement.to_string())
                }
                _ => None,
            })
            .collect();
        Self {
            obs_plans,
            action_plan,
            stacked,
            previous,
            resolve_advisories,
            quiet_advisories,
            projections: Vec::new(),
        }
    }

    pub(crate) fn with_projections(mut self, projections: Vec<AppliedProjection>) -> Self {
        self.projections = projections;
        self
    }

    pub fn projections(&self) -> &[AppliedProjection] {
        &self.projections
    }

    /// For people: the wording may change.
    pub fn describe(&self) -> String {
        let mut summary = describe::describe_binding(self);
        if !self.projections.is_empty() {
            summary.push_str("\nprojections:");
            for applied in &self.projections {
                summary.push_str(&format!("\n  {}: {}", applied.projection, applied.target));
            }
        }
        if !self.resolve_advisories.is_empty() {
            summary.push_str("\ndropped:");
            for note in &self.resolve_advisories {
                summary.push_str("\n  ");
                summary.push_str(&note.message);
            }
        }
        summary
    }

    pub fn advisories(&self) -> Vec<Advisory> {
        let mut all = self.resolve_advisories.clone();
        all.extend(self.projections.iter().map(|applied| {
            Advisory::caution(format!(
                "{} (allowed): {}",
                applied.projection, applied.target
            ))
        }));
        all.extend(self.quiet_advisories.iter().cloned());
        all.extend(describe::binding_advisories(self));
        all
    }

    /// Without the custom inputs, which read the raw observation.
    pub fn referenced_obs_keys(&self) -> BTreeSet<String> {
        let mut keys = BTreeSet::new();
        for plan in &self.obs_plans {
            match plan {
                ObsPlan::Image(image) => {
                    if image.zero_fill.is_none() {
                        keys.insert(envelope_key(&image.source));
                    }
                }
                ObsPlan::State(state) => {
                    for piece in &state.pieces {
                        if piece.fill.is_none() {
                            keys.insert(envelope_key(&piece.source));
                        }
                    }
                }
                ObsPlan::Text(text) => {
                    if let Some(source) = &text.source {
                        keys.insert(envelope_key(source));
                    }
                }
                ObsPlan::Custom(_) => {}
            }
        }
        keys
    }

    pub fn stacks(&self) -> BTreeMap<String, u32> {
        self.stacked
            .iter()
            .map(|entry| (entry.key.clone(), entry.depth))
            .collect()
    }

    /// A runtime that replays chunks must deliver every step to a route with any of these.
    pub fn history_keys(&self) -> Vec<String> {
        self.stacked
            .iter()
            .map(|entry| entry.key.clone())
            .chain(self.previous.iter().cloned())
            .collect()
    }

    /// `None` when a custom input reads the whole observation.
    pub fn sources(&self) -> Option<Vec<NodePath>> {
        let mut sources: Vec<NodePath> = Vec::new();
        let mut add = |source: &NodePath| {
            if !source.0.is_empty() && !sources.contains(source) {
                sources.push(source.clone());
            }
        };
        for plan in &self.obs_plans {
            match plan {
                ObsPlan::Image(image) => add(&image.source),
                ObsPlan::State(state) => state.pieces.iter().for_each(|piece| add(&piece.source)),
                ObsPlan::Text(text) => text.source.iter().for_each(&mut add),
                ObsPlan::Custom(_) => return None,
            }
        }
        Some(sources)
    }

    pub fn holds_history(&self) -> bool {
        !self.stacked.is_empty() || !self.previous.is_empty()
    }

    pub fn reads_previous_action(&self) -> bool {
        !self.previous.is_empty()
    }

    pub fn history_windows(&self) -> Vec<HistoryWindow> {
        self.stacked
            .iter()
            .map(|entry| HistoryWindow {
                key: entry.key.clone(),
                span: entry.span,
                frame_bytes: entry.frame_bytes,
            })
            .collect()
    }

    pub fn stacked_placements(&self) -> &[StackedPlacement] {
        &self.stacked
    }
}

#[cfg(test)]
mod tests;
