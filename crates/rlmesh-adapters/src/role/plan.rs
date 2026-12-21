//! What a Gym binding does: the resolved, already-validated plan of every
//! model input and of the action vector.

mod action;
mod custom;
mod image;
mod state;
mod text;

use std::collections::{BTreeMap, BTreeSet};

use crate::advisory::Advisory;
use crate::role::describe;
use crate::role::path::{NodePath, PathSeg};
use crate::spec::StackPad;
use rlmesh_protocol::spec::projection::Projection;

pub use action::{ActionPlan, ActionSegment};

/// The reserved raw-obs envelope key for a root/empty or Tuple-rooted source —
/// the single top-level entry that holds the whole observation `Value`.
pub const OBS_ROOT_KEY: &str = "<obs>";

/// The top-level raw-obs envelope entry a `source` path lives under: the first
/// segment's key for a Dict-rooted source, else the reserved root key (an empty
/// or Tuple-rooted source whose whole `Value` is the single envelope entry).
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

/// Resolved instructions for one model input.
#[derive(Debug, Clone, PartialEq)]
#[allow(
    clippy::large_enum_variant,
    reason = "one plan per model input, built once at resolve and read per step; \
              boxing the image arm would add an indirection to the hot path to save \
              a few hundred bytes that are allocated a handful of times per route"
)]
pub enum ObsPlan {
    /// A camera input.
    Image(ImagePlan),
    /// A state vector.
    State(StatePlan),
    /// A text input.
    Text(TextPlan),
    /// A host-language hole.
    Custom(CustomPlan),
}

/// One frame-stacked placement, precomputed at resolve time.
///
/// `key` is `placement.to_string()`.
#[derive(Debug, Clone, PartialEq)]
pub struct StackedPlacement {
    /// Where the stacked tensor lands.
    pub placement: NodePath,
    /// `placement.to_string()`, the window's key.
    pub key: String,
    /// How many frames the stacked tensor carries (`offsets.len()`, else
    /// `stack`).
    pub depth: u32,
    /// Index of this input's plan in `obs_plans`, so the observe path can apply
    /// exactly the stacked images without re-walking (or scattering) the rest.
    pub plan_index: usize,
    /// The window's gather offsets, or `None` for a contiguous stack.
    pub offsets: Option<Vec<i32>>,
    /// Consecutive frames the window holds to reach its oldest offset:
    /// `1 - offsets[0]`, and `depth` for a contiguous stack.
    pub span: u32,
    /// What fills the window at the start of an episode.
    pub stack_pad: StackPad,
    /// Bytes of one processed frame, from the plan (`0` when unknown).
    pub frame_bytes: u64,
}

/// One frame window this adapter needs held per live episode: what a caller
/// sizes an admission-control budget from before a route ever runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryWindow {
    /// The canonical placement string the window is keyed by.
    pub key: String,
    /// Consecutive frames held (`1 - offsets[0]`, or the stack depth).
    pub span: u32,
    /// Bytes of one processed frame (`0` when the env's resolution was not
    /// derivable, so a budget cannot be computed from it).
    pub frame_bytes: u64,
}

/// A model bound to a Gym env by role: build one with [`resolve`](crate::v1::resolve).
#[derive(Debug, Clone, PartialEq)]
pub struct Binding {
    /// One plan per model input leaf, in tree order.
    pub obs_plans: Vec<ObsPlan>,
    /// The action vector's plan.
    pub action_plan: ActionPlan,
    /// Derived from `obs_plans` by [`Binding::new`]; stale if `obs_plans` is mutated afterward.
    stacked: Vec<StackedPlacement>,
    previous: Vec<String>,
    resolve_advisories: Vec<Advisory>,
    quiet_advisories: Vec<Advisory>,
    projections: Vec<AppliedProjection>,
}

/// A named projection a resolve applied, and what it applied to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppliedProjection {
    /// The projection.
    pub projection: Projection,
    /// What it discarded or fabricated, for describe and the run record.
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

    /// The named projections the resolve applied (empty for a lossless one).
    pub fn projections(&self) -> &[AppliedProjection] {
        &self.projections
    }

    /// Human-readable summary of the resolved transformations, ending with a `dropped:` section for
    /// any env modality this core ignored.
    ///
    /// The wording is not a stable cross-language contract.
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

    /// Per-env data-loss and fabrication notes (a zero-filled camera, an aspect crop or letterbox, a
    /// dropped modality): the warning subset of [`describe`](Self::describe).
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

    /// The observation keys this adapter reads, so a caller can decode only those leaves. Custom
    /// inputs are excluded: they resolve against the raw host observation.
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

    /// Frame-stack depths the model wants, keyed by canonical placement string; only depths above 1 appear.
    pub fn stacks(&self) -> BTreeMap<String, u32> {
        self.stacked
            .iter()
            .map(|entry| (entry.key.clone(), entry.depth))
            .collect()
    }

    /// Canonical placement strings of the inputs that hold per-episode history: a frame window
    /// (`stack > 1`) or a previous-action part.
    ///
    /// Empty means a step that predicts nothing has no state to advance. A runtime that
    /// replays chunks must deliver every step to a route with any of these.
    pub fn history_keys(&self) -> Vec<String> {
        self.stacked
            .iter()
            .map(|entry| entry.key.clone())
            .chain(self.previous.iter().cloned())
            .collect()
    }

    /// The raw-observation paths the plans read, each once, in plan order: `None` when a
    /// custom input reads the whole observation. A filled image, state piece or text reads
    /// nothing.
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

    /// Whether any input holds per-episode history (see
    /// [`history_keys`](Self::history_keys)), without allocating the list.
    pub fn holds_history(&self) -> bool {
        !self.stacked.is_empty() || !self.previous.is_empty()
    }

    /// Whether any state input reads the model's own previous action, so the
    /// stateful seam has to record every executed action under its step.
    pub fn reads_previous_action(&self) -> bool {
        !self.previous.is_empty()
    }

    /// The frame windows this adapter holds per live episode, for an
    /// admission-control budget: `num_envs x sum(span x frame_bytes)`.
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

    /// The precomputed frame-stacked placements.
    pub fn stacked_placements(&self) -> &[StackedPlacement] {
        &self.stacked
    }
}

#[cfg(test)]
mod tests;
