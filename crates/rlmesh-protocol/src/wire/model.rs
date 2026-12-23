//! A predict carries any number of routes' rows, so one caller's envs can share one forward pass;
//! each group gets its own outcome.

#[allow(unused_imports)]
use crate::prelude::*;

use bytes::Bytes;

/// One buffer per leaf of the route's space, rows row-major; the row count travels beside them.
pub type Leaves = Vec<Bytes>;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelEpisode {
    pub id: String,
    pub seed: Option<i64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelResolve {
    pub route: String,
    /// JSON: spaces, metadata and tags.
    pub contract_json: String,
    /// The actions of each chunk the driver needs: those it executes before it asks for the next,
    /// and those a latency drops before them.
    pub replan_every: u32,
    /// The driver sends the steps it replayed as history.
    pub delivers_history: bool,
    pub reads_advisories: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelResolved {
    pub native_chunk: Option<u32>,
    /// The keys of the frame windows the route keeps, and whether rows may be pruned to them.
    pub history: Option<(Vec<String>, bool)>,
    /// The model adds options to the resets that start its episodes: the driver asks before each.
    pub reset_options: bool,
    /// `(severity, message)`, only when the driver reads them.
    pub advisories: Vec<(String, String)>,
}

/// Executed from a chunk without predicting.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelHistoryRow {
    pub observation: Leaves,
    pub episodes: Vec<ModelEpisode>,
    pub step: i64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelGroup {
    pub route: String,
    pub episodes: Vec<ModelEpisode>,
    pub observation: Leaves,
    /// Replayed steps since the last predict, oldest first.
    pub history: Vec<ModelHistoryRow>,
    pub step: Option<i64>,
    /// Rows whose last chunk the driver cut short: the model drops the actions it recorded for the
    /// row's episode from there.
    pub starts: Vec<ModelChunkStart>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelChunkStart {
    pub row: u32,
    /// The step the row's next chunk starts executing at.
    pub step: i64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelFault {
    /// `INTERNAL`, `INVALID_REQUEST` or `UNSUPPORTED`.
    pub code: String,
    pub message: String,
    /// Whether the episode may go on.
    pub recoverable: bool,
}

/// Frame 0 (this step) and the chunk's replay frames, each one row per episode.
pub type ModelOutcome = Result<Vec<Leaves>, ModelFault>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelRequest {
    Resolve(ModelResolve),
    Predict(Vec<ModelGroup>),
    Reset {
        route: String,
        /// Empty: all of the route's.
        episode_ids: Vec<String>,
    },
    Release {
        route: String,
    },
    Describe,
    /// What the model adds to the reset that starts `episode`.
    ResetOptions {
        route: String,
        episode: ModelEpisode,
        trial_index: Option<u64>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelReply {
    Resolved(ModelResolved),
    Predicted(Vec<ModelOutcome>),
    Done,
    /// JSON, empty when the model has none.
    Described(String),
    /// A JSON object, empty when the model adds none.
    Options(String),
    Fault(ModelFault),
}
