//! Model authoring and serving: the [`Policy`] trait, the concrete
//! [`Model`] handle, the per-episode context, and the engine plumbing the
//! bindings drive (re-exported through `binding`).

pub(crate) mod bind;
pub(crate) mod bridge;
mod context;
pub(crate) mod engine;
pub(crate) mod facade;
pub(crate) mod handler;
pub(crate) mod local;
mod policy;
pub(crate) mod predict_fn;
pub(crate) mod random;
pub(crate) mod remote;
pub(crate) mod stages;
pub(crate) mod types;
pub(crate) mod worker;

pub use context::{BatchPredictContext, EpisodeState, PredictContext};
pub(crate) use facade::check_native_chunk;
pub use facade::{DynPolicy, Model, ModelOptions, ModelServeOptions, PolicyDecl};
pub(crate) use facade::{construct, run_local};
pub use policy::{
    Corners, LoadKey, NO_ADAPTER, Policy, Preprocess, SpecArg, WithContext, with_context,
};
pub use remote::{RemoteModel, RemoteModelOptions};
pub use types::predict_seed;

#[allow(unused_imports)]
pub(crate) use engine::AdaptedModelHandler;
#[allow(unused_imports)]
pub(crate) use handler::{
    HeldState, HistoryNeeds, ModelHandler, ModelPreprocess, ModelResetOptions, ModelRouteSetup,
    PredictFrames, PreprocessedBatch, ResolveOptions, RouteNeeds,
};
#[allow(unused_imports)]
pub(crate) use predict_fn::{PredictFn, RouteConfig, RouteResolver};
#[allow(unused_imports)]
pub(crate) use types::{EpisodeInfo, HistoryFrame, ModelObservation, ModelRouteContext};
#[allow(unused_imports)]
pub(crate) use worker::{ModelWorker, RunLocalOptions};

#[cfg(test)]
mod tests;
