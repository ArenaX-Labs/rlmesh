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

#[cfg(test)]
mod tests;
