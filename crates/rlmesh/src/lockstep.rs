#![allow(missing_docs)]

pub mod client;
pub mod error;
pub mod escape;
pub mod exchange;
pub mod map;
pub mod meta_json;
pub mod model;
pub mod pair;
pub mod part_roles;
pub mod part_space;
pub mod robot_env;
pub mod served;
pub mod session;
pub mod space_json;
mod stop;

pub mod adapters {
    pub use rlmesh_adapters::v1::{
        AdapterResolutionError, ENV_METADATA_KEY, EnvTags, JoinError, ModelSpec, ResolvedAdapter,
        join, resolve,
    };
}

pub use client::{Keep, LeafStep, LeafTick, LockstepClient, PlayAsks};
pub use error::{GymError, STOPPED_SERVING, WENT_AWAY};
pub use exchange::{DirectLink, LockstepHandler, LockstepLink, Request};
pub use map::{GymEnvInfo, GymMap};
pub use model::{
    ModelBinding, ModelConnection, ModelLink, ModelServerCounts, ModelServerProbe, ModelService,
    ServedModel, model_dials,
};
pub use pair::{EnvBinding, PairLink, bind_env};
pub use rlmesh_session::address::is_v2_address;
pub use served::{GymEnv, Reset, Served, Step};
pub use session::{
    ConnectOptions, LockstepAddress, ServeOptions, check, connect, local_run_session,
};
