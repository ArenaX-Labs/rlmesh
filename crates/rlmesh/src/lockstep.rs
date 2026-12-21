//! Lockstep evaluation: a simulated env stepped by one driver, and the
//! Gymnasium compatibility path (existing Gym envs and v1 model servers run
//! unchanged on v2).
//!
//! - `pair`: a served env on the pair channel (one link, one handshake, sealed
//!   requests), and a run's own env in one process called directly.
//! - `exchange`: one `LockstepStep`, one `LockstepReply`; the links (a direct
//!   call, the pair channel, or a robot session's Zenoh query on `l/{robot}`)
//!   and, on the robot session, the env-side `Gate` (epoch, lease token and
//!   e-stop checked locally per step).
//! - `map`: a Gym env as a robot, leaf slabs to part slabs and back,
//!   bit-exact.
//! - `served`, `client`: a served env behind the exchange, and its driver.
//! - `session`: connecting a driver (the pair first, the robot session when a
//!   session host answers), and a robot on the session: attach, declare, arm
//!   and one lease grant. The robot session is an opt-in preview.
//! - `model`: a model served on a session (`m/{model}`) and the driver's
//!   link to it.
//! - `view`, `record`: the Gym view over a v2-native robot, and the tee
//!   into the recorder.
//! - `robot_env`, `part_roles`: a lockstep robot as the env a model runs,
//!   and the table of which part each v1 role lives on.
//! - [`adapters`]: the v1 adapter engine a v1 `ModelSpec` resolves through.

#![warn(missing_docs)]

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
pub mod record;
pub mod robot_env;
pub mod served;
pub mod session;
mod stop;
#[cfg(test)]
pub(crate) mod testing;
pub mod view;

/// The v1 adapter engine the compatibility path resolves `ModelSpec`s
/// with: the `rlmesh-adapters` resolver and its `join` lowering.
pub mod adapters {
    pub use rlmesh_adapters::v1::{
        AdapterResolutionError, ENV_METADATA_KEY, EnvTags, JoinError, ModelSpec, ResolvedAdapter,
        join, resolve,
    };
}

pub use client::{Keep, LeafStep, LeafTick, LockstepClient, PlayAsks};
pub use error::GymError;
pub use exchange::{DirectLink, Gate, Limited, LockstepHandler, LockstepLink, Request, ZenohLink};
pub use map::{GymEnvInfo, GymMap};
pub use model::{
    ModelBinding, ModelConnection, ModelLink, ModelServerCounts, ModelServerProbe, ModelService,
    ServedModel, model_dials,
};
pub use pair::{EnvBinding, PairLink, bind_env};
pub use rlmesh_session::address::is_v2_address;
pub use served::{GymEnv, Reset, Served, Step};
pub use session::{
    ConnectOptions, Declared, Driven, LockstepAddress, LockstepBinding, ModelTarget, ServeOptions,
    bind, check, connect, connect_driver, connect_model, connect_view, local_run_session,
    lockstep_robot_map,
};
pub use view::{Frame, GymView};
