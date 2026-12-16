//! Rust SDK for RLMesh model-environment evaluation workflows.
//!
//! RLMesh connects a model to an environment over a session: participant
//! addresses such as `:0/env`. This crate is the Rust facade
//! over the transport, wire, and runtime crates. RLMesh uses
//! the same nouns and constructs in every language, following each
//! language's conventions. Use this crate to serve or drive environments
//! and models from Rust.
//!
//! # The two roles
//!
//! - **Serve an environment.** Implement [`Env`] (or [`VectorEnv`]) in
//!   Gymnasium shape and host it with [`EnvServer`], or implement
//!   [`EnvFactory`] and call [`EnvFactoryExt::serve`].
//!
//! - **Serve a model.** Implement [`Policy`] (or write a predict closure),
//!   build a [`Model`] from it, and host it with [`Model::serve`].
//!
//! - **Run a model against an env.** [`Model::run`] (or [`run`]) drives
//!   episodes on the native loop and returns a [`RunResult`]; [`RunHooks`]
//!   observe it. `Model::bind` binds it to
//!   one env to step by hand.
//!
//! Use [`RemoteEnv`] when you want to step an environment server directly.
//!
//! # Options structs
//!
//! Optional arguments use options structs with documented defaults
//! ([`EnvServerOptions`], [`ServeOptions`], [`EnvFactoryServeOptions`]).
//! Build them with `..Default::default()`: by project policy appending an
//! options field is a minor change, and a full struct literal without `..`
//! is unsupported.
//!
//! # Features
//!
//! - `viewer` (default): the live terminal/HTTP [`viewer`] behind [`View`].
//!   Without it a run's `view` warns and shows nothing.
//!
//! # Errors
//!
//! Fallible operations return [`Result`], an alias for `Result<T, Error>`.
//! Each [`Error`] variant identifies an error class:
//! [`Error::class`] reports the exact class as an [`ErrorClass`], whose
//! [`ErrorClass::is_subclass_of`] tests class inheritance. `Display`
//! formats the error message. The two domain failures are
//! [`Error::Environment`] (carrying an [`ErrorCode`]) and [`Error::Model`]
//! (a failure your [`Policy`] raised, carrying a [`ModelErrorCode`]). Both
//! carry an `is_recoverable` flag surfaced by [`Error::is_recoverable`],
//! which is false for every other variant.
//!
//! # Logging
//!
//! The crate logs through `tracing` and installs no subscriber. If you
//! install one, cap the target `zenoh::api::session` (and
//! `zenoh::api::scouting`) at `INFO` whatever level you ask for: Zenoh logs
//! its whole config there at `DEBUG` when a session opens, and that config
//! holds, in plain text, the link password a session's key derives, so
//! whoever reads the log could link to the host. A global filter does it
//! (a target directive alone does not: a span directive enables events of
//! any target inside it):
//!
//! ```no_run
//! use tracing_subscriber::prelude::*;
//!
//! let capped = ["zenoh::api::session", "zenoh::api::scouting"];
//! tracing_subscriber::registry()
//!     .with(tracing_subscriber::filter::filter_fn(move |meta| {
//!         *meta.level() <= tracing::Level::INFO
//!             || !capped.iter().any(|t| meta.target().starts_with(t))
//!     }))
//!     .with(tracing_subscriber::fmt::layer())
//!     .init();
//! ```
//!
//! # Example: serve an environment
//!
//! ```no_run
//! use rlmesh::prelude::*;
//! use rlmesh::spaces::{self, BoxOptions, Discrete, DiscreteOptions};
//! use rlmesh::{EnvServer, EnvServerOptions};
//!
//! struct Cartpole {
//!     observation_space: Space,
//!     action_space: Space,
//! }
//!
//! impl Env for Cartpole {
//!     fn observation_space(&self) -> Space { self.observation_space.clone() }
//!     fn action_space(&self) -> Space { self.action_space.clone() }
//!     fn reset(&mut self, _seed: Option<i64>, _options: Option<&InfoDict>)
//!         -> rlmesh::Result<(Value, InfoDict)>
//!     {
//!         Ok((self.observation_space.sample()?, InfoDict::new()))
//!     }
//!     fn step(&mut self, _action: Option<Value>)
//!         -> rlmesh::Result<(Value, f64, bool, bool, InfoDict)>
//!     {
//!         Ok((self.observation_space.sample()?, 1.0, false, false, InfoDict::new()))
//!     }
//! }
//!
//! # fn run() -> rlmesh::Result<()> {
//! let env = Cartpole {
//!     observation_space: spaces::Box::new(-1.0, 1.0, [4], BoxOptions::default())?.into(),
//!     action_space: Discrete::new(2, DiscreteOptions::default())?.into(),
//! };
//! let server = EnvServer::new(
//!     env,
//!     EnvServerOptions { address: Some(":0/env".into()), ..Default::default() },
//! )?;
//! println!("listening on {}", server.address());
//! server.serve()
//! # }
//! ```
//!
//! # Example: serve a model
//!
//! ```no_run
//! use rlmesh::prelude::*;
//! use rlmesh::{Model, ModelOptions, ModelServeOptions};
//!
//! /// Counts its predicts per episode in the episode's state.
//! #[derive(Default)]
//! struct Counter;
//!
//! impl Policy for Counter {
//!     const CONTEXT: Corners = Corners::PREDICT;
//!
//!     fn predict_with_context(&mut self, _observation: Value, context: &mut PredictContext<'_>)
//!         -> rlmesh::Result<Value>
//!     {
//!         *context.state.get_or_insert_with("predicts", || 0u64)? += 1;
//!         Ok(Value::Int(0))
//!     }
//! }
//!
//! # fn run() -> rlmesh::Result<()> {
//! let model = Model::new(Counter, ModelOptions::default())?;
//! model.serve(":50051/model", ModelServeOptions::default())?;
//! // A closure is a policy too.
//! let greedy = Model::new(|_observation: Value| Ok(Value::Int(0)), ModelOptions::default())?;
//! # drop(greedy);
//! # Ok(())
//! # }
//! ```

#![warn(missing_docs)]

pub mod adapters;
mod address;
#[doc(hidden)]
pub mod binding;
mod build_info;
mod describe;
mod dlpack;
mod drive;
mod dtype;
mod editions;
pub mod env;
mod error;
pub mod ext;
mod lifecycle;
/// The v2 session protocol engine the bindings drive; hidden and semver-exempt.
#[doc(hidden)]
pub mod lockstep;
mod model;
mod peer_info;
pub mod prelude;
mod ready;
pub mod realtime;
pub mod recorder;
mod run;
pub mod serve_options;
pub mod spaces;
pub mod specs;
mod tensor;
mod timing;
pub mod types;
mod value;
mod view;
/// The live viewer engine behind [`View`]; hidden and semver-exempt.
#[cfg(feature = "viewer")]
#[doc(hidden)]
pub mod viewer;
mod warnings;

pub(crate) use address::ConnectAddress;
pub use build_info::{BuildInfo, BuildSource, VERSION, build_info};
pub use describe::{
    Describable, DescribeJsonOptions, DescribeKind, DescribeOptions, describe, describe_json,
};
pub use dtype::{DType, Device};
pub use editions::current_workflow_edition;

/// The key a serialized describe envelope travels under
/// (`rlmesh.describe.v1`).
pub const DESCRIBE_METADATA_KEY: &str = rlmesh_adapters::v1::DESCRIBE_METADATA_KEY;

/// The describe envelope's schema version.
pub const DESCRIBE_SCHEMA_VERSION: i64 = rlmesh_adapters::v1::DESCRIBE_SCHEMA_VERSION as i64;
#[doc(no_inline)]
pub use crate::run::runtime::ENV_RESET_OPTIONS_KEY;
pub use env::{
    Env, EnvFactory, EnvFactoryExt, EnvFactoryServeOptions, EnvServer, EnvServerOptions, MadeEnv,
    RemoteEnv, RemoteEnvOptions, RemoteVectorEnv, ServedEnv, TagParam, Variant, VariantOptions,
    VectorEnv, VectorSeed, trial_index,
};
pub use error::{
    EnvironmentError, Error, ErrorClass, ErrorCode, InvalidArgumentError, ModelError,
    ModelErrorCode, Result,
};
pub use model::{
    Corners, Model, ModelOptions, ModelServeOptions, NO_ADAPTER, Policy, RemoteModel,
    RemoteModelOptions, WithContext, predict_seed, with_context,
};
pub use recorder::{
    EpisodeRecord, MediaRef, Recorder, RecorderAddOptions, RecorderCaptureOptions,
    RecorderExportOptions, RecorderOptions, RecorderToDictOptions, VideoCodec, WorkloadRecord,
};
pub use run::{
    BindOptions, EnvTarget, EpisodeResult, FrameSources, ModelTarget, RANDOM_SAMPLE, RandomSample,
    ReadFn, ReadItem, Reader, RenderFn, RunContext, RunHooks, RunOptions, RunResult,
    RunResultSaveOptions, StepEvent, TelemetryRow, run, run_async,
};
pub use run::{Binding, bind};
pub use serve_options::{BatchOptions, ServeOptions};
pub use specs::EnvContract;
pub use tensor::{Tensor, ToDlpackOptions};
pub use value::{InfoDict, Kwargs, Metadata, MetadataIter, Value, ValueKind};
pub use view::{View, ViewBackend, ViewFormat, ViewHold};
pub use warnings::{Warning, WarningCategory, WarningHandler, set_warning_handler};

pub(crate) fn mint_id() -> String {
    uuid::Uuid::now_v7().to_string()
}

#[cfg(test)]
mod tests {
    use crate::env::error::{EnvError, EnvErrorCode};
    use crate::*;

    pub(crate) const ENV_ADDRESS: &str = ":0/env";

    pub(crate) fn env_serve_options() -> ServeOptions {
        ServeOptions::default()
    }

    #[test]
    fn reexports_space_types() {
        let spec = binding::spaces::EnvContract {
            id: "test-env".to_string(),
            observation_space: Some(
                binding::spaces::spaces::BoxSpaceBuilder::scalar(-1.0, 1.0, vec![4])
                    .build()
                    .unwrap(),
            ),
            action_space: Some(
                binding::spaces::spaces::DiscreteBuilder::new(2)
                    .build()
                    .unwrap(),
            ),
            num_envs: 1,
            ..Default::default()
        };

        assert!(spec.observation_space.is_some());
        assert!(spec.action_space.is_some());
    }

    #[test]
    fn facade_error_mapping_hides_core_error_types() {
        let err = Error::Environment(EnvironmentError::from_wire(EnvError::new(
            EnvErrorCode::InvalidAction,
            "bad action",
        )));
        assert_eq!(
            err,
            Error::Environment(EnvironmentError {
                code: ErrorCode::InvalidAction,
                message: "bad action".to_string(),
                is_recoverable: true,
                class: None,
            })
        );
    }

    #[test]
    fn curated_spaces_facade_separates_the_two_request_families() {
        let env_layer = crate::binding::env::ResetRequest {
            seed: Some(7),
            ..Default::default()
        };
        assert_eq!(env_layer.seed, Some(7));

        let vector_env = crate::binding::env::VectorResetRequest {
            seeds: vec![1, 2, 3],
            ..Default::default()
        };
        assert_eq!(vector_env.seeds.len(), 3);

        fn assert_distinct<A: 'static, B: 'static>() {
            assert_ne!(
                std::any::TypeId::of::<A>(),
                std::any::TypeId::of::<B>(),
                "env-layer and single-env ResetRequest must be distinct types"
            );
        }
        assert_distinct::<crate::binding::env::ResetRequest, crate::binding::env::VectorResetRequest>(
        );
    }

    #[test]
    fn describe_and_reset_keys_match_python() {
        assert_eq!(crate::DESCRIBE_METADATA_KEY, "rlmesh.describe.v1");
        assert_eq!(crate::DESCRIBE_SCHEMA_VERSION, 1);
        assert_eq!(crate::ENV_RESET_OPTIONS_KEY, "rlmesh.env.v1.reset_options");
    }

    #[test]
    fn the_crate_docs_list_exactly_the_manifest_features() {
        let mut documented: Vec<&str> = include_str!("lib.rs")
            .lines()
            .skip_while(|line| *line != "//! # Features")
            .skip(1)
            .take_while(|line| !line.starts_with("//! # "))
            .filter_map(|line| line.strip_prefix("//! - `"))
            .filter_map(|line| line.split('`').next())
            .collect();
        let mut declared: Vec<&str> = include_str!("../Cargo.toml")
            .lines()
            .skip_while(|line| *line != "[features]")
            .skip(1)
            .take_while(|line| !line.starts_with('['))
            .filter_map(|line| line.split_once(" = ").map(|(name, _)| name.trim()))
            .filter(|name| !name.starts_with('#') && *name != "default")
            .collect();
        documented.sort_unstable();
        declared.sort_unstable();
        assert!(!declared.is_empty());
        assert_eq!(
            documented, declared,
            "the `# Features` list in crates/rlmesh/src/lib.rs and [features] in its Cargo.toml differ"
        );
    }
}
