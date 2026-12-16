//! Adapter declarations, resolution and per-step transforms.
//!
//! The declarations are the v1 types of `rlmesh-adapters`, re-exported here: an env's
//! [`EnvTags`] and a model's [`ModelSpec`], built as plain values. [`resolve`] binds the two
//! into an [`Adapter`], [`tag`] attaches tags to an env, and [`SpecMetadata`] reads and writes a
//! declaration as contract metadata. A custom input, and each arm of a custom encoding, names
//! an [`ObsTransform`] registered with
//! [`register_entrypoint`](crate::ext::register_entrypoint).
mod callable;
mod execute;
mod metadata;
mod tag;

use crate::Error;
use rlmesh_adapters::v1 as core;
use std::fmt;

pub use callable::ObsTransform;
pub use execute::{
    Adapter, AdapterBase, ResolveOptions, WrappedPredict, resolve, resolve_from_contract,
};
pub(crate) use execute::{
    contract_tags, inject_instruction, register, resolve_parts, restore_shape, unregister,
};
pub use metadata::SpecMetadata;
pub(crate) use metadata::format_json;
pub use rlmesh_adapters::roles::body::{BASE_ANG_VEL, BASE_ROT, COMMAND_BASE_VEL};
pub use rlmesh_adapters::roles::core::{
    ACTION_JOINT_POS, ACTION_JOINT_VEL, IMAGE_PRIMARY, IMAGE_SECONDARY, INSTRUCTION, JOINT_POS,
    JOINT_VEL,
};
pub use rlmesh_adapters::roles::manipulation::{
    ACTION_DELTA_POS, ACTION_DELTA_ROT, ACTION_EEF_POS, ACTION_EEF_ROT, ACTION_GRIPPER, EEF_POS,
    EEF_ROT, EEF_WRENCH, GRIPPER_POS, IMAGE_WRIST,
};
pub use rlmesh_adapters::roles::parts::{
    BASE, HEAD, LEFT_ARM, LEFT_LEG, PARTS, RIGHT_ARM, RIGHT_LEG, TORSO,
};
pub use rlmesh_adapters::v1::{
    AcceptSet, Action, ActionEncoding, Actuator, Advisory, AdvisorySeverity, CHANNEL_ORDERS,
    CROP_MODES, ConcatPart, Custom, CustomEncoding, ENV_BRANCH_METADATA_KEY, ENV_METADATA_KEY,
    EnvTags, FRAMES, Field, FitMode, FrameRef, Image, ImageLayout, ImageTag, InputNode,
    MODEL_METADATA_KEY, ModelLeaf, ModelSpec, Normalize, ObsLeaf, ObsNode, PROVENANCES, PartSource,
    Polarity, Provenance, REFERENCES, RESAMPLES, RotationEncoding, RotationLiteral, SplitLayout,
    StackPad, State, StateContainer, StateEncoding, StateTag, Text, TextContainer, TextTag, Timing,
};
pub use tag::{TagError, TagOptions, Tagged, tag, tag_vector};
pub(crate) use tag::{stamp, validate};

/// Adapter-resolution error details. The message lives on
/// `InvalidArgumentError`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct AdapterResolutionError {}

impl AdapterResolutionError {
    /// Construct empty resolution-error details.
    pub fn new() -> Self {
        Self {}
    }
}

pub(crate) fn resolution_error(e: impl fmt::Display) -> Error {
    Error::adapter_resolution(e.to_string())
}

#[cfg(test)]
mod tests;
