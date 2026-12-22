//! Adapter declarations, resolution and per-step transforms.
//!
//! The declarations are the v1 types of `rlmesh-adapters`, re-exported here: an env's
//! [`EnvTags`] and a model's [`ModelSpec`], built with [`EnvTags::builder`] and
//! [`ModelSpec::builder`] from leaves whose setters chain. [`resolve`] binds the two into an
//! [`Adapter`], [`tag`] attaches tags to an env, and [`SpecMetadata`] reads and writes a
//! declaration as contract metadata. A custom input, and each arm of a custom encoding, names
//! an [`ObsTransform`] registered with
//! [`register_entrypoint`](crate::ext::register_entrypoint).
//!
//! ```
//! use rlmesh::adapters::*;
//! use RotationEncoding::Rot6d;
//!
//! let spec = ModelSpec::builder()
//!     .input("image", Image::new(IMAGE_PRIMARY).size(224))
//!     .input("proprio", State::new([
//!         role(EEF_POS),
//!         role(EEF_ROT).encoding(Rot6d),
//!         role(GRIPPER_POS),
//!     ]))
//!     .input("task", Text::new(INSTRUCTION))
//!     .output(Action::new([
//!         Actuator::new(ACTION_DELTA_POS, 3),
//!         Actuator::new(ACTION_DELTA_ROT, 6).encoding(Rot6d),
//!         Actuator::new(ACTION_GRIPPER, 1).range(-1.0, 1.0),
//!     ]))
//!     .build();
//!
//! let tags = EnvTags::builder()
//!     .observation("wrist_rgb", ImageTag::new(IMAGE_PRIMARY))
//!     .observation("ee_pos", StateTag::new(EEF_POS))
//!     .observation("ee_quat", StateTag::new(EEF_ROT).encoding(RotationEncoding::QuatXyzw))
//!     .observation("grip", StateTag::new(GRIPPER_POS))
//!     .observation("goal", TextTag::new(INSTRUCTION))
//!     .action(Action::new([
//!         Actuator::new(ACTION_DELTA_POS, 3),
//!         Actuator::new(ACTION_DELTA_ROT, 3).encoding(RotationEncoding::AxisAngle),
//!         Actuator::new(ACTION_GRIPPER, 1).range(-1.0, 1.0),
//!     ]).clip(-1.0, 1.0))
//!     .build();
//! # let _ = (spec, tags);
//! ```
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
    contract_tags, driver_tags, inject_instruction, register, resolve_parts, restore_shape,
    unregister,
};
pub use metadata::SpecMetadata;
pub(crate) use metadata::{format_json, sorted, warn_unknown_words};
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
    EnvTags, EnvTagsBuilder, FRAMES, Field, FitMode, FrameRef, Image, ImageLayout, ImageTag,
    InputNode, MODEL_METADATA_KEY, ModelLeaf, ModelSpec, ModelSpecBuilder, Normalize, ObsLeaf,
    ObsNode, PROVENANCES, PartSource, Polarity, Provenance, REFERENCES, RESAMPLES,
    RotationEncoding, RotationLiteral, SplitLayout, StackPad, State, StateContainer, StateEncoding,
    StateTag, Text, TextContainer, TextTag, Timing, role,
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
