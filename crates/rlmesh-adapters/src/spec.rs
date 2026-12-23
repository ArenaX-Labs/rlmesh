//! v1 spec types.
//!
//! The serde codec is a tolerant reader: every growable leaf carries a flattened capture map for
//! unrecognized fields, and an unrecognized leaf `type` parses into an `Unknown` arm, so any
//! structurally valid spec round-trips without loss. Strictness is a separate post-parse pass,
//! [`reject_unknowns_env`] and [`reject_unknowns_model`] (see [`strict`]): publishing runs it,
//! reading does not, so an unsupported feature surfaces only at resolve when a model input
//! references it. The envelope wire structs and fixed containers (`EnvTags`, `ModelSpec`,
//! `Action`) still deny unknown fields ([`read_peer_tags`] takes them out of a peer's tags), and every value guard (`dim >= 1`, a non-reversed `range`)
//! is a hard parse error.
//!
//! Both specs are recursive trees (`ObsNode`, `InputNode`) whose container type is the runtime
//! container type. The node discriminant is structural (an array is a Tuple, an object with a leaf
//! `"type"` is a Leaf, one with an unknown string `"type"` an `Unknown` leaf, else a Dict), so
//! `"type"` is a reserved Dict key.

mod accept_set;
mod action;
mod builder;
mod conventions;
mod custom_encoding;
mod env;
mod env_tags;
pub(crate) mod labels;
mod layouts;
mod leaf_codec;
mod model;
mod num;
mod parse;
mod peer_tags;
mod rotation_literal;
mod rotations;
mod setters;
pub(crate) mod strict;
mod words;

pub use crate::role::frames::{
    Attr, FRAMES, FrameLaw, FrameRef, PROVENANCES, Provenance, REFERENCES, ReferenceLaw,
};
pub use accept_set::AcceptSet;
pub use action::{Action, Actuator};
pub use builder::{EnvTagsBuilder, ModelSpecBuilder};
pub use conventions::Polarity;
pub use custom_encoding::{ActionEncoding, CustomEncoding, StateEncoding};
pub use env::{EnvFeature, EnvFeatures, EnvImage, EnvState, EnvText, UnknownFeature};
pub use env_tags::{EnvTags, Field, ImageTag, ObsLeaf, ObsNode, SplitLayout, StateTag, TextTag};
pub use layouts::{FitMode, ImageLayout};
pub use model::{
    CHANNEL_ORDERS, CROP_MODES, ConcatPart, Custom, Image, InputNode, ModelLeaf, ModelSpec,
    Normalize, PartSource, StackPad, State, StateContainer, Text, TextContainer, Timing,
    render_requests,
};
pub use parse::{parse, parse_value};
pub use peer_tags::{read_marked_tags, read_peer_tags};
pub use rotation_literal::RotationLiteral;
pub(crate) use rotation_literal::rotation_fault;
pub use rotations::RotationEncoding;
pub use setters::role;
pub use strict::{
    RolePolicy, reject_bare_fields_env, reject_bare_fields_model, reject_unknowns_env,
    reject_unknowns_model, reject_unsanctioned_roles_env, reject_unsanctioned_roles_model,
};
pub use words::{unknown_word, unknown_words};
