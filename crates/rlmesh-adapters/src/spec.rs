//! Reading is tolerant, so that a spec survives an older build unchanged: unknown fields and leaf
//! types are kept. What must be refused is refused in [`strict`], when a spec is published or
//! resolved.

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
