//! Declarative env/model IO specs for RLMesh: the v1 declarations, and the
//! host side of binding them.
//!
//! Environments and models describe their IO formats once as versioned,
//! pure-data specs ([`v1::EnvTags`], [`v1::ModelSpec`]): recursive trees
//! (`ObsNode`, `InputNode`) whose containers mirror the runtime's, addressed
//! by structured paths (`NodePath`). [`v1::resolve`] joins an env's tags
//! against its spaces and binds both declarations by role, part and
//! provenance: the Gym binder decides every conversion and runs it with the
//! conversion code of [`rlmesh_protocol::spec`], and the rest of the crate walks
//! the host values (observation trees, Gym spaces, frame windows) around it.
//! No code is ever evaluated from spec data: custom transforms resolve to
//! host-language callbacks that bindings materialize.
//!
//! The JSON wire format and resolution semantics are pinned per version by the
//! conformance vectors under this crate's `conformance/` directory; every
//! implementation and binding must pass them. Within a version the format
//! evolves additively only (new optional fields with defaults).

mod apply;
mod envelope;
mod error;
mod join;
mod keys;
mod resolve;
mod role;
mod rotations;
mod space_json;
mod space_view;
mod spec;
mod stateful;

pub use crate::role::roles;
use crate::role::{path, plan as plans};
use rlmesh_spaces::advisory;

/// Version 1 of the adapter spec format and resolution semantics.
pub mod v1 {
    pub use crate::roles;

    pub use crate::advisory::{Advisory, AdvisorySeverity};
    pub use crate::apply::{
        ApplyError, CustomTransform, Jpeg, NoCustoms, RESAMPLES, SkipCustoms, Value,
        transform_action, transform_obs,
    };
    pub use crate::envelope::{EnvelopeError, Kind, build_describe_envelope};
    pub use crate::error::{AdapterResolutionError, ErrorCode};
    pub use crate::join::{JoinError, join, join_for_author};
    pub use crate::keys::{
        DESCRIBE_METADATA_KEY, DESCRIBE_SCHEMA_VERSION, ENV_BRANCH_METADATA_KEY, ENV_METADATA_KEY,
        MODEL_METADATA_KEY,
    };
    pub use crate::path::{NodePath, PathSeg};
    pub use crate::plans::{
        ActionPlan, ActionSegment, Binding as ResolvedAdapter, CropPlan, CustomPlan, HistoryWindow,
        ImagePlan, ObsPlan, PreviousAction, StatePiece, StatePlan, TextPlan,
    };
    pub use crate::resolve::resolve;
    pub use crate::rotations::convert_rotation;
    pub use crate::space_json::{
        SpaceJsonError, space_dtype_name, space_kind_name, space_spec_from_json, space_spec_to_json,
    };
    pub use crate::space_view::{SpaceView, SpaceViewKind};
    pub use crate::spec::{
        AcceptSet, Action, ActionEncoding, Actuator, Attr, CHANNEL_ORDERS, CROP_MODES, ConcatPart,
        Custom, CustomEncoding, EnvFeature, EnvFeatures, EnvImage, EnvState, EnvTags,
        EnvTagsBuilder, EnvText, FRAMES, Field, FitMode, FrameLaw, FrameRef, Image, ImageLayout,
        ImageTag, InputNode, ModelLeaf, ModelSpec, ModelSpecBuilder, Normalize, ObsLeaf, ObsNode,
        PROVENANCES, PartSource, Polarity, Provenance, REFERENCES, ReferenceLaw, RolePolicy,
        RotationEncoding, RotationLiteral, SplitLayout, StackPad, State, StateContainer,
        StateEncoding, StateTag, Text, TextContainer, TextTag, Timing, UnknownFeature, parse,
        parse_value, read_marked_tags, read_peer_tags, reject_bare_fields_env,
        reject_bare_fields_model, reject_unknowns_env, reject_unknowns_model,
        reject_unsanctioned_roles_env, reject_unsanctioned_roles_model, render_requests, role,
        unknown_word, unknown_words,
    };
    pub use crate::stateful::{
        EncodingTransform, FrameBuffers, MAX_EXECUTION_HORIZON, NoEncodings, apply_actions,
        assemble_obs, convert_action, observe_obs, record_action, space_value_to_obs_map,
        space_value_to_value, split_chunk, value_max_abs_diff,
    };
}
