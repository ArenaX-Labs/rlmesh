//! The only module that knows the byte encoding: every payload is one protobuf message of
//! `rlmesh.session.v2`, and the key says which. Lengths are bounded here, contents are not:
//! `StreamSpec::check_payload` judges samples, and the edge's intake chunks.

#[allow(unused_imports)]
use crate::prelude::*;

#[cfg(doc)]
use crate::wire::{
    action::ActionChunk,
    authority::{AuthoritySnapshot, CtlReply, Request},
    heartbeat::{Heartbeat, HeartbeatEcho},
    report::ParticipantReport,
    sample::{HistoryQuery, Sample, SampleBatch},
    view::DeviceView,
};
#[cfg(doc)]
use bytes::Bytes;

#[allow(clippy::all, clippy::pedantic)]
mod pb {
    include!(concat!(env!("OUT_DIR"), "/rlmesh.session.v2.rs"));
}

/// The schema a recording names for each envelope it stores.
pub const FILE_DESCRIPTOR_SET: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/session_descriptor.bin"));

pub mod schema {
    pub const SAMPLE: &str = "rlmesh.session.v2.Sample";
    pub const ACTION_CHUNK: &str = "rlmesh.session.v2.ActionChunk";
    pub const AUTHORITY_STATE: &str = "rlmesh.session.v2.AuthorityState";
    pub const BINDING_RECORD: &str = "rlmesh.session.v2.BindingRecord";
    pub const HEARTBEAT: &str = "rlmesh.session.v2.Heartbeat";
    pub const HOST_HEALTH: &str = "rlmesh.session.v2.HostHealth";
}

mod bound;
mod channel;
mod convert;
mod ctl;
mod describe;
mod handshake;
mod health;
mod keys;
mod lockstep;
mod model;
mod pair;
mod part;
mod reader;
mod state;
mod stream;
mod view;
pub use channel::{
    ChannelMessage, ChannelWire, decode_channel_accept, decode_channel_handshake,
    decode_channel_reply, decode_channel_request, encode_channel_accept, encode_channel_handshake,
    encode_channel_reply, encode_channel_request,
};
pub(crate) use channel::{
    decode_channel_body, decode_channel_reply_in_place, encode_channel_part,
    peek_channel_request_id,
};
pub use ctl::{
    decode_estop_signal, decode_reply, decode_request, decode_unauthenticated, decode_view_reply,
    decode_view_reply_into, encode_estop_signal, encode_reply, encode_request, encode_view_reply,
};
pub use describe::{MAX_DESCRIPTION_BYTES, MAX_DESCRIPTION_ENTRIES, check_description};
pub use handshake::{
    decode_handshake_accept, decode_handshake_reply, decode_handshake_reply_suites,
    decode_handshake_request, encode_handshake_accept, encode_handshake_refusal_with_suites,
    encode_handshake_reply, encode_handshake_request,
};
pub use health::{
    decode_echo, decode_health, decode_heartbeat, decode_report, encode_echo, encode_health,
    encode_heartbeat, encode_report,
};
pub use keys::{decode_key_delivery, encode_key_delivery};
pub use lockstep::{
    MAX_PLAY_TICKS, decode_lockstep_reply, decode_lockstep_request, decode_lockstep_response,
    decode_lockstep_step, encode_lockstep_reply, encode_lockstep_request, encode_lockstep_response,
    encode_lockstep_step,
};
pub use model::{
    decode_model_reply, decode_model_request, encode_model_reply, encode_model_request,
    encode_model_request_into,
};
pub use pair::{
    decode_pair_commit, decode_pair_nonce, decode_pair_reply, decode_pair_request,
    decode_pair_result, decode_pair_reveal, encode_pair_commit, encode_pair_nonce,
    encode_pair_reply, encode_pair_request, encode_pair_result, encode_pair_reveal,
    encode_pair_wait,
};
pub use state::{decode_binding, decode_state, encode_binding, encode_state};
pub use stream::{
    Encoded, decode_batch, decode_chunk, decode_history_query, decode_sample, encode_batch,
    encode_chunk, encode_history_query, encode_sample,
};
pub use view::{
    MAX_VIEW_CLOCKS, MAX_VIEW_DEMANDS, MAX_VIEW_GRIDS, MAX_VIEW_LEASES, MAX_VIEW_MEMBERS,
    MAX_VIEW_PARTS, decode_view, decode_view_into, encode_view,
};

#[cfg(test)]
mod tests;
