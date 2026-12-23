//! Real-time RLMesh sessions and the pair channel, on Zenoh.
//!
//! Every time counts nanoseconds in one participant's clock. Motion never depends on the offsets
//! between clocks: the edge checks a command's validity in its own.

#![warn(missing_docs)]

pub mod address;
pub use rlmesh_protocol::auth;
pub use rlmesh_protocol::authority;
pub mod cache;
pub mod channel;
pub mod chunk;
pub mod clock;
pub mod controller;
pub use rlmesh_protocol::crypto;
pub mod edge;
pub mod error;
#[cfg(feature = "gateway")]
pub mod gateway;
pub mod host;
pub mod logging;
pub mod media;
pub mod metrics;
pub mod pairing;
pub mod participant;
mod quiet;
#[cfg(feature = "record")]
pub mod record;
pub mod report;
pub mod sample;
pub mod sdk;
pub mod server;
pub use rlmesh_protocol::lease;
pub use rlmesh_protocol::schedule;
pub use rlmesh_protocol::segments;
pub use rlmesh_protocol::spec;
pub mod transport;

/// None of Zenoh's: what matters of it reaches the caller as a session error.
pub const DEFAULT_LOG_FILTER: &str = "warn,zenoh=off";

pub use address::SessionAddress;
pub use authority::{Authority, AuthorityConfig, AuthorityEvent, DetachReason};
pub use cache::{
    Cached, InputCache, InputSnapshot, Inputs, Observation, ObserveError, Skip, Snapshot,
};
pub use chunk::{ChunkDraft, ChunkPublisher};
pub use clock::{Clock, MonotonicClock, OffsetEstimate, SystemMonotonicClock};
pub use controller::{
    Controller, ControllerConfig, ControllerError, Parked, Predictor, Resume, RunConfig, RunError,
    RunMode, SendError, Sent, Step, StepAction,
};
pub use error::{SessionError, Unconfirmed};
pub use host::{HistoryConfig, HostConfig, KeepRecording, SessionHost};
pub use media::{ImagePublisher, MediaStats, Offer};
pub use metrics::ParticipantHealth;
pub use participant::{
    AuthorityView, ClearAnswer, EdgeReport, HealthSubscription, ManualView, Participant,
    ParticipantConfig, Pending, SafeReporter, Sealer,
};
pub use sample::{
    Fresh, Received, SamplePublisher, SampleStats, SampleSubscriber, SubscribeOptions,
};
pub use schedule::{
    DropReason, InputStats, PhaseAlign, RunEvent, RunStats, SkipReason, StartSchedule,
};
pub use server::SessionServer;
pub use transport::{ClassQos, TrafficClass, Transport, TransportConfig, TransportTuning};

pub use rlmesh_protocol::wire;
