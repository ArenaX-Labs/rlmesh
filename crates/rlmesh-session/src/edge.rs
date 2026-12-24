//! A stalled process cannot stop its robot: pair the edge with a device watchdog.

pub use rlmesh_protocol::edge::{command, core, fallback, queue};
pub mod error;
pub mod robot;
pub mod runtime;

pub use crate::edge::core::{
    AppliedSample, EdgeConfig, EdgeCore, EdgeStats, EdgeTick, GroupHandover, Rejection, Rest,
};
pub use crate::wire::EdgeMode;
pub use error::EdgeError;
pub use fallback::{ModeStats, SafeCause};
pub use queue::{Delivery, QueueStats, QueuedAction};
pub use robot::{Due, Handover, Published, Robot};
pub use runtime::{Edge, OnAccept};
