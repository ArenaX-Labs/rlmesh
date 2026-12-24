//! Turns controllers' timed chunks into one command per control tick, whatever the network does.

pub mod command;
pub mod core;
pub mod fallback;
pub mod queue;

pub use self::core::{
    AppliedSample, EdgeConfig, EdgeCore, EdgeStats, EdgeTick, GroupHandover, Rejection, Rest,
};
pub use crate::wire::EdgeMode;
pub use command::ActionError;
pub use fallback::{ModeStats, SafeCause};
pub use queue::{Delivery, QueueStats, QueuedAction};

use crate::wire::{ChannelId, ParticipantId};

#[derive(Debug, thiserror::Error)]
pub enum GroupError {
    #[error("an edge needs at least one commandable part")]
    NoParts,
    #[error("{0} is not a commandable part")]
    NotCommandable(ChannelId),
    #[error("{0} is not in the edge's command group")]
    NotOneGroup(ChannelId),
    #[error("{channel} is not owned by {me}")]
    NotOwner {
        channel: ChannelId,
        me: ParticipantId,
    },
}
