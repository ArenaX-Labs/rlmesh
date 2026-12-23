use crate::SessionError;
use crate::wire::{ChannelId, ParticipantId};

#[derive(Debug, thiserror::Error)]
pub enum EdgeError {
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
    #[error(transparent)]
    Session(#[from] SessionError),
    #[error("zenoh: {0}")]
    Zenoh(#[from] zenoh::Error),
}

impl From<rlmesh_protocol::edge::GroupError> for EdgeError {
    fn from(err: rlmesh_protocol::edge::GroupError) -> Self {
        use rlmesh_protocol::edge::GroupError;
        match err {
            GroupError::NoParts => Self::NoParts,
            GroupError::NotCommandable(channel) => Self::NotCommandable(channel),
            GroupError::NotOneGroup(channel) => Self::NotOneGroup(channel),
            GroupError::NotOwner { channel, me } => Self::NotOwner { channel, me },
        }
    }
}
