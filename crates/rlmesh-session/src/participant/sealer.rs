//! The [`Sealer`]: sealing and opening under the keys the participant holds.

#[cfg(test)]
use std::sync::Arc;
use std::sync::Mutex;

use crate::wire::codec;
use crate::wire::{
    ActionChunk, ChannelId, HistoryQuery, LeaseToken, LockstepRequest, LockstepResponse,
    ParticipantId, Sample, SampleBatch,
};
use rlmesh_session_core::auth::{KeyError, StreamWindows};
use rlmesh_session_core::auth::{Link, LinkError};
use rlmesh_session_core::crypto::sealed;
use rlmesh_session_core::segments::SegmentBuf;
use tokio::sync::mpsc;

use crate::error::SessionError;
use crate::participant::lock;
use crate::participant::shared::{KeyWork, SharedLink};

/// A participant's delivered keys, for its publishers, subscribers, edges
/// and lockstep links: seals and opens under what its link holds.
#[derive(Clone)]
pub struct Sealer {
    pub(super) link: SharedLink,
    pub(super) work: mpsc::UnboundedSender<KeyWork>,
}

impl std::fmt::Debug for Sealer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sealer").finish_non_exhaustive()
    }
}

/// Whether a message in `segments` says it is encrypted: one that is gets joined before
/// the link is locked, to be decrypted in one buffer.
fn encrypted(segments: &[&[u8]]) -> bool {
    sealed::Header::parse_segments(&SegmentBuf::new(segments)).is_ok_and(|header| header.encrypted)
}

impl Sealer {
    #[cfg(test)]
    pub(crate) fn detached() -> Self {
        Self {
            link: Arc::default(),
            work: mpsc::unbounded_channel().0,
        }
    }

    fn with<R>(
        &self,
        f: impl FnOnce(&mut Link) -> Result<R, LinkError>,
    ) -> Result<R, SessionError> {
        let link = self.link.get().ok_or(SessionError::Closed)?;
        let result = f(&mut lock(link));
        result.map_err(|err| {
            if matches!(err, LinkError::Key(KeyError::Unknown(_))) {
                let _ = self.work.send(KeyWork::Missing);
            }
            SessionError::Key(err.to_string())
        })
    }

    pub(crate) fn seal_chunk(
        &self,
        keyexpr: &str,
        robot: &ParticipantId,
        chunk: &ActionChunk,
    ) -> Result<Vec<u8>, SessionError> {
        self.with(|link| link.seal_chunk(keyexpr, robot, chunk))
    }

    pub(crate) fn open_chunk(
        &self,
        keyexpr: &str,
        msg: Vec<u8>,
    ) -> Result<ActionChunk, SessionError> {
        self.with(|link| link.open_chunk(keyexpr, msg))
    }

    /// Seals one of this robot's samples (an `_applied` entry when
    /// `applied`) on its data key `keyexpr`.
    ///
    /// # Errors
    /// [`SessionError::Key`] before the stream's key arrived.
    pub fn seal_sample(
        &self,
        keyexpr: &str,
        sample: &Sample,
        applied: bool,
    ) -> Result<Vec<u8>, SessionError> {
        let sealing =
            self.with(|link| Ok(link.keyring_mut().begin_sample(sample.channel, applied)?))?;
        let body = codec::encode_sample(sample).to_vec();
        let mut out = Vec::with_capacity(sealed::OVERHEAD + body.len());
        sealing
            .finish_to(keyexpr, &body, &mut out)
            .map_err(|err| SessionError::Key(err.to_string()))?;
        Ok(out)
    }

    pub(crate) fn open_stream(
        &self,
        keyexpr: &str,
        mut msg: Vec<u8>,
        robot: &ParticipantId,
        channel: ChannelId,
        applied: bool,
        windows: &Mutex<StreamWindows>,
    ) -> Result<(Sample, bytes::Bytes, bool), SessionError> {
        let (opening, version) = self.with(|link| {
            Ok(link
                .keyring()
                .begin_open_stream(&msg, robot, channel, applied, &lock(windows))?)
        })?;
        let key = |err: String| SessionError::Key(err);
        opening
            .finish(keyexpr, &mut msg)
            .map_err(|err| key(err.to_string()))?;
        let restarted = lock(windows)
            .commit(opening.header(), version)
            .map_err(|err| key(err.to_string()))?;
        self.with(|link| Ok(link.keyring_mut().opened(opening.header())?))?;
        let end = msg.len() - sealed::TAG_LEN;
        let body = bytes::Bytes::from(msg).slice(sealed::HEADER_LEN..end);
        let sample = codec::decode_sample(body.clone())?;
        if sample.channel != channel {
            return Err(key(format!("a sample of {} on {channel}", sample.channel)));
        }
        Ok((sample, body, restarted))
    }

    pub(crate) fn history_query(
        &self,
        keyexpr: &str,
        query: HistoryQuery,
    ) -> Result<(u64, Vec<u8>), SessionError> {
        self.with(|link| link.history_query(keyexpr, query))
    }

    pub(crate) fn history_page(
        &self,
        history_key: &str,
        data_key: &str,
        msg: Vec<u8>,
        request_id: u64,
        robot: &ParticipantId,
    ) -> Result<SampleBatch, SessionError> {
        self.with(|link| link.history_page(history_key, data_key, msg, request_id, robot))
    }

    /// Seals a lockstep request to `robot` under token `token` on
    /// `keyexpr` (`l/{robot}`).
    ///
    /// # Errors
    /// [`SessionError::Key`] without the lease's keys.
    pub fn seal_lockstep_request(
        &self,
        keyexpr: &str,
        robot: &ParticipantId,
        token: LeaseToken,
        request: &LockstepRequest,
    ) -> Result<Vec<u8>, SessionError> {
        self.with(|link| link.seal_lockstep_request(keyexpr, robot, token, request))
    }

    /// Opens a lockstep request to this robot: it and its key's token.
    ///
    /// # Errors
    /// [`SessionError::Key`]: it is dropped.
    pub fn open_lockstep_request(
        &self,
        keyexpr: &str,
        msg: Vec<u8>,
    ) -> Result<(LockstepRequest, LeaseToken), SessionError> {
        self.with(|link| link.open_lockstep_request(keyexpr, msg))
    }

    /// Seals this robot's response under token `token`'s `k_obs`, in the buffers it lies in:
    /// an integrity-only response shares its large slabs instead of copying them.
    ///
    /// # Errors
    /// [`SessionError::Key`] without it.
    pub fn seal_lockstep_response(
        &self,
        keyexpr: &str,
        token: LeaseToken,
        response: &LockstepResponse,
    ) -> Result<Vec<bytes::Bytes>, SessionError> {
        self.with(|link| link.seal_lockstep_response_segments(keyexpr, token, response))
    }

    /// Opens `robot`'s response under token `token`'s `k_obs`, from the buffers it arrived
    /// in.
    ///
    /// # Errors
    /// [`SessionError::Key`]: it is dropped.
    pub fn open_lockstep_response(
        &self,
        keyexpr: &str,
        msg: &[&[u8]],
        robot: &ParticipantId,
        token: LeaseToken,
    ) -> Result<LockstepResponse, SessionError> {
        if encrypted(msg) {
            let joined = msg.concat();
            return self.with(|link| link.open_lockstep_response(keyexpr, joined, robot, token));
        }
        self.with(|link| link.open_lockstep_response_segments(keyexpr, msg, robot, token))
    }
}

#[cfg(test)]
mod tests {
    use rlmesh_session_core::crypto::Key;
    use rlmesh_session_core::crypto::sealed::{Kind, KindSet, SealSender, Security};

    use super::encrypted;

    #[test]
    fn only_a_message_whose_header_says_so_is_joined_as_encrypted() {
        let sealed = |security| {
            SealSender::new(1, Key::from_bytes([7; 32]), KindSet::ALL, security)
                .seal(Kind::LockstepReply, "l/arm", &[5; 40])
                .expect("seal")
        };
        let (clear, secret) = (sealed(Security::Mac), sealed(Security::Seal));
        assert!(!encrypted(&[&clear]));
        assert!(encrypted(&[&secret]));
        assert!(encrypted(&[&secret[..1], &secret[1..2], &secret[2..]]));
        assert!(!encrypted(&[&secret[..20]]));
        assert!(!encrypted(&[]));
        let mut unknown = secret.clone();
        unknown[1] |= 0x80;
        assert!(!encrypted(&[&unknown]));
    }
}
