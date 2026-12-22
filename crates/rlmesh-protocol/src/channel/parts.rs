//! An answer over [`PART_BYTES`] in several replies: cut on the server, joined on the client.
//!
//! A transport waits for a whole message, so a server that sent a large answer whole would wait
//! as long on a client that is gone. Neither side copies a large slab to cut an answer or to keep
//! its parts; joining it copies each slab once, into the value.

use alloc::collections::VecDeque;
use core::ops::Range;

use bytes::Bytes;

use super::window::Stored;
use super::{MAX_ANSWER_BYTES, PART_BYTES, Plain, Received};
use crate::crypto::Kind;
use crate::prelude::*;
use crate::segments::{SegmentBuf, Segments};
use crate::wire::ServerKind;
use crate::wire::channel::{Answer, ChannelBody, ChannelPart};
use crate::wire::codec;
use crate::wire::error::WireError;

/// A part under this is copied out of the buffers it arrived in, so that tiny parts cannot each
/// hold a transport's whole receive buffer.
const KEPT_IN_PLACE: usize = 64 << 10;

pub(super) fn malformed(why: impl Into<String>) -> WireError {
    WireError::malformed("channel reply", why.into())
}

/// How many replies carry an answer of `len` encoded bytes.
pub(super) fn count(len: usize) -> usize {
    len.div_ceil(PART_BYTES).max(1)
}

/// Cuts `whole`, an answer to `request_id` over [`PART_BYTES`], into replies from `index` on.
/// `last` marks the request's last answer.
pub(super) fn cut(whole: &Plain, request_id: u64, index: u32, last: bool) -> Vec<Stored> {
    let mut out = Segments::new();
    whole.write(&mut out);
    let mut rest = VecDeque::from(out.finish());
    let count = count(whole.len());
    (0..count)
        .zip(index..=u32::MAX)
        .map(|(n, index)| {
            let more = n + 1 < count;
            let size = if n == 0 { whole.len() as u64 } else { 0 };
            let data = take(&mut rest, PART_BYTES);
            Stored {
                kind: Kind::ChannelReply,
                plain: Plain::segments(codec::encode_channel_part(
                    request_id,
                    index,
                    last && !more,
                    data,
                    more,
                    size,
                )),
            }
        })
        .collect()
}

fn take(rest: &mut VecDeque<Bytes>, mut len: usize) -> Vec<Bytes> {
    let mut taken = Vec::new();
    while len > 0
        && let Some(mut segment) = rest.pop_front()
    {
        if segment.len() > len {
            rest.push_front(segment.split_off(len));
        }
        len -= segment.len();
        taken.push(segment);
    }
    taken
}

/// An arrived part's data.
pub(super) enum Data {
    Own(Bytes),
    /// Where it lies in the message it came in.
    In(Box<dyn Received>, Range<usize>),
}

impl Data {
    pub(super) fn arrived(msg: Box<dyn Received>, at: Range<usize>) -> Self {
        if at.len() >= KEPT_IN_PLACE {
            return Self::In(msg, at);
        }
        let mut own = Vec::with_capacity(at.len());
        for segment in within(msg.segments(), &at) {
            own.extend_from_slice(segment);
        }
        Self::Own(Bytes::from(own))
    }

    fn len(&self) -> usize {
        match self {
            Self::Own(bytes) => bytes.len(),
            Self::In(_, at) => at.len(),
        }
    }

    fn segments(&self) -> Vec<&[u8]> {
        match self {
            Self::Own(bytes) => vec![bytes],
            Self::In(msg, at) => within(msg.segments(), at),
        }
    }
}

/// The bytes `at` of a message that lies in `segments`.
fn within<'a>(segments: Vec<&'a [u8]>, at: &Range<usize>) -> Vec<&'a [u8]> {
    let mut start = 0;
    segments
        .into_iter()
        .filter_map(|segment| {
            let from = at.start.saturating_sub(start).min(segment.len());
            let to = at.end.saturating_sub(start).min(segment.len());
            start += segment.len();
            (from < to).then(|| &segment[from..to])
        })
        .collect()
}

/// An answer some of whose parts arrived.
pub(super) struct Joining {
    size: usize,
    got: usize,
    parts: Vec<Data>,
}

impl core::fmt::Debug for Joining {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Joining")
            .field("size", &self.size)
            .field("got", &self.got)
            .finish_non_exhaustive()
    }
}

impl Joining {
    /// Takes the next part into `joining` (`None`: no answer is under way), leaving it as it was
    /// if the part is wrong: the whole answer once its last part is in.
    pub(super) fn take(
        joining: &mut Option<Self>,
        part: &ChannelPart,
        data: Data,
        server: ServerKind,
    ) -> Result<Option<Joined>, WireError> {
        let (size, got) = match joining {
            None if part.size == 0 => return Err(malformed("an answer's first part with no size")),
            None if part.size > MAX_ANSWER_BYTES as u64 => {
                return Err(malformed(format!(
                    "an answer of {} bytes, over the limit of {MAX_ANSWER_BYTES}",
                    part.size
                )));
            }
            None => (part.size as usize, 0),
            Some(_) if part.size != 0 => {
                return Err(malformed("an answer's later part with a size"));
            }
            Some(joining) => (joining.size, joining.got),
        };
        let got = got + data.len();
        if data.len() == 0 || got > size || (got == size) == part.more {
            return Err(malformed(format!(
                "an answer of {size} bytes whose parts so far hold {got}, {}",
                if part.more {
                    "with more to come"
                } else {
                    "the last included"
                }
            )));
        }
        let whole = joining.get_or_insert_with(|| Self {
            size,
            got: 0,
            parts: Vec::new(),
        });
        whole.got = got;
        whole.parts.push(data);
        if part.more {
            return Ok(None);
        }
        Ok(joining.take().map(|whole| Joined {
            parts: whole.parts,
            server,
        }))
    }
}

/// An answer all of whose parts arrived, not yet read: [`answer`](Self::answer) it outside
/// whatever lock holds its client, since that copies all of it.
pub struct Joined {
    parts: Vec<Data>,
    server: ServerKind,
}

impl Joined {
    /// Decodes it, each large slab copied once, into a buffer of its own.
    ///
    /// # Errors
    /// [`WireError`] for parts that join to no answer of its server's kind.
    pub fn answer(&self) -> Result<Answer, WireError> {
        let segments: Vec<&[u8]> = self.parts.iter().flat_map(Data::segments).collect();
        match codec::decode_channel_body(SegmentBuf::new(&segments))? {
            Some(ChannelBody::Answer(answer)) => {
                fits(&answer, self.server)?;
                Ok(answer)
            }
            _ => Err(malformed("an answer's parts that hold no answer")),
        }
    }
}

impl PartialEq for Joined {
    fn eq(&self, other: &Self) -> bool {
        let bytes = |joined: &Self| -> Vec<u8> {
            let segments = joined.parts.iter().flat_map(Data::segments);
            segments.flatten().copied().collect()
        };
        self.server == other.server && bytes(self) == bytes(other)
    }
}

impl core::fmt::Debug for Joined {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Joined")
            .field("parts", &self.parts.len())
            .finish_non_exhaustive()
    }
}

/// Refuses an answer a server of kind `server` does not give.
pub(super) fn fits(answer: &Answer, server: ServerKind) -> Result<(), WireError> {
    match (answer, server) {
        (Answer::Env(_) | Answer::EnvDescription(_), ServerKind::Env)
        | (Answer::Model(..), ServerKind::Model) => Ok(()),
        _ => Err(malformed("an answer of the other server kind")),
    }
}
