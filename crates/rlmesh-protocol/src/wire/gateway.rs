//! The gateway's framing between a browser and a session: one tag byte, then the message as the
//! session peer sent it or will receive it. Text frames are the gateway's own JSON.
//!
//! | tag | socket | direction | body |
//! |---|---|---|---|
//! | [`STATE`] | control | gateway → browser | an `AuthoritySnapshot` |
//! | [`ECHO`] | control | gateway → browser | a `HeartbeatEcho` |
//! | [`REPLY`] | control | gateway → browser | `u32` request id (LE), a `CtlReply` |
//! | [`REQUEST`] | control | browser → gateway | `u32` request id (LE), a `Request` |
//! | [`HEARTBEAT`] | control | browser → gateway | a `Heartbeat` |
//! | [`CHUNK`] | control | browser → gateway | an `ActionChunk` |
//! | [`SAMPLE`] | state, bulk | gateway → browser | `u32` subscription id (LE), flags (reserved, 0), a `Sample` |

#[allow(unused_imports)]
use crate::prelude::*;

pub const STATE: u8 = 0x01;
pub const ECHO: u8 = 0x02;
pub const REPLY: u8 = 0x03;
pub const REQUEST: u8 = 0x10;
pub const HEARTBEAT: u8 = 0x11;
pub const CHUNK: u8 = 0x12;
pub const SAMPLE: u8 = 0x20;

/// What stands before the `Sample` of a [`SAMPLE`] frame.
pub const SAMPLE_HEADER: usize = 6;

fn joined(tag: u8, head: &[u8], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + head.len() + body.len());
    out.push(tag);
    out.extend_from_slice(head);
    out.extend_from_slice(body);
    out
}

pub fn tagged(tag: u8, body: &[u8]) -> Vec<u8> {
    joined(tag, &[], body)
}

pub fn with_id(tag: u8, id: u32, body: &[u8]) -> Vec<u8> {
    joined(tag, &id.to_le_bytes(), body)
}

/// For subscription `id`.
pub fn sample(id: u32, body: &[u8]) -> Vec<u8> {
    let [a, b, c, d] = id.to_le_bytes();
    joined(SAMPLE, &[a, b, c, d, 0], body)
}

/// The id after the tag.
pub fn read_id(frame: &[u8]) -> Option<u32> {
    let bytes: [u8; 4] = frame.get(1..5)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A page with an older package meets a newer gateway.
    #[test]
    fn a_frame_keeps_its_bytes() {
        let tags = [STATE, ECHO, REPLY, REQUEST, HEARTBEAT, CHUNK, SAMPLE];
        assert_eq!(tags, [0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x20]);
        assert_eq!(tagged(CHUNK, &[8, 9]), [0x12, 8, 9]);
        assert_eq!(with_id(REPLY, 513, &[9]), [0x03, 1, 2, 0, 0, 9]);
        assert_eq!(sample(7, &[9]), [0x20, 7, 0, 0, 0, 0, 9]);
        assert_eq!(sample(7, &[]).len(), SAMPLE_HEADER);
        assert_eq!(read_id(&with_id(REQUEST, 513, &[])), Some(513));
        assert_eq!(read_id(&[REPLY, 1]), None);
    }
}
