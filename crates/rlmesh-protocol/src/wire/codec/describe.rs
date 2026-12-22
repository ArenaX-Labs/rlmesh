//! What a pair env answers a describe with, and how large it may be.
//!
//! A description is the one reply a driver reads before it knows anything of the env. A repeated
//! field of two bytes on the wire takes hundreds in memory, so it is counted before any of it is
//! decoded.

use super::convert::{clock_mode_from_pb, clock_mode_to_pb};
use super::part::{part_to_pb, part_within};
use super::pb;
use crate::prelude::*;

use bytes::Buf;
use prost::Message as _;
use prost::encoding::{DecodeContext, WireType, decode_key, decode_varint, skip_field};

use crate::wire::error::WireError;
use crate::wire::lockstep::LockstepDescription;
use crate::wire::part::PartLimits;

/// The largest description, encoded.
pub const MAX_DESCRIPTION_BYTES: usize = 16 << 20;
/// The most parts, fields, names, attributes, limits and required features a description lists, all
/// counted together.
pub const MAX_DESCRIPTION_ENTRIES: usize = 1 << 16;

/// The repeated fields of a message, each with those of what it holds.
struct Repeated(&'static [(u32, Repeated)]);

const NONE: Repeated = Repeated(&[]);
const COMMAND: Repeated = Repeated(&[(2, NONE), (3, NONE)]);
const PART: Repeated = Repeated(&[(5, NONE), (9, NONE), (13, COMMAND), (14, NONE), (18, NONE)]);
const DESCRIPTION: Repeated = Repeated(&[(1, PART), (8, NONE)]);

/// `buf` up to where `end` bytes are left: calls `each` with every length-delimited field's tag and
/// the bytes left after it, which it leaves `buf` at.
fn fields<B: Buf>(
    buf: &mut B,
    end: usize,
    each: &mut dyn FnMut(&mut B, u32, usize) -> Result<(), WireError>,
) -> Result<(), WireError> {
    let cut = || WireError::malformed("description", "a field past the end");
    while buf.remaining() > end {
        let (tag, wire) = decode_key(buf)?;
        if wire != WireType::LengthDelimited {
            skip_field(wire, tag, buf, DecodeContext::default())?;
            continue;
        }
        let len = usize::try_from(decode_varint(buf)?).map_err(|_| cut())?;
        let after = buf.remaining().checked_sub(len).filter(|&at| at >= end);
        let after = after.ok_or_else(cut)?;
        each(buf, tag, after)?;
        buf.advance(buf.remaining() - after);
    }
    if buf.remaining() < end {
        return Err(cut());
    }
    Ok(())
}

fn count<B: Buf>(
    buf: &mut B,
    end: usize,
    known: &Repeated,
    entries: &mut usize,
) -> Result<(), WireError> {
    fields(buf, end, &mut |buf, tag, after| {
        if let Some((_, inner)) = known.0.iter().find(|(t, _)| *t == tag) {
            *entries += 1;
            if *entries > MAX_DESCRIPTION_ENTRIES {
                return Err(WireError::malformed(
                    "description",
                    format!(
                        "more than {MAX_DESCRIPTION_ENTRIES} parts, fields, names and attributes"
                    ),
                ));
            }
            // What repeats nothing may be a string: no message to walk.
            if !inner.0.is_empty() {
                count(buf, after, inner, entries)?;
            }
        }
        Ok(())
    })
}

/// What of a reply's descriptions was counted so far. Protobuf merges a message that comes twice,
/// so the limits hold for all of them together.
#[derive(Default)]
struct Size {
    bytes: usize,
    entries: usize,
}

fn check<B: Buf>(buf: &mut B, end: usize, size: &mut Size) -> Result<(), WireError> {
    size.bytes += buf.remaining() - end;
    if size.bytes > MAX_DESCRIPTION_BYTES {
        return Err(WireError::malformed(
            "description",
            format!("{} bytes (at most {MAX_DESCRIPTION_BYTES})", size.bytes),
        ));
    }
    count(buf, end, &DESCRIPTION, &mut size.entries)
}

/// Checks the description in the encoded pair reply `buf`, when it holds one.
pub(super) fn check_reply(mut buf: impl Buf) -> Result<(), WireError> {
    let mut size = Size::default();
    fields(&mut buf, 0, &mut |buf, tag, after| match tag {
        20 => fields(buf, after, &mut |buf, tag, after| match tag {
            6 => check(buf, after, &mut size),
            _ => Ok(()),
        }),
        _ => Ok(()),
    })
}

/// Checks a description an env is about to serve as every driver checks it.
///
/// # Errors
/// [`WireError`] naming the limit it is over.
pub fn check_description(description: &LockstepDescription) -> Result<(), WireError> {
    let encoded = description_to_pb(description).encode_to_vec();
    check(&mut encoded.as_slice(), 0, &mut Size::default())
}

pub(super) fn description_to_pb(d: &LockstepDescription) -> pb::LockstepDescription {
    pb::LockstepDescription {
        parts: d.parts.iter().map(part_to_pb).collect(),
        spec_version: d.spec_version,
        clocks: d
            .clocks
            .iter()
            .map(|c| clock_mode_to_pb(*c) as i32)
            .collect(),
        chunk_ticks: d.chunk_ticks,
        tick_hz: d.tick_hz,
        lanes: d.lanes,
        requires: d.requires.clone(),
    }
}

pub(super) fn description_from_pb(
    d: pb::LockstepDescription,
) -> Result<LockstepDescription, WireError> {
    Ok(LockstepDescription {
        parts: d
            .parts
            .into_iter()
            .map(|part| part_within(part, &PartLimits::ENV))
            .collect::<Result<_, _>>()?,
        spec_version: d.spec_version,
        clocks: d
            .clocks
            .into_iter()
            .filter(|&raw| raw != pb::ClockMode::Unspecified as i32)
            .filter_map(|raw| clock_mode_from_pb(raw).ok())
            .collect(),
        chunk_ticks: d.chunk_ticks,
        tick_hz: d.tick_hz,
        lanes: d.lanes,
        requires: d.requires,
    })
}
