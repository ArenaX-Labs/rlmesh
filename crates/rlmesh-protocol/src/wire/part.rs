//! Fields are packed in order, each C-contiguous and little-endian, starting at a multiple of 8
//! bytes with zero padding; the stride is rounded up to one too. `bool` is one byte, 0 or 1. A
//! `utf8` field is the only field of its part and cannot be batched. An encoded image is the sole
//! payload of its sample.

#[allow(unused_imports)]
use crate::prelude::*;

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use core::fmt;
use core::time::Duration;

use crate::wire::ids::{ChannelId, ParticipantId};
use crate::wire::path::{MAX_DEPTH, MAX_PATH_LEN, MAX_SEGMENT_LEN, PartPath};

pub const MAX_FIELDS: usize = 16;
pub const MAX_DIMS: usize = 4;
pub const MAX_FIELD_ELEMENTS: u64 = 1 << 26;
pub const MAX_SAMPLE_BYTES: usize = 32 << 20;
/// How much larger than raw an encoded image may be.
pub const MAX_ENCODED_OVERHEAD: usize = 16 << 10;
pub const MAX_TEXT_BYTES: usize = 4096;
pub const MAX_PARTS: usize = 256;
pub const MAX_BATCH: usize = 256;
pub const MAX_CHUNK_ACTIONS: usize = 1024;
pub const MAX_CHUNK_BYTES: usize = 4 << 20;
/// No buffer is sized by a declared shape, only by the bytes received: a limit guards the work a
/// declaration causes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartLimits {
    pub parts: usize,
    pub dims: usize,
    pub elements: u64,
    pub sample_bytes: usize,
    pub depth: usize,
    pub path_bytes: usize,
}

impl PartLimits {
    pub const ROBOT: Self = Self {
        parts: MAX_PARTS,
        dims: MAX_DIMS,
        elements: MAX_FIELD_ELEMENTS,
        sample_bytes: MAX_SAMPLE_BYTES,
        depth: MAX_DEPTH,
        path_bytes: MAX_PATH_LEN,
    };
    /// Its values answer one request: up to the 1 GiB one message carries.
    pub const ENV: Self = Self {
        parts: 4096,
        dims: 8,
        elements: 1 << 30,
        sample_bytes: 1 << 30,
        depth: 32,
        // 32 of the longest segments and what joins them.
        path_bytes: 32 * (MAX_SEGMENT_LEN + 1) - 1,
    };
}

/// Smaller state samples ride the realtime class and are sent every one; larger ones ride bulk and
/// are coalesced.
pub const SMALL_SAMPLE_BYTES: usize = 4 << 10;

/// Wire codes are those of `rlmesh-spaces`' `DType`, with `utf8 = 32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    Bool,
    U8,
    U16,
    U32,
    U64,
    I8,
    I16,
    I32,
    I64,
    F16,
    F32,
    F64,
    Utf8,
}

impl DType {
    pub const ALL: [Self; 13] = [
        Self::Bool,
        Self::U8,
        Self::U16,
        Self::U32,
        Self::U64,
        Self::I8,
        Self::I16,
        Self::I32,
        Self::I64,
        Self::F16,
        Self::F32,
        Self::F64,
        Self::Utf8,
    ];

    /// 0 for `utf8`, which has no fixed size.
    pub fn size(self) -> u64 {
        match self {
            Self::Utf8 => 0,
            Self::Bool | Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 | Self::F16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    pub fn code(self) -> u32 {
        match self {
            Self::Bool => 1,
            Self::U8 => 2,
            Self::U16 => 3,
            Self::U32 => 4,
            Self::U64 => 5,
            Self::I8 => 6,
            Self::I16 => 7,
            Self::I32 => 8,
            Self::I64 => 9,
            Self::F16 => 10,
            Self::F32 => 11,
            Self::F64 => 12,
            Self::Utf8 => 32,
        }
    }

    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.code() == code)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::U8 => "uint8",
            Self::U16 => "uint16",
            Self::U32 => "uint32",
            Self::U64 => "uint64",
            Self::I8 => "int8",
            Self::I16 => "int16",
            Self::I32 => "int32",
            Self::I64 => "int64",
            Self::F16 => "float16",
            Self::F32 => "float32",
            Self::F64 => "float64",
            Self::Utf8 => "utf8",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.name() == name)
    }

    pub fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::F32 | Self::F64)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FieldSpec {
    pub name: String,
    pub dtype: DType,
    /// Empty is a scalar.
    pub shape: Vec<u32>,
    /// Empty when unitless.
    pub unit: String,
    /// Empty unless the field is a rotation.
    pub rotation: String,
}

impl FieldSpec {
    pub fn new(name: impl Into<String>, dtype: DType, shape: &[u32]) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape: shape.to_vec(),
            unit: String::new(),
            rotation: String::new(),
        }
    }

    /// `None` on overflow.
    pub fn elements(&self) -> Option<u64> {
        self.shape
            .iter()
            .try_fold(1_u64, |n, d| n.checked_mul(u64::from(*d)))
    }

    /// `None` on overflow; 0 for `utf8`.
    pub fn byte_len(&self) -> Option<u64> {
        self.elements()?.checked_mul(self.dtype.size())
    }

    /// `(height, width)` of a `u8` `[H, W, 3]` image.
    pub fn rgb8_dims(&self) -> Option<(u32, u32)> {
        match (self.dtype, self.shape.as_slice()) {
            (DType::U8, [h, w, 3]) if *h > 0 && *w > 0 => Some((*h, *w)),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Layout {
    Packed {
        offsets: Vec<usize>,
        lens: Vec<usize>,
        /// Rounded up to a multiple of 8.
        stride: usize,
    },
    /// The payload is the text, of any length up to `MAX_TEXT_BYTES`.
    Text,
}

fn round8(n: usize) -> Option<usize> {
    n.checked_add(7).map(|n| n & !7)
}

impl Layout {
    pub fn of(fields: &[FieldSpec]) -> Result<Self, String> {
        Self::within(fields, &PartLimits::ROBOT)
    }

    pub fn within(fields: &[FieldSpec], limits: &PartLimits) -> Result<Self, String> {
        if fields.is_empty() {
            return Err("no fields".into());
        }
        if fields.len() > MAX_FIELDS {
            return Err(format!("{} fields (at most {MAX_FIELDS})", fields.len()));
        }
        let mut seen = Vec::with_capacity(fields.len());
        for field in fields {
            if seen.contains(&field.name.as_str()) {
                return Err(format!("field {:?} is declared twice", field.name));
            }
            seen.push(field.name.as_str());
            if field.shape.len() > limits.dims {
                return Err(format!(
                    "field {:?} has {} dims (at most {})",
                    field.name,
                    field.shape.len(),
                    limits.dims
                ));
            }
            if field.shape.contains(&0) {
                return Err(format!("field {:?} has a zero dimension", field.name));
            }
            if field.elements().is_none_or(|n| n > limits.elements) {
                return Err(format!(
                    "field {:?} has more than {} elements",
                    field.name, limits.elements
                ));
            }
        }
        if fields.iter().any(|f| f.dtype == DType::Utf8) {
            return match fields {
                [field] if field.shape.is_empty() => Ok(Self::Text),
                [_] => Err("a utf8 field is a scalar".into()),
                _ => Err("utf8 is only allowed as the single field of a part".into()),
            };
        }
        let mut offsets = Vec::with_capacity(fields.len());
        let mut lens = Vec::with_capacity(fields.len());
        let mut end = 0_usize;
        for field in fields {
            let len = field
                .byte_len()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| format!("field {:?} is too large", field.name))?;
            let offset = round8(end).ok_or("too large")?;
            offsets.push(offset);
            lens.push(len);
            end = offset.checked_add(len).ok_or("too large")?;
        }
        let stride = round8(end).ok_or("too large")?;
        if stride > limits.sample_bytes {
            return Err(format!(
                "a value of {stride} bytes is over the {}-byte cap",
                limits.sample_bytes
            ));
        }
        Ok(Self::Packed {
            offsets,
            lens,
            stride,
        })
    }

    /// `None` for text.
    pub fn stride(&self) -> Option<usize> {
        match self {
            Self::Packed { stride, .. } => Some(*stride),
            Self::Text => None,
        }
    }

    pub fn field(&self, i: usize) -> Option<core::ops::Range<usize>> {
        match self {
            Self::Packed { offsets, lens, .. } => {
                let (offset, len) = (*offsets.get(i)?, *lens.get(i)?);
                Some(offset..offset + len)
            }
            Self::Text => None,
        }
    }

    /// Without the padding the stride puts after the last field; `None` for text.
    pub fn unpadded(&self) -> Option<usize> {
        match self {
            Self::Packed { offsets, lens, .. } => Some(offsets.last()? + lens.last()?),
            Self::Text => None,
        }
    }

    /// A value that ends at its last field gets the stride's padding; any other is returned as it
    /// is, for `check_payload` to judge.
    pub fn pad<'a>(&self, value: &'a [u8]) -> Cow<'a, [u8]> {
        match self.stride() {
            Some(stride) if value.len() < stride && self.unpadded() == Some(value.len()) => {
                let mut padded = Vec::with_capacity(stride);
                padded.extend_from_slice(value);
                padded.resize(stride, 0);
                Cow::Owned(padded)
            }
            _ => Cow::Borrowed(value),
        }
    }

    pub fn pack(&self, fields: &[&[u8]]) -> Result<Vec<u8>, String> {
        match self {
            Self::Text => match fields {
                [text] => Ok(text.to_vec()),
                _ => Err(format!("{} fields for a text value", fields.len())),
            },
            Self::Packed {
                offsets,
                lens,
                stride,
            } => {
                if fields.len() != offsets.len() {
                    return Err(format!(
                        "{} fields, declared {}",
                        fields.len(),
                        offsets.len()
                    ));
                }
                let mut out = vec![0_u8; *stride];
                for (i, bytes) in fields.iter().enumerate() {
                    if bytes.len() != lens[i] {
                        return Err(format!(
                            "field {i} is {} bytes, declared {}",
                            bytes.len(),
                            lens[i]
                        ));
                    }
                    out[offsets[i]..offsets[i] + lens[i]].copy_from_slice(bytes);
                }
                Ok(out)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Encoding {
    Raw,
    /// One baseline JPEG of a `u8` `[H, W, 3]` image.
    Jpeg {
        /// 1-100.
        quality: u8,
    },
}

impl Encoding {
    pub fn wire_name(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Jpeg { .. } => "jpeg",
        }
    }
}

/// A higher class is never queued behind a lower one: the session maps them to separate transport
/// sessions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ChannelPriority {
    /// Session control, and chunks of `priority: control` parts.
    Control,
    /// Small state samples, chunks, `_applied`.
    Realtime,
    /// Tactile, small custom kinds, events, history replies.
    Data,
    /// Cameras, depth, large custom kinds.
    Bulk,
}

impl ChannelPriority {
    pub fn name(self) -> &'static str {
        match self {
            Self::Control => "control",
            Self::Realtime => "realtime",
            Self::Data => "data",
            Self::Bulk => "bulk",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Control, Self::Realtime, Self::Data, Self::Bulk]
            .into_iter()
            .find(|p| p.name() == name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MergePolicy {
    /// Keep committed actions before `replace_from`, replace from there on.
    Replace,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FieldLimit {
    pub field: String,
    /// One (broadcast) or one per element; empty with `max_norm`.
    pub low: Vec<f64>,
    pub high: Vec<f64>,
    /// On a delta translation or rotation vector.
    pub max_norm: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CommandSpec {
    pub mode: String,
    pub fields: Vec<FieldSpec>,
    /// The edge clamps to them.
    pub limits: Vec<FieldLimit>,
    /// `stop`, `hold`, or any other identifier its firmware implements: passed to the robot
    /// uninterpreted.
    pub safe_behavior: String,
    /// The robot's hold allowance once valid coverage ends.
    pub hold_max: Duration,
    /// The edge's cap on a chunk's life from receipt.
    pub max_action_age: Duration,
    /// The largest error, on either end's clock mapping, the edge takes chunks under.
    pub max_clock_error: Duration,
    pub merge: MergePolicy,
    /// `current` or `target` (delta modes).
    pub reference: String,
    pub group: Option<String>,
    /// Commands snap to 0 or 1 at 0.5.
    pub binary: bool,
    /// During Hold, repeat the last dispatched target (position-type modes); otherwise run the safe
    /// behaviour.
    pub hold_last: bool,
    /// While the commanding lease is held, keep applying the last target with no age expiry and no
    /// wait. Only on a mode that holds its target.
    pub latch: bool,
}

impl CommandSpec {
    pub const DEFAULT_HOLD_MAX: Duration = Duration::from_millis(100);
    pub const DEFAULT_MAX_ACTION_AGE: Duration = Duration::from_millis(200);
    pub const MIN_DEFAULT_MAX_CLOCK_ERROR: Duration = Duration::from_millis(5);

    /// A quarter of `max_action_age`, at least `MIN_DEFAULT_MAX_CLOCK_ERROR`.
    pub fn default_max_clock_error(max_action_age: Duration) -> Duration {
        (max_action_age / 4).max(Self::MIN_DEFAULT_MAX_CLOCK_ERROR)
    }

    /// Each action is dispatched at most once, and Hold dispatches nothing.
    pub fn is_delta(&self) -> bool {
        self.mode == "delta"
    }

    pub fn layout(&self) -> Result<Layout, String> {
        Layout::of(&self.fields)
    }

    pub fn limit(&self, name: &str) -> Option<&FieldLimit> {
        self.limits.iter().find(|l| l.field == name)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SendPolicy {
    /// Newest wins; `None`: every sample.
    pub hz: Option<f64>,
    pub max_mbps: Option<f64>,
}

impl SendPolicy {
    /// Parses `"every"`, `"latest(hz=10)"`, `"latest(max_mbps=8)"` or
    /// `"latest(hz=10, max_mbps=8)"`.
    pub fn parse(send: &str) -> Result<Self, String> {
        let send = send.trim();
        if send == "every" {
            return Ok(Self::default());
        }
        let args = send
            .strip_prefix("latest(")
            .and_then(|rest| rest.strip_suffix(')'))
            .ok_or_else(|| format!("send {send:?}: expected every or latest(...)"))?;
        let mut policy = Self::default();
        for arg in args.split(',').map(str::trim).filter(|a| !a.is_empty()) {
            let (key, value) = arg
                .split_once('=')
                .ok_or_else(|| format!("send {send:?}: {arg:?} is not key=value"))?;
            let value: f64 = value
                .trim()
                .parse()
                .ok()
                .filter(|v: &f64| v.is_finite() && *v > 0.0)
                .ok_or_else(|| format!("send {send:?}: {key} must be finite and positive"))?;
            match key.trim() {
                "hz" if policy.hz.is_none() => policy.hz = Some(value),
                "max_mbps" if policy.max_mbps.is_none() => policy.max_mbps = Some(value),
                other => return Err(format!("send {send:?}: unexpected {other:?}")),
            }
        }
        if policy == Self::default() {
            return Err(format!("send {send:?}: latest() needs hz or max_mbps"));
        }
        Ok(policy)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PartSpec {
    pub path: PartPath,
    /// A core kind or `ns/name`; opaque below the binder.
    pub kind: String,
    /// Never reused within the session.
    pub channel: ChannelId,
    /// Commandable parts only.
    pub applied_channel: Option<ChannelId>,
    pub fields: Vec<FieldSpec>,
    /// 0 for events.
    pub hz: f64,
    pub send: String,
    pub frame: String,
    /// Joint names.
    pub names: Vec<String>,
    pub encoding: Encoding,
    pub max_age: Option<Duration>,
    pub command: Option<CommandSpec>,
    /// Everything else the declaration carried (`doc`, `range`, `x_*`).
    pub attrs: BTreeMap<String, String>,
    pub priority: ChannelPriority,
    pub owner: ParticipantId,
    /// Text, reward, success: reliable, never decimated.
    pub event: bool,
    /// A consumer must implement these to use the part.
    pub requires: Vec<String>,
    /// Commandable parts only.
    pub control_hz: f64,
}

impl PartSpec {
    /// `robot:path`.
    pub fn qualified(&self) -> String {
        format!("{}:{}", self.owner, self.path)
    }

    pub fn stream(&self) -> Result<StreamSpec, String> {
        Ok(StreamSpec {
            channel: self.channel,
            owner: self.owner.clone(),
            path: self.path.to_string(),
            layout: Layout::of(&self.fields)?,
            fields: self.fields.clone(),
            encoding: self.encoding,
            priority: self.priority,
            event: self.event,
            max_age: self.max_age,
            applied: false,
        })
    }

    pub fn applied_stream(&self) -> Option<Result<StreamSpec, String>> {
        let (command, channel) = (self.command.as_ref()?, self.applied_channel?);
        Some(command.layout().map(|layout| StreamSpec {
            channel,
            owner: self.owner.clone(),
            path: self.path.applied(),
            layout,
            fields: command.fields.clone(),
            encoding: Encoding::Raw,
            priority: ChannelPriority::Realtime,
            event: false,
            max_age: None,
            applied: true,
        }))
    }

    /// At least 1 ns.
    pub fn control_period(&self) -> Duration {
        if self.control_hz.is_finite() && self.control_hz > 0.0 {
            Duration::from_secs_f64(1.0 / self.control_hz).max(Duration::from_nanos(1))
        } else {
            Duration::from_millis(1)
        }
    }

    /// `every` when it does not parse.
    pub fn send_policy(&self) -> SendPolicy {
        SendPolicy::parse(&self.send).unwrap_or_default()
    }
}

impl fmt::Display for PartSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {}/{} ({}) @{}Hz {}",
            self.channel,
            self.owner,
            self.path,
            self.kind,
            self.hz,
            self.priority.name()
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreamSpec {
    pub channel: ChannelId,
    pub owner: ParticipantId,
    /// Under `d/{owner}/`: `arm`, `arm/_applied`.
    pub path: String,
    pub fields: Vec<FieldSpec>,
    pub layout: Layout,
    pub encoding: Encoding,
    pub priority: ChannelPriority,
    pub event: bool,
    pub max_age: Option<Duration>,
    pub applied: bool,
}

impl StreamSpec {
    pub fn qualified(&self) -> String {
        format!("{}:{}", self.owner, self.path)
    }

    pub fn batchable(&self) -> bool {
        self.encoding == Encoding::Raw && matches!(self.layout, Layout::Packed { .. })
    }

    /// Every sample payload gets this check before any view of it.
    pub fn check_payload(&self, payload: &[u8]) -> Result<(), String> {
        match (&self.layout, self.encoding) {
            (Layout::Text, _) => {
                if payload.len() > MAX_TEXT_BYTES {
                    return Err(format!(
                        "{} bytes of text (at most {MAX_TEXT_BYTES})",
                        payload.len()
                    ));
                }
                core::str::from_utf8(payload).map_err(|err| format!("not UTF-8: {err}"))?;
                Ok(())
            }
            (Layout::Packed { stride, .. }, Encoding::Jpeg { .. }) => {
                if payload.is_empty() || payload.len() > stride + MAX_ENCODED_OVERHEAD {
                    return Err(format!(
                        "an encoded image of {} bytes (raw {stride})",
                        payload.len()
                    ));
                }
                Ok(())
            }
            (layout @ Layout::Packed { stride, .. }, Encoding::Raw) => {
                if payload.len() != *stride {
                    return Err(format!("{} bytes, stride {stride}", payload.len()));
                }
                check_bools(&self.fields, layout, payload)
            }
        }
    }
}

pub fn check_bools(fields: &[FieldSpec], layout: &Layout, value: &[u8]) -> Result<(), String> {
    for (i, field) in fields.iter().enumerate() {
        if field.dtype != DType::Bool {
            continue;
        }
        let range = layout.field(i).ok_or("layout mismatch")?;
        if value
            .get(range)
            .is_none_or(|bytes| bytes.iter().any(|b| *b > 1))
        {
            return Err(format!(
                "field {:?} has a bool other than 0 or 1",
                field.name
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests;
