#![allow(unsafe_code)]
use crate::abi::{
    sizing,
    status::{CapiError, RLMeshStatus, guard},
};
use crate::codec::RLMeshBytes;
use crate::ffi;
use crate::value::handle::write_out;
use rlmesh::clock::{
    ClockKind, ClockSummary, EnvTransport, PerTickReason, Span, Stepped, TransportKind,
};
use std::ffi::{CStr, c_char};

const STEPPED: i32 = 1;
const WALL: i32 = 2;

const PLAYS: i32 = 1;
const PER_TICK: i32 = 2;
const MIXED: i32 = 3;

/// The reasons in `RLMeshPerTickReason` order, whose values start at 1.
const REASONS: [(PerTickReason, &CStr); 8] = [
    (PerTickReason::Switch, c"switch"),
    (PerTickReason::EnvCannotPlay, c"env_cannot_play"),
    (PerTickReason::ReplansEveryTick, c"replans_every_tick"),
    (PerTickReason::Undeclared, c"undeclared"),
    (PerTickReason::ReachesEnv, c"reaches_env"),
    (PerTickReason::TransformsActions, c"transforms_actions"),
    (PerTickReason::TimeCap, c"time_cap"),
    (PerTickReason::Unseeded, c"unseeded"),
];

fn reason(value: i32) -> Option<(PerTickReason, &'static CStr)> {
    usize::try_from(value)
        .ok()
        .and_then(|value| value.checked_sub(1))
        .and_then(|index| REASONS.get(index))
        .copied()
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshClockSpan {
    pub kind: i32,
    pub ticks: u32,
    pub seconds: f64,
}
impl RLMeshClockSpan {
    fn read(self, name: &str) -> Result<Option<Span>, CapiError> {
        match self.kind {
            1 => Ok(None),
            2 => Ok(Some(Span::Ticks(self.ticks))),
            // Parsed as text so the facade decides which times are accepted.
            3 => format!("{}s", self.seconds)
                .parse::<Span>()
                .map(Some)
                .map_err(|err| CapiError::invalid_arg(format!("{name}: {err}"))),
            _ => Err(CapiError::invalid_arg(format!(
                "{name} has an invalid clock span kind"
            ))),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshClock {
    pub struct_size: usize,
    pub replan_every: RLMeshClockSpan,
    pub latency: RLMeshClockSpan,
    pub tick_hz: f64,
    pub kind: i32,
    pub has_tick_hz: bool,
    pub _reserved: [u8; 3],
}
pub(crate) unsafe fn read(ptr: *const RLMeshClock) -> Result<Option<Stepped>, CapiError> {
    let Some(c) = (unsafe { sizing::read(ptr, "RLMeshClock") })? else {
        return Ok(None);
    };
    if c._reserved != [0; 3] {
        return Err(CapiError::type_error("reserved clock bytes must be zero"));
    }
    if c.kind != STEPPED {
        return Err(CapiError::invalid_arg("invalid or unsupported clock kind"));
    }
    let mut clock = rlmesh::Clock::stepped();
    if let Some(every) = c.replan_every.read("replan_every")? {
        clock = clock.replan_every(every);
    }
    if let Some(latency) = c.latency.read("latency")? {
        clock = clock.latency(latency);
    }
    if let Some(tick_hz) = crate::ffi::given(c.has_tick_hz, c.tick_hz) {
        clock = clock.tick_hz(tick_hz);
    }
    Ok(Some(clock))
}
unsafe fn required(ptr: *const RLMeshClock) -> Result<Stepped, CapiError> {
    unsafe { read(ptr) }?.ok_or_else(|| CapiError::invalid_arg("null clock"))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_clock_equals(
    a: *const RLMeshClock,
    b: *const RLMeshClock,
    out: *mut bool,
) -> RLMeshStatus {
    guard(|| unsafe {
        /* SAFETY: the FFI caller supplies live input structs and valid writable output storage for this call. */
        write_out(out, { required(a) }? == { required(b) }?)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_clock_repr(
    ptr: *const RLMeshClock,
    out: *mut RLMeshBytes,
) -> RLMeshStatus {
    guard(|| ffi::bytes(out, unsafe { required(ptr) }?.to_string()))
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_clock_kind_str(kind: i32) -> *const c_char {
    match kind {
        STEPPED => c"stepped".as_ptr(),
        WALL => c"wall".as_ptr(),
        _ => std::ptr::null(),
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshEnvTransport {
    pub struct_size: usize,
    pub plays: u64,
    pub played_ticks: u64,
    pub stepped_ticks: u64,
    pub kind: i32,
    pub reason: i32,
    pub has_reason: bool,
    pub _reserved: [u8; 7],
}
impl RLMeshEnvTransport {
    pub(crate) fn from_core(transport: &EnvTransport) -> Self {
        let reason = transport
            .reason()
            .and_then(|why| REASONS.iter().position(|(known, _)| *known == why));
        Self {
            struct_size: std::mem::size_of::<Self>(),
            plays: transport.plays,
            played_ticks: transport.played_ticks,
            stepped_ticks: transport.stepped_ticks,
            kind: match transport.kind {
                TransportKind::Plays => PLAYS,
                TransportKind::PerTick(_) => PER_TICK,
                _ => MIXED,
            },
            reason: reason.map_or(0, |index| index as i32 + 1),
            has_reason: reason.is_some(),
            _reserved: [0; 7],
        }
    }
    unsafe fn read(ptr: *const Self) -> Result<Option<EnvTransport>, CapiError> {
        let Some(t) = (unsafe { sizing::read(ptr, "RLMeshEnvTransport") })? else {
            return Ok(None);
        };
        let kind = match (t.kind, t.has_reason) {
            (PLAYS, false) => TransportKind::Plays,
            (MIXED, false) => TransportKind::Mixed,
            (PER_TICK, true) => TransportKind::PerTick(
                reason(t.reason)
                    .ok_or_else(|| CapiError::invalid_arg("invalid per-tick reason"))?
                    .0,
            ),
            (PLAYS | MIXED | PER_TICK, _) => {
                return Err(CapiError::invalid_arg(
                    "an env transport has a reason exactly when its kind is per tick",
                ));
            }
            _ => return Err(CapiError::invalid_arg("invalid transport kind")),
        };
        let mut transport = EnvTransport::new(kind);
        transport.plays = t.plays;
        transport.played_ticks = t.played_ticks;
        transport.stepped_ticks = t.stepped_ticks;
        Ok(Some(transport))
    }
    unsafe fn required(ptr: *const Self) -> Result<EnvTransport, CapiError> {
        unsafe { Self::read(ptr) }?.ok_or_else(|| CapiError::invalid_arg("null env transport"))
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_env_transport_equals(
    a: *const RLMeshEnvTransport,
    b: *const RLMeshEnvTransport,
    out: *mut bool,
) -> RLMeshStatus {
    guard(|| unsafe {
        /* SAFETY: the FFI caller supplies live input structs and valid writable output storage for this call. */
        write_out(
            out,
            { RLMeshEnvTransport::required(a) }? == { RLMeshEnvTransport::required(b) }?,
        )
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_env_transport_str(
    ptr: *const RLMeshEnvTransport,
    out: *mut RLMeshBytes,
) -> RLMeshStatus {
    guard(|| {
        ffi::bytes(
            out,
            unsafe { RLMeshEnvTransport::required(ptr) }?.to_string(),
        )
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_transport_kind_str(kind: i32) -> *const c_char {
    match kind {
        PLAYS => c"plays".as_ptr(),
        PER_TICK => c"per_tick".as_ptr(),
        MIXED => c"mixed".as_ptr(),
        _ => std::ptr::null(),
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_per_tick_reason_str(value: i32) -> *const c_char {
    reason(value).map_or(std::ptr::null(), |(_, text)| text.as_ptr())
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshClockSummary {
    pub struct_size: usize,
    pub tick_hz: f64,
    pub note: *const c_char,
    pub transport: *const RLMeshEnvTransport,
    pub kind: i32,
    pub replan_every: u32,
    pub model_chunk: u32,
    pub env_chunk: u32,
    pub latency: u32,
    pub has_tick_hz: bool,
    pub tick_hz_given: bool,
    pub has_model_chunk: bool,
    pub _reserved: [u8; 1],
}
impl RLMeshClockSummary {
    /// `note` and `transport` are the storage the result lends the struct.
    pub(crate) fn from_core(
        clock: &ClockSummary,
        note: Option<&CStr>,
        transport: Option<&RLMeshEnvTransport>,
    ) -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            tick_hz: clock.tick_hz.unwrap_or_default(),
            note: note.map_or(std::ptr::null(), CStr::as_ptr),
            transport: transport.map_or(std::ptr::null(), std::ptr::from_ref),
            kind: match clock.kind {
                ClockKind::Stepped => STEPPED,
                ClockKind::Wall => WALL,
            },
            replan_every: clock.replan_every,
            model_chunk: clock.model_chunk.unwrap_or_default(),
            env_chunk: clock.env_chunk,
            latency: clock.latency,
            has_tick_hz: clock.tick_hz.is_some(),
            tick_hz_given: clock.tick_hz_given,
            has_model_chunk: clock.model_chunk.is_some(),
            _reserved: [0; 1],
        }
    }
    pub(crate) unsafe fn read(ptr: *const Self) -> Result<Option<ClockSummary>, CapiError> {
        let Some(c) = (unsafe { sizing::read(ptr, "RLMeshClockSummary") })? else {
            return Ok(None);
        };
        Ok(Some(ClockSummary {
            kind: match c.kind {
                STEPPED => ClockKind::Stepped,
                WALL => ClockKind::Wall,
                _ => return Err(CapiError::invalid_arg("invalid clock kind")),
            },
            tick_hz: c.has_tick_hz.then_some(c.tick_hz),
            tick_hz_given: c.tick_hz_given,
            replan_every: c.replan_every,
            model_chunk: c.has_model_chunk.then_some(c.model_chunk),
            env_chunk: c.env_chunk,
            latency: c.latency,
            note: unsafe { ffi::text(c.note) }?,
            transport: unsafe { RLMeshEnvTransport::read(c.transport) }?,
        }))
    }
    unsafe fn required(ptr: *const Self) -> Result<ClockSummary, CapiError> {
        unsafe { Self::read(ptr) }?.ok_or_else(|| CapiError::invalid_arg("null clock summary"))
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_clock_summary_equals(
    a: *const RLMeshClockSummary,
    b: *const RLMeshClockSummary,
    out: *mut bool,
) -> RLMeshStatus {
    guard(|| unsafe {
        /* SAFETY: the FFI caller supplies live input structs and valid writable output storage for this call. */
        write_out(
            out,
            { RLMeshClockSummary::required(a) }? == { RLMeshClockSummary::required(b) }?,
        )
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_clock_summary_str(
    ptr: *const RLMeshClockSummary,
    out: *mut RLMeshBytes,
) -> RLMeshStatus {
    guard(|| {
        ffi::bytes(
            out,
            unsafe { RLMeshClockSummary::required(ptr) }?.to_string(),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_tick_reasons_keep_the_facade_names_and_survive_the_struct() {
        for (index, (why, text)) in REASONS.iter().enumerate() {
            assert_eq!(text.to_str(), Ok(why.code()));
            let mut transport = EnvTransport::new(TransportKind::PerTick(*why));
            transport.stepped_ticks = 7;
            let raw = RLMeshEnvTransport::from_core(&transport);
            assert_eq!((raw.has_reason, raw.reason), (true, index as i32 + 1));
            // SAFETY: a live sized struct.
            assert_eq!(
                unsafe { RLMeshEnvTransport::read(&raw) }.ok(),
                Some(Some(transport))
            );
        }
        assert!(rlmesh_per_tick_reason_str(0).is_null());
        assert!(rlmesh_per_tick_reason_str(9).is_null());
    }

    #[test]
    fn a_span_in_seconds_follows_the_facade_time_rule() {
        let span = |seconds| RLMeshClockSpan {
            kind: 3,
            ticks: 0,
            seconds,
        };
        assert_eq!(
            span(0.1).read("latency").ok(),
            Some(Some(Span::Time(std::time::Duration::from_millis(100))))
        );
        for seconds in [-1.0, 1e-12, f64::NAN, f64::INFINITY] {
            let refused = span(seconds).read("latency").err().map(|err| err.message);
            assert!(
                refused
                    .as_deref()
                    .is_some_and(|m| m.starts_with("latency: ")),
                "{seconds}: {refused:?}"
            );
        }
    }
}
