//! The host normalises the map a robot authored, so that every peer sees one declaration.

#[allow(unused_imports)]
use crate::prelude::*;

use alloc::collections::BTreeMap;
use core::time::Duration;

use crate::wire::part::{Encoding, FieldSpec, PartLimits, PartSpec};
use crate::wire::version::SPEC_VERSION;
use crate::wire::{CtlError, CtlStatus, Fingerprint, ParticipantId};
use serde_json::{Value, json};

use crate::spec::canonical;

mod check;
mod decl;
mod part;

use check::invalid;
pub(crate) use decl::{FieldDecl, Ordered};
use part::{PartDecl, part};

const MAX_NAME_LEN: usize = 64;
const MAX_ELEMENT_NAME_LEN: usize = 128;
const MAX_JOINTS: u32 = 1024;
const MAX_HZ: f64 = 10_000.0;
const MAX_MS: f64 = 60_000.0;
const MAX_DOC_LEN: usize = 4096;

pub mod attrs {
    pub const CHILD: &str = "child";
    /// The frame a wrench's torque is taken about, when not `frame`.
    pub const POINT: &str = "point";
    /// A gripper's closed and open widths, in metres.
    pub const WIDTH_M: &str = "width_m";
    pub const MOUNT: &str = "mount";
    /// By field, in the part's own unit.
    pub const RANGE: &str = "range";
    pub const FOV_DEG: &str = "fov_deg";
    pub const INTRINSICS: &str = "intrinsics";
    pub const GAINS: &str = "gains";
    pub const LAYOUT: &str = "layout";
    pub const DOC: &str = "doc";
    pub const ENV_TAGS: &str = "env_tags";
    pub const GYM_KEY: &str = "gym_key";
    pub const GYM_ENV: &str = "gym_env";
    pub const PASS_THROUGH: [&str; 3] = [ENV_TAGS, GYM_KEY, GYM_ENV];
}

/// Only the keys, unchecked: [`normalise`] validates them.
pub fn authored_paths(robot_json: &str) -> Result<Vec<String>, CtlError> {
    let mut de = serde_json::Deserializer::from_str(robot_json);
    let map: Ordered<serde::de::IgnoredAny> = serde_path_to_error::deserialize(&mut de)
        .map_err(|err| CtlError::new(CtlStatus::InvalidRequest, format!("robot map: {err}")))?;
    de.end()
        .map_err(|err| CtlError::new(CtlStatus::InvalidRequest, format!("robot map: {err}")))?;
    Ok(map.0.into_iter().map(|(path, _)| path).collect())
}

fn check_spec_version(declared: u32, own: u32) -> Result<(), CtlError> {
    if declared == 0 {
        return Err(CtlError::new(
            CtlStatus::Incompatible,
            "kind table version 0: versions start at 1",
        ));
    }
    if declared > own {
        return Err(CtlError::new(
            CtlStatus::Incompatible,
            format!(
                "kind table version {declared} is newer than this host's {own}: upgrade the host"
            ),
        ));
    }
    Ok(())
}

/// Channel ids stay zero: the authority assigns them.
pub fn normalise(
    robot: &ParticipantId,
    spec_version: u32,
    robot_json: &str,
) -> Result<Vec<PartSpec>, CtlError> {
    normalise_within(robot, spec_version, robot_json, &PartLimits::ROBOT)
}

pub fn normalise_within(
    robot: &ParticipantId,
    spec_version: u32,
    robot_json: &str,
    limits: &PartLimits,
) -> Result<Vec<PartSpec>, CtlError> {
    check_spec_version(spec_version, SPEC_VERSION)?;
    let mut de = serde_json::Deserializer::from_str(robot_json);
    let map: Ordered<PartDecl> = serde_path_to_error::deserialize(&mut de)
        .map_err(|err| CtlError::new(CtlStatus::InvalidRequest, format!("robot map: {err}")))?;
    de.end()
        .map_err(|err| CtlError::new(CtlStatus::InvalidRequest, format!("robot map: {err}")))?;
    if map.0.len() > limits.parts {
        return Err(CtlError::new(
            CtlStatus::InvalidRequest,
            format!("{} parts (at most {})", map.0.len(), limits.parts),
        ));
    }
    let parts = map
        .0
        .into_iter()
        .map(|(path, decl)| part(robot, &path, decl, limits))
        .collect::<Result<Vec<_>, _>>()?;
    let mut groups: BTreeMap<&str, &PartSpec> = BTreeMap::new();
    for spec in &parts {
        let Some(command) = &spec.command else {
            continue;
        };
        let Some(group) = command.group.as_deref() else {
            continue;
        };
        match groups.get(group) {
            Some(first) => {
                let first_command = first.command.as_ref();
                if first_command.map(|c| (&c.safe_behavior, c.hold_max))
                    != Some((&command.safe_behavior, command.hold_max))
                {
                    return Err(invalid(
                        spec.path.as_str(),
                        format!(
                            "group {group:?} members must declare the same safe and hold_max_ms as {}",
                            first.path
                        ),
                    ));
                }
            }
            None => {
                groups.insert(group, spec);
            }
        }
    }
    Ok(parts)
}

fn field_json(field: &FieldSpec) -> Value {
    json!({
        "name": field.name,
        "dtype": field.dtype.name(),
        "shape": field.shape,
        "unit": field.unit,
        "rotation": field.rotation,
    })
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}

pub fn part_json(part: &PartSpec) -> Value {
    let command = part.command.as_ref().map(|c| {
        json!({
            "mode": c.mode,
            "fields": c.fields.iter().map(field_json).collect::<Vec<_>>(),
            "limits": c.limits.iter().map(|l| json!({
                "field": l.field,
                "low": l.low,
                "high": l.high,
                "max_norm": l.max_norm,
            })).collect::<Vec<_>>(),
            "safe": c.safe_behavior,
            "hold_max_ms": ms(c.hold_max),
            "max_action_age_ms": ms(c.max_action_age),
            "max_clock_error_ms": ms(c.max_clock_error),
            "merge": "replace",
            "reference": c.reference,
            "group": c.group,
            "binary": c.binary,
            "hold_last": c.hold_last,
            "latch": c.latch,
        })
    });
    let (encoding, quality) = match part.encoding {
        Encoding::Raw => ("raw", None),
        Encoding::Jpeg { quality } => ("jpeg", Some(quality)),
    };
    json!({
        "path": part.path.as_str(),
        "kind": part.kind,
        "fields": part.fields.iter().map(field_json).collect::<Vec<_>>(),
        "hz": part.hz,
        "send": part.send,
        "frame": part.frame,
        "names": part.names,
        "encoding": encoding,
        "quality": quality,
        "max_age_ms": part.max_age.map(ms),
        "command": command,
        "control_hz": part.control_hz,
        "attrs": part.attrs,
        "priority": part.priority.name(),
        "event": part.event,
        "requires": part.requires,
    })
}

pub fn canonical(parts: &[PartSpec]) -> Value {
    Value::Array(parts.iter().map(part_json).collect())
}

pub fn fingerprint(parts: &[PartSpec]) -> Fingerprint {
    canonical::fingerprint(&canonical(parts))
}

#[cfg(test)]
mod tests;
