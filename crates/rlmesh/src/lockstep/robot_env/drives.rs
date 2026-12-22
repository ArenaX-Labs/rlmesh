//! Which of a robot's commandable parts a model drives: those its spec's output roles name, by
//! the rows of [`part_roles`](crate::lockstep::part_roles). The others are left alone, for
//! another controller or their own safe behaviour.

use std::collections::BTreeSet;

use rlmesh_adapters::v1::{FRAMES, ModelSpec};
use rlmesh_session::wire::PartSpec;
use serde::Deserialize;
use serde_json::Value as Json;

use super::{Component, action_components, settle};

/// What is known of the parts a model drives.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Drives {
    /// Those its spec outputs.
    Spec(Box<ModelSpec>),
    /// Every commandable part: the model is known to have no spec.
    NoSpec,
    /// Its handler, or the server it runs in, does not say.
    #[default]
    Unknown,
}

impl Drives {
    /// What a served model's describe envelope says: a server that states neither a spec nor
    /// that the model has none has not said.
    pub fn of_envelope(envelope: &Json) -> Self {
        let spec = envelope.get("model_spec").filter(|spec| !spec.is_null());
        if let Some(spec) = spec.and_then(|spec| ModelSpec::deserialize(spec).ok()) {
            return Self::Spec(Box::new(spec));
        }
        match envelope.get("spec_less").and_then(Json::as_bool) {
            Some(true) => Self::NoSpec,
            _ => Self::Unknown,
        }
    }
}

const DROP_ACTION: &str = "drop_action";

/// A commandable part as a refusal names it: `arm/tcp (pose, delta)`.
fn shown(part: &PartSpec) -> String {
    let mode = part.command.as_ref().map_or("", |c| c.mode.as_str());
    format!("{} ({}, {mode})", part.path, part.kind)
}

/// Every action component of `commandable`, named as the whole robot tells its parts apart:
/// the part, the role and the name a spec picks it by.
pub(super) fn named<'p>(
    commandable: &[(&str, &'p PartSpec)],
    alone: bool,
) -> Vec<(&'p PartSpec, Component, Option<String>)> {
    let given: Vec<(&PartSpec, Component)> = commandable
        .iter()
        .flat_map(|(_, part)| action_components(part).into_iter().map(move |c| (*part, c)))
        .collect();
    let names = settle(
        &given,
        alone,
        |(_, c)| (c.role().to_string(), false),
        |(_, c)| c.path.as_str(),
        |(_, c)| c.body.clone(),
        |(_, c)| c.path.clone(),
    );
    given
        .into_iter()
        .zip(names)
        .map(|((part, component), name)| (part, component, name))
        .collect()
}

/// The parts of `commandable` a model drives, in their order: those its `spec` outputs, or every
/// one for a model without a spec.
///
/// # Errors
/// Why the model cannot drive the robot: a role several parts could take, or none; two chosen
/// parts of one command group; nothing chosen.
pub fn driven<'c, 'p>(
    robot: &str,
    commandable: &[(&'c str, &'p PartSpec)],
    spec: Option<&ModelSpec>,
) -> Result<Vec<(&'c str, &'p PartSpec)>, String> {
    let chosen = match spec {
        Some(spec) => picked(robot, commandable, spec)?,
        None => commandable.to_vec(),
    };
    for (i, (_, part)) in chosen.iter().enumerate() {
        let group = |part: &PartSpec| part.command.as_ref().and_then(|c| c.group.clone());
        let Some(shared) = group(part) else { continue };
        if let Some((_, other)) = chosen[..i]
            .iter()
            .find(|(_, p)| group(p).as_ref() == Some(&shared))
        {
            let fix = match spec {
                Some(_) => "output the roles of one of them",
                None => {
                    "a model without a spec drives every commandable part, so give it a \
                         spec that drives one of them"
                }
            };
            return Err(format!(
                "robot {robot}: {} and {} are two ways to command one group, {shared:?}, and a \
                 model drives one: {fix}",
                shown(other),
                shown(part)
            ));
        }
    }
    Ok(chosen)
}

fn picked<'c, 'p>(
    robot: &str,
    commandable: &[(&'c str, &'p PartSpec)],
    spec: &ModelSpec,
) -> Result<Vec<(&'c str, &'p PartSpec)>, String> {
    let names = named(commandable, true);
    let every = || -> String {
        let parts: Vec<String> = commandable.iter().map(|(_, p)| shown(p)).collect();
        parts.join(", ")
    };
    let mut paths = BTreeSet::new();
    let drops = spec.allow.iter().any(|name| name == DROP_ACTION);
    let roles = spec.output.components.iter();
    for (role, wanted) in roles.filter_map(|c| Some((c.role.as_ref()?, &c.part))) {
        let takes: Vec<(&PartSpec, &Option<String>)> = names
            .iter()
            .filter(|(_, component, _)| component.role() == role)
            .map(|(part, _, name)| (*part, name))
            .collect();
        let known = || -> String {
            let named: Vec<String> = takes
                .iter()
                .map(|(part, name)| match name {
                    Some(name) => format!("{} as {name:?}", shown(part)),
                    None => shown(part),
                })
                .collect();
            named.join(", ")
        };
        let part = match (wanted, takes.as_slice()) {
            (_, []) if drops => continue,
            (_, []) => {
                let wordless = commandable
                    .iter()
                    .find(|(_, p)| p.kind == "pose" && !FRAMES.contains(&p.frame.as_str()));
                let why = wordless.map_or(String::new(), |(_, p)| {
                    format!(
                        ". {} is in frame {:?}, which a spec has no word for: the robot must \
                         declare one of {FRAMES:?}",
                        p.path, p.frame
                    )
                });
                return Err(format!(
                    "no part of robot {robot} takes the model's action role {role:?}: it takes \
                     commands at {}{why}",
                    every()
                ));
            }
            (None, [(only, _)]) => only,
            (None, _) => {
                return Err(format!(
                    "several parts of robot {robot} take the model's action role {role:?}: {}; \
                     name one as the output's part",
                    known()
                ));
            }
            (Some(wanted), takes) => {
                let found = takes.iter().find(|(_, name)| name.as_ref() == Some(wanted));
                match found {
                    Some((part, _)) => part,
                    None => {
                        return Err(format!(
                            "no part of robot {robot} takes the model's action role {role:?} \
                             under part {wanted:?}: it is taken by {}",
                            known()
                        ));
                    }
                }
            }
        };
        paths.insert(part.path.as_str());
    }
    if paths.is_empty() {
        return Err(format!(
            "the model's spec drives no part of robot {robot}, which takes commands at {}",
            every()
        ));
    }
    Ok(commandable
        .iter()
        .copied()
        .filter(|(_, part)| paths.contains(part.path.as_str()))
        .collect())
}
