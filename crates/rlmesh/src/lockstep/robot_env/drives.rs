//! Which of a robot's commandable parts a model drives: those its spec's output roles name, by
//! the rows of [`part_roles`](crate::lockstep::part_roles). The others are left alone, for
//! another controller or their own safe behaviour.

use std::collections::BTreeSet;

use rlmesh_adapters::v1::ModelSpec;
use rlmesh_session::wire::PartSpec;
use serde_json::Value as Json;

use super::{Component, action_components, settle};

/// The action roles a model's spec outputs, and whether it lets one the robot cannot take be
/// discarded.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ActionTargets {
    /// Each output's role, and the part it names when it names one.
    pub roles: Vec<(String, Option<String>)>,
    /// The spec allows the projection `drop_action`.
    pub drops: bool,
}

/// What is known of the parts a model drives.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Drives {
    /// Those its spec outputs.
    Spec(ActionTargets),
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
        if let Some(targets) = envelope
            .get("model_spec")
            .and_then(ActionTargets::from_json)
        {
            return Self::Spec(targets);
        }
        match envelope.get("spec_less").and_then(Json::as_bool) {
            Some(true) => Self::NoSpec,
            _ => Self::Unknown,
        }
    }
}

const DROP_ACTION: &str = "drop_action";

impl ActionTargets {
    /// What `spec` outputs.
    pub fn of(spec: &ModelSpec) -> Self {
        let roles = spec.output.components.iter();
        Self {
            roles: roles
                .filter_map(|c| Some((c.role.clone()?, c.part.clone())))
                .collect(),
            drops: spec.allow.iter().any(|name| name == DROP_ACTION),
        }
    }

    /// What the model spec `json` outputs, read without the rest of it: `None` when it is no
    /// spec (a model without one).
    pub fn from_json(json: &Json) -> Option<Self> {
        let text =
            |value: &Json, key: &str| value.get(key).and_then(Json::as_str).map(str::to_owned);
        let components = json.get("output")?.get("components")?.as_array()?;
        let allow = json.get("allow").and_then(Json::as_array);
        Some(Self {
            roles: components
                .iter()
                .filter_map(|c| Some((text(c, "role")?, text(c, "part"))))
                .collect(),
            drops: allow.is_some_and(|names| names.iter().any(|n| n == DROP_ACTION)),
        })
    }
}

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

/// The parts of `commandable` a model drives, in their order: those `targets` name, or every
/// one for a model without a spec.
///
/// # Errors
/// Why the model cannot drive the robot: a role several parts could take, or none; two chosen
/// parts of one command group; nothing chosen.
pub fn driven<'c, 'p>(
    robot: &str,
    commandable: &[(&'c str, &'p PartSpec)],
    targets: Option<&ActionTargets>,
) -> Result<Vec<(&'c str, &'p PartSpec)>, String> {
    let chosen = match targets {
        Some(targets) => picked(robot, commandable, targets)?,
        None => commandable.to_vec(),
    };
    for (i, (_, part)) in chosen.iter().enumerate() {
        let group = |part: &PartSpec| part.command.as_ref().and_then(|c| c.group.clone());
        let Some(shared) = group(part) else { continue };
        if let Some((_, other)) = chosen[..i]
            .iter()
            .find(|(_, p)| group(p).as_ref() == Some(&shared))
        {
            let fix = match targets {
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
    targets: &ActionTargets,
) -> Result<Vec<(&'c str, &'p PartSpec)>, String> {
    let names = named(commandable, true);
    let every = || -> String {
        let parts: Vec<String> = commandable.iter().map(|(_, p)| shown(p)).collect();
        parts.join(", ")
    };
    let mut paths = BTreeSet::new();
    for (role, wanted) in &targets.roles {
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
            (_, []) if targets.drops => continue,
            (_, []) => {
                return Err(format!(
                    "no part of robot {robot} takes the model's action role {role:?}: it takes \
                     commands at {}",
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
