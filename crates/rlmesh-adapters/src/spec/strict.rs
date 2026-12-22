//! The strict-v1 gate, a post-parse pass separate from the always-tolerant serde codec.
//!
//! - An unknown *bare* field on a recognized kind is must-understand and fails, at both
//!   publish and read. A field in the reserved `x-`/`ext.` namespace is safe to ignore and
//!   passes.
//! - An unknown *kind* fails at publish only. Read keeps it for relay and the resolver
//!   decides: ignored with an advisory unless a model input references it, then
//!   `UnsupportedKind`.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::path::NodePath;

use super::action::Action;
use super::env_tags::{EnvTags, ObsLeaf, ObsNode};
use super::model::{InputNode, ModelLeaf, ModelSpec};

/// Reject any bare unknown field **or** unknown leaf kind in an env spec (the
/// PUBLISH gate: an author's own core must understand every kind and bare field).
pub fn reject_unknowns_env(tags: &EnvTags) -> Result<(), String> {
    walk_obs(&tags.observation, &NodePath::root(), true)?;
    reject_action(&tags.action, "action")?;
    reject_unsanctioned_roles_env(tags, RolePolicy::Passthrough)
}

/// Reject any bare unknown field **or** unknown leaf kind in a model spec.
pub fn reject_unknowns_model(spec: &ModelSpec) -> Result<(), String> {
    spec.timing.check()?;
    walk_input(&spec.input, &NodePath::root(), true)?;
    reject_action(&spec.output, "output")?;
    reject_unsanctioned_roles_model(spec, RolePolicy::Passthrough)
}

/// Reject only *bare* unknown fields in an env spec, tolerating unknown kinds
/// (the READ taint: a peer's bare additive field is fail-closed, but an unknown
/// *kind* is the resolver's to ignore-or-fail, not this pass's).
pub fn reject_bare_fields_env(tags: &EnvTags) -> Result<(), String> {
    walk_obs(&tags.observation, &NodePath::root(), false)?;
    reject_action(&tags.action, "action")
}

/// Reject only *bare* unknown fields in a model spec (the READ taint).
pub fn reject_bare_fields_model(spec: &ModelSpec) -> Result<(), String> {
    walk_input(&spec.input, &NodePath::root(), false)?;
    reject_action(&spec.output, "output")
}

/// The publish-gate policy for ad-hoc (unregistered) roles, from most to
/// least permissive.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RolePolicy {
    /// Every role passes -- the open vocabulary (an authoring nudge only).
    Passthrough,
    /// Ad-hoc roles are rejected, but the `x/` escape is allowed: registered roles
    /// or explicit escapes, no *accidental* ad-hoc.
    Strict,
    /// Every unregistered role is rejected, even the `x/` escape: a registered-only
    /// lockdown, the absolute tier.
    Forbid,
}

impl RolePolicy {
    fn allows(self, role: &str) -> bool {
        match self {
            RolePolicy::Passthrough => true,
            RolePolicy::Strict => crate::roles::registry::is_sanctioned_role(role),
            RolePolicy::Forbid => crate::roles::registry::is_known_role(role),
        }
    }
}

fn reject_role(role: &str, locus: &str, policy: RolePolicy) -> Result<(), String> {
    crate::roles::registry::check_role(role).map_err(|reason| format!("{locus}: {reason}"))?;
    if !policy.allows(role) {
        let hint = if policy == RolePolicy::Forbid {
            "use a blessed role (this gate forbids every unregistered role, including the `x/` escape)"
        } else {
            "use a blessed role, or the `x/` escape namespace for an intentionally non-standard one"
        };
        let kindless = crate::roles::registry::kindless_hint(role)
            .map(|hint| format!(". {hint}"))
            .unwrap_or_default();
        return Err(format!(
            "{locus} declares unregistered role {role:?}; {hint}{kindless}"
        ));
    }
    Ok(())
}

/// Reject any role an env spec declares that `policy` disallows.
pub fn reject_unsanctioned_roles_env(tags: &EnvTags, policy: RolePolicy) -> Result<(), String> {
    walk_obs_roles(&tags.observation, &NodePath::root(), policy)?;
    reject_action_roles(&tags.action, "action", policy)
}

/// Reject any role a model spec declares that `policy` disallows.
pub fn reject_unsanctioned_roles_model(spec: &ModelSpec, policy: RolePolicy) -> Result<(), String> {
    walk_input_roles(&spec.input, &NodePath::root(), policy)?;
    reject_action_roles(&spec.output, "output", policy)
}

fn walk_obs_roles(node: &ObsNode, path: &NodePath, policy: RolePolicy) -> Result<(), String> {
    match node {
        ObsNode::Leaf(leaf) => obs_leaf_roles(leaf, path, policy),
        ObsNode::Dict(map) => map.iter().try_for_each(|(key, child)| {
            walk_obs_roles(child, &path.push_key(key.clone()), policy)
        }),
        ObsNode::Tuple(items) => items
            .iter()
            .enumerate()
            .try_for_each(|(index, child)| walk_obs_roles(child, &path.push_index(index), policy)),
    }
}

fn obs_leaf_roles(leaf: &ObsLeaf, path: &NodePath, policy: RolePolicy) -> Result<(), String> {
    let locus = at("observation", path);
    match leaf {
        ObsLeaf::Image(tag) => reject_role(&tag.role, &locus, policy),
        ObsLeaf::State(tag) => reject_role(&tag.role, &locus, policy),
        ObsLeaf::Text(tag) => reject_role(&tag.role, &locus, policy),
        ObsLeaf::Split(layout) => layout
            .fields
            .iter()
            .try_for_each(|field| match &field.role {
                Some(role) => reject_role(role, &locus, policy),
                None => Ok(()),
            }),
        ObsLeaf::Unknown { .. } => Ok(()),
    }
}

fn walk_input_roles(node: &InputNode, path: &NodePath, policy: RolePolicy) -> Result<(), String> {
    match node {
        InputNode::Leaf(leaf) => model_leaf_roles(leaf, path, policy),
        InputNode::Dict(map) => map.iter().try_for_each(|(key, child)| {
            walk_input_roles(child, &path.push_key(key.clone()), policy)
        }),
        InputNode::Tuple(items) => items.iter().enumerate().try_for_each(|(index, child)| {
            walk_input_roles(child, &path.push_index(index), policy)
        }),
    }
}

fn model_leaf_roles(leaf: &ModelLeaf, path: &NodePath, policy: RolePolicy) -> Result<(), String> {
    let locus = at("input", path);
    match leaf {
        ModelLeaf::Image(input) => reject_role(&input.role, &locus, policy),
        ModelLeaf::State(input) => input
            .components
            .iter()
            .filter_map(|part| part.role.as_deref())
            .try_for_each(|role| reject_role(role, &locus, policy)),
        ModelLeaf::Text(input) => reject_role(&input.role, &locus, policy),
        ModelLeaf::Custom(_) | ModelLeaf::Unknown { .. } => Ok(()),
    }
}

fn reject_action_roles(action: &Action, root: &str, policy: RolePolicy) -> Result<(), String> {
    for (index, actuator) in action.components.iter().enumerate() {
        if let Some(role) = &actuator.role {
            reject_role(role, &format!("{root}.components[{index}]"), policy)?;
        }
    }
    Ok(())
}

pub(super) fn is_reserved_ext(key: &str) -> bool {
    key.starts_with("x-") || key.starts_with("ext.")
}

fn first_bare_field(unknown: &BTreeMap<String, Value>) -> Option<&String> {
    unknown.keys().find(|key| !is_reserved_ext(key))
}

fn walk_obs(node: &ObsNode, path: &NodePath, reject_kinds: bool) -> Result<(), String> {
    match node {
        ObsNode::Leaf(leaf) => obs_leaf(leaf, path, reject_kinds),
        ObsNode::Dict(map) => map.iter().try_for_each(|(key, child)| {
            walk_obs(child, &path.push_key(key.clone()), reject_kinds)
        }),
        ObsNode::Tuple(items) => items
            .iter()
            .enumerate()
            .try_for_each(|(index, child)| walk_obs(child, &path.push_index(index), reject_kinds)),
    }
}

fn obs_leaf(leaf: &ObsLeaf, path: &NodePath, reject_kinds: bool) -> Result<(), String> {
    match leaf {
        ObsLeaf::Image(tag) => bare_field(&tag.unknown, &at("observation", path)),
        ObsLeaf::State(tag) => bare_field(&tag.unknown, &at("observation", path)),
        ObsLeaf::Text(tag) => bare_field(&tag.unknown, &at("observation", path)),
        ObsLeaf::Split(layout) => {
            layout
                .fields
                .iter()
                .enumerate()
                .try_for_each(|(index, field)| {
                    let locus = format!("{}.fields[{index}]", at("observation", path));
                    bare_field(&field.unknown, &locus)
                })
        }
        ObsLeaf::Unknown { kind, .. } if reject_kinds => {
            Err(unknown_kind_msg(kind, &at("observation", path)))
        }
        ObsLeaf::Unknown { .. } => Ok(()),
    }
}

fn walk_input(node: &InputNode, path: &NodePath, reject_kinds: bool) -> Result<(), String> {
    match node {
        InputNode::Leaf(leaf) => model_leaf(leaf, path, reject_kinds),
        InputNode::Dict(map) => map.iter().try_for_each(|(key, child)| {
            walk_input(child, &path.push_key(key.clone()), reject_kinds)
        }),
        InputNode::Tuple(items) => items.iter().enumerate().try_for_each(|(index, child)| {
            walk_input(child, &path.push_index(index), reject_kinds)
        }),
    }
}

fn model_leaf(leaf: &ModelLeaf, path: &NodePath, reject_kinds: bool) -> Result<(), String> {
    match leaf {
        ModelLeaf::Image(input) => bare_field(&input.unknown, &at("input", path)),
        ModelLeaf::State(input) => {
            bare_field(&input.unknown, &at("input", path))?;
            input
                .components
                .iter()
                .enumerate()
                .try_for_each(|(index, part)| {
                    let locus = format!("{}.components[{index}]", at("input", path));
                    bare_field(&part.unknown, &locus)
                })
        }
        ModelLeaf::Text(input) => bare_field(&input.unknown, &at("input", path)),
        ModelLeaf::Custom(input) => bare_field(&input.unknown, &at("input", path)),
        ModelLeaf::Unknown { kind, .. } if reject_kinds => {
            Err(unknown_kind_msg(kind, &at("input", path)))
        }
        ModelLeaf::Unknown { .. } => Ok(()),
    }
}

/// `path` below the spec's field `root`: `observation.camera`, `input[0]`.
fn at(root: &str, path: &NodePath) -> String {
    let below = path.to_string();
    if path == &NodePath::root() {
        root.to_owned()
    } else if below.starts_with('[') {
        format!("{root}{below}")
    } else {
        format!("{root}.{below}")
    }
}

fn unknown_kind_msg(kind: &str, locus: &str) -> String {
    format!(
        "{locus} declares unrecognized kind {kind:?}; this core cannot build it \
         (upgrade the runtime, or this spec cannot be published here)"
    )
}

fn reject_action(action: &Action, root: &str) -> Result<(), String> {
    for (index, actuator) in action.components.iter().enumerate() {
        bare_field(&actuator.unknown, &format!("{root}.components[{index}]"))?;
    }
    Ok(())
}

fn bare_field(unknown: &BTreeMap<String, Value>, locus: &str) -> Result<(), String> {
    match first_bare_field(unknown) {
        None => Ok(()),
        Some(field) => Err(format!(
            "{locus} declares unrecognized field {field:?}; upgrade the runtime \
             or drop the field (or prefix it `x-` to mark it ignorable)"
        )),
    }
}

#[cfg(test)]
mod tests;
