//! Derive the internal [`EnvFeatures`] from sparse [`EnvTags`] layered over a gymnasium
//! space.
//!
//! The same rules run at authoring time (when an env publishes tags) and at resolve time
//! (from the untrusted handshake contract). Every failure names which side disagreed: the
//! tag or the space.

use crate::advisory::Advisory;
use crate::path::NodePath;
use crate::space_view::{SpaceView, SpaceViewKind};
use crate::spec::{
    Action, Actuator, EnvFeature, EnvFeatures, EnvImage, EnvState, EnvTags, EnvText, ImageLayout,
    ObsLeaf, ObsNode, SplitLayout, UnknownFeature,
};

fn quoted(value: &str) -> String {
    format!("{value:?}")
}

/// A validation failure while joining tags against a space.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum JoinError {
    #[error("observation key {key:?} does not resolve to a leaf of the observation space")]
    KeyNotInSpace { key: String },
    #[error("observation {key:?} is tagged as {expected} but the space is {actual}")]
    ClassMismatch {
        key: String,
        expected: &'static str,
        actual: String,
    },
    #[error("observation tuple at {path:?} declares {actual} item(s) but the space has {expected}")]
    TupleArityMismatch {
        path: String,
        expected: usize,
        actual: usize,
    },
    #[error(
        "state {key:?} declares encoding {encoding} ({dims} dims) but the space width is {width}"
    )]
    EncodingWidthMismatch {
        key: String,
        encoding: &'static str,
        dims: u32,
        width: u32,
    },
    #[error("state layout for {key:?} sums to {layout_sum} dims but the space width is {width}")]
    StateLayoutWidthMismatch {
        key: String,
        layout_sum: u32,
        width: u32,
    },
    #[error("state layout for {key:?} declares dims that overflow u32")]
    StateLayoutWidthOverflow { key: String },
    #[error("state layout for {key:?} declares role {role:?} more than once")]
    DuplicateLayoutRole { key: String, role: String },
    #[error(
        "state {key:?} names {labels} labels but the space width is {width}; one label per element"
    )]
    LabelWidthMismatch {
        key: String,
        labels: usize,
        width: u32,
    },
    /// The role names a kind prefix this core does not define.
    #[error("{key:?}: {reason}")]
    InvalidRole { key: String, reason: String },
    /// A whole-leaf tag's labels break the codec rule a `Field` is held to:
    /// at least one, none repeated.
    #[error("{key:?}: {reason}")]
    InvalidLabels { key: String, reason: String },
    /// An observation tag under the `action/` kind: a command is an actuator's
    /// to carry, and a model reads its own previous command with
    /// `source="action"` (`Previous`), never from an env observation.
    #[error(
        "observation {key:?} declares role {role:?}, an action kind; a command is carried by an \
         actuator, and a model reads its previous action with source=\"action\" (Previous), not \
         from an env observation"
    )]
    ActionRoleOnObservation { key: String, role: String },
    #[error(
        "{key:?} tag range {tag:?} disagrees with the space's finite bounds \
         {space:?}"
    )]
    RangeDisagreement {
        key: String,
        tag: (f64, f64),
        space: (f64, f64),
    },
    #[error(
        "the image tag of {key:?} has layout {declared:?}, and its space then has {channels} \
         channels: the space looks like {other:?}, so tag it layout={other:?}, or declare the \
         space as {declared:?}"
    )]
    ImageLayout {
        key: String,
        channels: u32,
        declared: &'static str,
        other: &'static str,
    },
    #[error("the action space must be a Box but it is {actual}")]
    ActionClass { actual: String },
    #[error(
        "action component dims sum to {component_sum} but the action space width is {action_width}"
    )]
    ActionWidthMismatch {
        action_width: u32,
        component_sum: u32,
    },
    #[error("action component dims overflow u32")]
    ActionWidthOverflow,
    #[error(
        "action component {role:?} declares encoding {encoding} ({dims} dims) but its dim is {dim}"
    )]
    ActionEncodingMismatch {
        role: String,
        encoding: &'static str,
        dims: u32,
        dim: u32,
    },
    #[error(
        "{key:?} declares role {role:?}, which is {expected}-D by convention, but its width is {actual}"
    )]
    RoleDimMismatch {
        key: String,
        role: String,
        expected: u32,
        actual: u32,
    },
}

fn check_role_dim_law(role: &str, actual: u32, key: &str) -> Result<()> {
    if let Some(def) = crate::roles::registry::role_def(role)
        && let crate::roles::registry::DimLaw::Fixed(expected) = def.dim
        && actual != expected
    {
        return Err(JoinError::RoleDimMismatch {
            key: key.to_owned(),
            role: role.to_owned(),
            expected,
            actual,
        });
    }
    Ok(())
}

fn check_role_identity(role: &str, key: &str) -> Result<()> {
    crate::roles::registry::check_role(role).map_err(|reason| JoinError::InvalidRole {
        key: key.to_owned(),
        reason,
    })
}

fn check_observation_role(role: &str, key: &str) -> Result<()> {
    if role.starts_with("action/") {
        return Err(JoinError::ActionRoleOnObservation {
            key: key.to_owned(),
            role: role.to_owned(),
        });
    }
    Ok(())
}

type Result<T> = std::result::Result<T, JoinError>;

/// [`join`], refusing an image tag that contradicts its space, which [`join`] only notes so that an
/// env already published with one still runs.
pub fn join_for_author(
    tags: &EnvTags,
    obs_space: &SpaceView,
    action_space: &SpaceView,
) -> Result<EnvFeatures> {
    let features = join(tags, obs_space, action_space)?;
    for feature in &features.observation {
        if let EnvFeature::Image(image) = feature
            && let Some((declared, other)) = contradicted_layout(image)
        {
            return Err(JoinError::ImageLayout {
                key: image.source.to_string(),
                channels: image.channels,
                declared,
                other,
            });
        }
    }
    Ok(features)
}

/// Join the env observation tree and action layout against their spaces.
pub fn join(
    tags: &EnvTags,
    obs_space: &SpaceView,
    action_space: &SpaceView,
) -> Result<EnvFeatures> {
    let mut observation = Vec::new();
    let mut unknown = Vec::new();
    join_node(
        &tags.observation,
        obs_space,
        &NodePath::root(),
        &mut observation,
        &mut unknown,
    )?;
    let action = resolve_action(&tags.action, action_space)?;
    let mut advisories: Vec<Advisory> = observation
        .iter()
        .filter_map(|feature| match feature {
            EnvFeature::Image(image) => image_layout_advisory(image),
            _ => None,
        })
        .collect();
    let observation_roles = observation.iter().map(|feature| match feature {
        EnvFeature::Image(image) => &image.role,
        EnvFeature::State(state) => &state.role,
        EnvFeature::Text(text) => &text.role,
    });
    let action_roles = action.components.iter().filter_map(|c| c.role.as_ref());
    advisories.extend(
        observation_roles
            .chain(action_roles)
            .filter_map(|role| role_registry_advisory(role)),
    );
    Ok(EnvFeatures {
        observation,
        action,
        unknown,
        advisories,
    })
}

fn role_registry_advisory(role: &str) -> Option<Advisory> {
    if crate::roles::registry::is_sanctioned_role(role) {
        return None;
    }
    let mut message = format!(
        "role {role:?} is not in the role registry; it resolves only when the env and \
         model agree on its exact string. Prefer a blessed role, mark it intentionally \
         non-standard with an `x/` prefix, or -- for dims no model reads -- use a \
         role-less (opaque) actuator"
    );
    if let Some(hint) = crate::roles::registry::kindless_hint(role) {
        message.push_str(". ");
        message.push_str(&hint);
    }
    Some(Advisory::info(message))
}

const PLAUSIBLE_CHANNELS: u32 = 4;

fn contradicted_layout(image: &EnvImage) -> Option<(&'static str, &'static str)> {
    let (declared, opposite_channels, other) = match image.layout {
        ImageLayout::Hwc => ("hwc", image.height, "chw"),
        ImageLayout::Chw => ("chw", image.width, "hwc"),
    };
    (image.channels > PLAUSIBLE_CHANNELS && (1..=PLAUSIBLE_CHANNELS).contains(&opposite_channels))
        .then_some((declared, other))
}

fn image_layout_advisory(image: &EnvImage) -> Option<Advisory> {
    contradicted_layout(image).map(|(declared, other)| {
        Advisory::info(format!(
            "image {}: shape implies {} channels under layout={declared}; this looks like \
             {other} — declare layout=\"{other}\" if so",
            quoted(&image.role),
            image.channels,
        ))
    })
}

fn join_node(
    node: &ObsNode,
    view: &SpaceView,
    source: &NodePath,
    out: &mut Vec<EnvFeature>,
    unknown: &mut Vec<UnknownFeature>,
) -> Result<()> {
    match node {
        ObsNode::Leaf(ObsLeaf::Unknown { kind, role, .. }) => unknown.push(UnknownFeature {
            source: source.clone(),
            role: role.clone(),
            kind: kind.clone(),
        }),
        ObsNode::Leaf(leaf) => out.extend(join_feature(source, leaf, view)?),
        ObsNode::Dict(map) => {
            if view.kind != SpaceViewKind::Dict {
                return Err(JoinError::ClassMismatch {
                    key: source.to_string(),
                    expected: "a Dict space",
                    actual: describe_space(view),
                });
            }
            for (key, child) in map {
                let child_path = source.push_key(key.clone());
                let child_view = view.child(key).ok_or_else(|| JoinError::KeyNotInSpace {
                    key: child_path.to_string(),
                })?;
                join_node(child, child_view, &child_path, out, unknown)?;
            }
        }
        ObsNode::Tuple(items) => {
            if view.kind != SpaceViewKind::Tuple {
                return Err(JoinError::ClassMismatch {
                    key: source.to_string(),
                    expected: "a Tuple space",
                    actual: describe_space(view),
                });
            }
            if items.len() != view.children.len() {
                return Err(JoinError::TupleArityMismatch {
                    path: source.to_string(),
                    expected: view.children.len(),
                    actual: items.len(),
                });
            }
            for (index, item) in items.iter().enumerate() {
                join_node(
                    item,
                    &view.children[index],
                    &source.push_index(index),
                    out,
                    unknown,
                )?;
            }
        }
    }
    Ok(())
}

fn join_feature(
    source: &NodePath,
    leaf_tag: &ObsLeaf,
    leaf: &SpaceView,
) -> Result<Vec<EnvFeature>> {
    let path = source.to_string();
    match leaf_tag {
        // Unknown leaves are intercepted in `join_node` (recorded, not joined);
        // this arm is unreachable but keeps the match total without a panic.
        ObsLeaf::Unknown { .. } => Ok(Vec::new()),
        ObsLeaf::Image(image) => {
            if leaf.kind != SpaceViewKind::Box || leaf.shape.len() != 3 {
                return Err(JoinError::ClassMismatch {
                    key: path,
                    expected: "an image (3-D Box)",
                    actual: describe_space(leaf),
                });
            }
            check_role_identity(&image.role, &path)?;
            check_observation_role(&image.role, &path)?;
            let (height, width, channels) = image_hwc(&leaf.shape, image.layout);
            Ok(vec![EnvFeature::Image(EnvImage {
                source: source.clone(),
                role: image.role.clone(),
                part: image.part.clone(),
                layout: image.layout,
                upside_down: image.upside_down,
                height,
                width,
                channels,
                value_range: uniform_finite_range(leaf),
            })])
        }
        ObsLeaf::State(state) => {
            if !is_numeric(leaf) {
                return Err(JoinError::ClassMismatch {
                    key: path,
                    expected: "a numeric state",
                    actual: describe_space(leaf),
                });
            }
            let width = width_of(leaf);
            if let Some(native) = state.encoding.as_ref().and_then(|set| set.first_known())
                && width != native.dims()
            {
                return Err(JoinError::EncodingWidthMismatch {
                    key: path,
                    encoding: native.as_str(),
                    dims: native.dims(),
                    width,
                });
            }
            check_role_dim_law(&state.role, width, &path)?;
            check_role_identity(&state.role, &path)?;
            check_observation_role(&state.role, &path)?;
            if let Some(labels) = &state.labels {
                crate::spec::labels::check_labels(labels, &path).map_err(|reason| {
                    JoinError::InvalidLabels {
                        key: path.clone(),
                        reason,
                    }
                })?;
                if labels.len() != width as usize {
                    return Err(JoinError::LabelWidthMismatch {
                        key: path,
                        labels: labels.len(),
                        width,
                    });
                }
            }
            let range = reconcile_range(uniform_finite_range(leaf), state.range, &path)?;
            Ok(vec![EnvFeature::State(EnvState {
                source: source.clone(),
                role: state.role.clone(),
                part: state.part.clone(),
                slice_offset: None,
                dim: Some(width),
                encoding: state.encoding.clone(),
                range,
                frame: state.frame.clone(),
                provenance: state.provenance.clone(),
                labels: state.labels.clone(),
                polarity: state.polarity,
                unit: state.unit,
            })])
        }
        ObsLeaf::Split(layout) => join_split(source, layout, leaf),
        ObsLeaf::Text(text) => {
            if leaf.kind != SpaceViewKind::Text {
                return Err(JoinError::ClassMismatch {
                    key: path,
                    expected: "a text space",
                    actual: describe_space(leaf),
                });
            }
            check_role_identity(&text.role, &path)?;
            check_observation_role(&text.role, &path)?;
            Ok(vec![EnvFeature::Text(EnvText {
                source: source.clone(),
                role: text.role.clone(),
            })])
        }
    }
}

fn join_split(
    source: &NodePath,
    layout: &SplitLayout,
    leaf: &SpaceView,
) -> Result<Vec<EnvFeature>> {
    let path = source.to_string();
    if !is_numeric(leaf) {
        return Err(JoinError::ClassMismatch {
            key: path,
            expected: "a numeric state",
            actual: describe_space(leaf),
        });
    }
    let width = width_of(leaf);
    let layout_sum = layout
        .fields
        .iter()
        .try_fold(0u32, |acc, field| acc.checked_add(field.dim))
        .ok_or_else(|| JoinError::StateLayoutWidthOverflow { key: path.clone() })?;
    if layout_sum != width {
        return Err(JoinError::StateLayoutWidthMismatch {
            key: path,
            layout_sum,
            width,
        });
    }
    let mut features = Vec::new();
    // Keyed by `(role, part, provenance)`: one role may repeat across parts or
    // provenances, never within one key.
    let mut seen: Vec<(&str, Option<&str>, Option<&str>)> = Vec::new();
    let mut offset: u32 = 0;
    for field in &layout.fields {
        if let Some(role) = &field.role {
            if let Some(native) = field.encoding.as_ref().and_then(|set| set.first_known())
                && field.dim != native.dims()
            {
                return Err(JoinError::EncodingWidthMismatch {
                    key: path,
                    encoding: native.as_str(),
                    dims: native.dims(),
                    width: field.dim,
                });
            }
            check_role_dim_law(role, field.dim, &path)?;
            check_role_identity(role, &path)?;
            check_observation_role(role, &path)?;
            let key = (
                role.as_str(),
                field.part.as_deref(),
                field.provenance.as_ref().map(|value| value.as_str()),
            );
            if seen.contains(&key) {
                return Err(JoinError::DuplicateLayoutRole {
                    key: path,
                    role: role.clone(),
                });
            }
            seen.push(key);
            let space_range = slice_uniform_finite_range(leaf, offset, field.dim);
            let range = reconcile_range(space_range, field.range, &path)?;
            features.push(EnvFeature::State(EnvState {
                source: source.clone(),
                role: role.clone(),
                part: field.part.clone(),
                slice_offset: Some(offset),
                dim: Some(field.dim),
                encoding: field.encoding.clone(),
                range,
                frame: field.frame.clone(),
                provenance: field.provenance.clone(),
                labels: field.labels.clone(),
                polarity: field.polarity,
                unit: field.unit,
            }));
        }
        offset += field.dim;
    }
    Ok(features)
}

fn reconcile_range(
    space: Option<(f64, f64)>,
    tag: Option<(f64, f64)>,
    key: &str,
) -> Result<Option<(f64, f64)>> {
    match (space, tag) {
        (Some(space), Some(tag)) => {
            if ranges_agree(space, tag) {
                Ok(Some(tag))
            } else {
                Err(JoinError::RangeDisagreement {
                    key: key.to_owned(),
                    tag,
                    space,
                })
            }
        }
        (Some(space), None) => Ok(Some(space)),
        (None, tag) => Ok(tag),
    }
}

fn slice_uniform_finite_range(leaf: &SpaceView, offset: u32, dim: u32) -> Option<(f64, f64)> {
    let lo = slice_uniform(leaf.low.as_deref()?, offset, dim)?;
    let hi = slice_uniform(leaf.high.as_deref()?, offset, dim)?;
    if !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    Some((lo, hi))
}

fn slice_uniform(bounds: &[f64], offset: u32, dim: u32) -> Option<f64> {
    if bounds.len() == 1 {
        return Some(bounds[0]);
    }
    let start = offset as usize;
    let slice = bounds.get(start..start + dim as usize)?;
    let first = *slice.first()?;
    if slice.iter().any(|&value| value != first) {
        return None;
    }
    Some(first)
}

fn ranges_agree(a: (f64, f64), b: (f64, f64)) -> bool {
    fn close(x: f64, y: f64) -> bool {
        (x - y).abs() <= 1e-6 * x.abs().max(y.abs()).max(1.0)
    }
    close(a.0, b.0) && close(a.1, b.1)
}

fn uniform_finite_range(leaf: &SpaceView) -> Option<(f64, f64)> {
    slice_uniform_finite_range(leaf, 0, width_of(leaf))
}

fn resolve_action(action: &Action, action_space: &SpaceView) -> Result<Action> {
    if action_space.kind != SpaceViewKind::Box {
        return Err(JoinError::ActionClass {
            actual: describe_space(action_space),
        });
    }
    let action_width = width_of(action_space);
    let component_sum = action
        .components
        .iter()
        .try_fold(0u32, |acc, component| acc.checked_add(component.dim))
        .ok_or(JoinError::ActionWidthOverflow)?;
    if component_sum != action_width {
        return Err(JoinError::ActionWidthMismatch {
            action_width,
            component_sum,
        });
    }
    let mut components = Vec::with_capacity(action.components.len());
    let mut offset: u32 = 0;
    for component in &action.components {
        let Some(role) = &component.role else {
            components.push(component.clone());
            offset += component.dim;
            continue;
        };
        if let Some(encoding) = component.encoding.as_ref().map(|encoding| encoding.base())
            && component.dim != encoding.dims()
        {
            return Err(JoinError::ActionEncodingMismatch {
                role: role.clone(),
                encoding: encoding.as_str(),
                dims: encoding.dims(),
                dim: component.dim,
            });
        }
        check_role_dim_law(role, component.dim, role)?;
        check_role_identity(role, role)?;
        // A robot's limits are not a scale: its tag alone says what a range maps onto.
        let space_range = (!component.drops_nonfinite)
            .then(|| slice_uniform_finite_range(action_space, offset, component.dim))
            .flatten();
        let range = reconcile_range(space_range, component.range, role)?;
        components.push(Actuator {
            range,
            ..component.clone()
        });
        offset += component.dim;
    }
    Ok(Action {
        components,
        clip: action.clip,
    })
}

fn is_numeric(view: &SpaceView) -> bool {
    matches!(
        view.kind,
        SpaceViewKind::Box
            | SpaceViewKind::Discrete
            | SpaceViewKind::MultiBinary
            | SpaceViewKind::MultiDiscrete
    )
}

fn width_of(view: &SpaceView) -> u32 {
    u32::try_from(view.numel()).unwrap_or(u32::MAX)
}

fn image_hwc(shape: &[i64], layout: ImageLayout) -> (u32, u32, u32) {
    let dim = |index: usize| {
        shape
            .get(index)
            .copied()
            .and_then(|value| u32::try_from(value).ok())
            .unwrap_or(0)
    };
    match layout {
        ImageLayout::Hwc => (dim(0), dim(1), dim(2)),
        ImageLayout::Chw => (dim(1), dim(2), dim(0)),
    }
}

fn describe_space(view: &SpaceView) -> String {
    match view.kind {
        SpaceViewKind::Box => format!("a {}-D Box", view.shape.len()),
        SpaceViewKind::Discrete => "a Discrete space".to_owned(),
        SpaceViewKind::MultiBinary => "a MultiBinary space".to_owned(),
        SpaceViewKind::MultiDiscrete => "a MultiDiscrete space".to_owned(),
        SpaceViewKind::Text => "a Text space".to_owned(),
        SpaceViewKind::Dict => "a Dict space".to_owned(),
        SpaceViewKind::Tuple => "a Tuple space".to_owned(),
        SpaceViewKind::Unspecified => "an unspecified space".to_owned(),
    }
}

#[cfg(test)]
mod tests;
