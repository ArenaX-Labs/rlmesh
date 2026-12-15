use std::collections::BTreeMap;

use crate::advisory::Advisory;
use crate::role::action::ModelOutputs;
use crate::role::bind::{
    LeafKey, Projections, Result, check_geometry, check_provenance, err, seek,
};
use crate::role::error::ErrorCode;
use crate::role::fmt::{
    missing_role_hint, quoted, quoted_accept_set, quoted_encoding, quoted_leaf_keys,
};
use crate::role::frames::Attr;
use crate::role::path::NodePath;
use crate::role::plan::{PreviousAction, StatePiece, StatePlan};
use crate::spec::{
    AcceptSet, ConcatPart, EnvState, PartSource, RotationEncoding, State, StateContainer,
    StateEncoding,
};
use rlmesh_protocol::spec::projection::Projection;
use rlmesh_protocol::spec::rotation::Rotation;
use rlmesh_protocol::wire::part::DType;

fn fill_width(component: &ConcatPart, role: &str, at: &str) -> Result<u32> {
    if component.index.is_some() {
        return Ok(1);
    }
    if let Some(labels) = &component.labels {
        return Ok(labels.len() as u32);
    }
    if let Some(dim) = component.dim {
        return Ok(dim);
    }
    if let Some(native) = component.encoding.as_ref().and_then(StateEncoding::base) {
        return Ok(native.dims());
    }
    Err(err(
        ErrorCode::MissingWidth,
        format!(
            "model input {at}: optional state role {} needs dim, index, or encoding \
         to size its zero fill",
            quoted(role)
        ),
    ))
}

pub(super) fn part_suffix(part: Option<&str>) -> String {
    match part {
        Some(part) => format!(" (part {})", quoted(part)),
        None => String::new(),
    }
}

fn folded_fill(component: &ConcatPart) -> f64 {
    component.fill * component.scale.unwrap_or(1.0) + component.offset.unwrap_or(0.0)
}

fn fill_piece(
    width: u32,
    fill: f64,
    absent_role: Option<String>,
    part: Option<String>,
    component: &ConcatPart,
) -> StatePiece {
    StatePiece {
        source: NodePath::root(),
        src_offset: None,
        src_dim: None,
        src_encoding: None,
        dst_encoding: None,
        post_rotate: None,
        dim: Some(width),
        index: None,
        src_range: None,
        dst_range: None,
        scale: None,
        offset: None,
        axis_scale: component.axis_scale.clone(),
        axis_offset: component.axis_offset.clone(),
        gather: None,
        labels: component.labels.clone(),
        fill: Some(fill),
        absent_role,
        previous: None,
        frame: None,
        provenance: None,
        part,
        width: Some(width),
        flip: None,
    }
}

fn previous_action_piece(
    component: &ConcatPart,
    role: &str,
    at: &str,
    outputs: &ModelOutputs<'_>,
    advisories: &mut Vec<Advisory>,
) -> Result<StatePiece> {
    let bound = seek(
        &outputs.by_key,
        role,
        component.part.as_deref(),
        None,
        &format!("model input {at}"),
        "previous action role",
        "model",
        advisories,
    )?;
    let Some(bound) = bound else {
        return Err(err(
            ErrorCode::MissingRole,
            format!(
                "model input {at} reads the previous action for role {}{} but no actuator \
                 emits it; the model outputs {}",
                quoted(role),
                part_suffix(component.part.as_deref()),
                quoted_leaf_keys(&outputs.by_key)
            ),
        ));
    };
    let (start, actuator) = *bound.feature;
    let gather = label_gather(
        role,
        actuator.labels.as_deref(),
        component.labels.as_deref(),
        at,
        "actuator",
    )?;
    let width = actuator.dim;
    if let Some(dim) = component.dim
        && dim != width
    {
        return Err(err(
            ErrorCode::DimMismatch,
            format!(
                "model input {at}: previous action role {} declares dim {dim} but the actuator \
                 emits {width}",
                quoted(role)
            ),
        ));
    }
    Ok(StatePiece {
        source: NodePath::root(),
        src_offset: None,
        src_dim: None,
        src_encoding: None,
        dst_encoding: None,
        post_rotate: None,
        dim: Some(width),
        index: None,
        src_range: None,
        dst_range: None,
        scale: None,
        offset: None,
        axis_scale: None,
        axis_offset: None,
        gather,
        labels: component.labels.clone().or_else(|| actuator.labels.clone()),
        fill: Some(component.fill),
        absent_role: None,
        previous: Some(PreviousAction {
            role: role.to_owned(),
            start,
            stop: start + actuator.dim,
        }),
        frame: None,
        provenance: None,
        part: bound.part,
        width: Some(width),
        flip: None,
    })
}

pub(super) fn check_axis_width(
    values: Option<&[f64]>,
    name: &str,
    width: Option<u32>,
    locus: &str,
) -> Result<()> {
    if let (Some(values), Some(width)) = (values, width)
        && values.len() != width as usize
    {
        return Err(err(
            ErrorCode::DimMismatch,
            format!(
                "{locus}: {name} has {} values but the resolved width is {width}",
                values.len()
            ),
        ));
    }
    Ok(())
}

pub(super) struct LabelSetDiff {
    pub wanted_only: Vec<String>,
    pub available_only: Vec<String>,
}

impl LabelSetDiff {
    pub(super) fn describe(&self, wanted: &str, available: &str) -> String {
        let mut sides = Vec::new();
        if !self.wanted_only.is_empty() {
            sides.push(format!("the {available} lacks {:?}", self.wanted_only));
        }
        if !self.available_only.is_empty() {
            sides.push(format!("the {wanted} lacks {:?}", self.available_only));
        }
        sides.join(" and ")
    }
}

pub(super) fn label_permutation(
    wanted: &[String],
    available: &[String],
) -> core::result::Result<Option<Vec<u32>>, LabelSetDiff> {
    let not_in = |labels: &[String], other: &[String]| -> Vec<String> {
        labels
            .iter()
            .filter(|label| !other.contains(label))
            .cloned()
            .collect()
    };
    let diff = LabelSetDiff {
        wanted_only: not_in(wanted, available),
        available_only: not_in(available, wanted),
    };
    if !diff.wanted_only.is_empty() || !diff.available_only.is_empty() {
        return Err(diff);
    }
    let permutation: Vec<u32> = wanted
        .iter()
        .map(|label| {
            available
                .iter()
                .position(|have| have == label)
                .expect("same set") as u32
        })
        .collect();
    let identity = permutation.iter().enumerate().all(|(i, &j)| i as u32 == j);
    Ok((!identity).then_some(permutation))
}

fn label_gather(
    role: &str,
    env: Option<&[String]>,
    model: Option<&[String]>,
    at: &str,
    offerer: &str,
) -> Result<Option<Vec<u32>>> {
    let Some(model) = model else {
        return Ok(None);
    };
    let Some(env) = env else {
        return Err(err(
            ErrorCode::LabelMismatch,
            format!(
                "model input {at}: state role {} names labels {:?} but the {offerer} declares \
                 none; label the {offerer} (labels=) so the axes can be aligned",
                quoted(role),
                model
            ),
        ));
    };
    label_permutation(model, env).map_err(|diff| {
        err(
            ErrorCode::LabelMismatch,
            format!(
                "model input {at}: state role {} names labels {:?} but {}; the two must \
                 name the same set",
                quoted(role),
                model,
                diff.describe("model input", offerer),
            ),
        )
    })
}

fn select_state_encoding(
    role: &str,
    env: Option<&AcceptSet<RotationEncoding>>,
    model: Option<&AcceptSet<RotationEncoding>>,
) -> Result<(Option<Rotation>, Option<Rotation>)> {
    let (env_set, model_set) = match (env, model) {
        (None, None) => return Ok((None, None)),
        (Some(_), None) | (None, Some(_)) => {
            return Err(err(
                ErrorCode::EncodingMismatch,
                format!(
                    "state role {}: cannot convert encoding {} to {}; both sides \
                 must declare a rotation encoding",
                    quoted(role),
                    quoted_accept_set(env),
                    quoted_accept_set(model)
                ),
            ));
        }
        (Some(env_set), Some(model_set)) => (env_set, model_set),
    };
    let Some(native) = env_set.first_known() else {
        return Err(err(
            ErrorCode::EncodingMismatch,
            format!(
                "state role {}: env declares only unrecognized rotation encoding(s) {:?}; \
             upgrade the runtime to one that recognizes them",
                quoted(role),
                env_set.wire_names()
            ),
        ));
    };
    if model_set.first_known().is_none() {
        return Err(err(
            ErrorCode::EncodingMismatch,
            format!(
                "state role {}: model declares only unrecognized rotation encoding(s) {:?}; \
             upgrade the runtime to one that recognizes them",
                quoted(role),
                model_set.wire_names()
            ),
        ));
    }
    let dst = if model_set.accepts(native) {
        native
    } else {
        model_set
            .first_known()
            .expect("model has a recognized encoding")
    };
    let (native, dst) = (Rotation::from(native), Rotation::from(dst));
    if !native.is_source() && dst != native {
        return Err(err(
            ErrorCode::EncodingMismatch,
            format!(
                "state role {}: the env declares encoding {} which is a direction, not a \
                 rotation, so it cannot be converted to {}; only a rotation encoding \
                 converts into it",
                quoted(role),
                quoted_encoding(Some(native)),
                quoted_encoding(Some(dst))
            ),
        ));
    }
    Ok((Some(native), Some(dst)))
}

pub(super) fn plan_state(
    model_input: &State,
    dtype: DType,
    placement: NodePath,
    states_by_role: &BTreeMap<LeafKey, &EnvState>,
    outputs: &ModelOutputs<'_>,
    unknown_roles: &BTreeMap<String, String>,
    advisories: &mut Vec<Advisory>,
    projections: &mut Projections,
) -> Result<StatePlan> {
    let at = quoted(&placement.to_string());
    let mut pieces: Vec<StatePiece> = Vec::with_capacity(model_input.components.len());
    for component in &model_input.components {
        let Some(role) = component.role.as_deref() else {
            let width = component
                .dim
                .expect("a constant part is codec-checked for dim");
            pieces.push(fill_piece(width, component.fill, None, None, component));
            continue;
        };
        if component.source == PartSource::Action {
            pieces.push(previous_action_piece(
                component, role, &at, outputs, advisories,
            )?);
            continue;
        }
        let custom = component.encoding.as_ref().and_then(StateEncoding::custom);
        if custom.is_some() && component.optional {
            return Err(err(
                ErrorCode::Unsupported,
                format!(
                    "state role {}: a custom encoding cannot be optional (its host-side repack \
                     has no zero form)",
                    quoted(role)
                ),
            ));
        }
        let locus = format!("model input {at}: state role {}", quoted(role));
        let bound = seek(
            states_by_role,
            role,
            component.part.as_deref(),
            component.provenance.as_ref(),
            &format!("model input {at}"),
            "state role",
            "env",
            advisories,
        )?;
        let Some(bound) = bound else {
            crate::role::bind::reject_referenced_unknown(role, &placement, unknown_roles)?;
            if component.optional {
                let width = fill_width(component, role, &at)?;
                for (name, axis) in [
                    ("axis_scale", component.axis_scale.as_deref()),
                    ("axis_offset", component.axis_offset.as_deref()),
                ] {
                    check_axis_width(axis, name, Some(width), &locus)?;
                }
                pieces.push(fill_piece(
                    width,
                    folded_fill(component),
                    Some(role.to_owned()),
                    component.part.clone(),
                    component,
                ));
                continue;
            }
            return Err(err(
                ErrorCode::MissingRole,
                format!(
                    "model input {at} needs state role {}{} but the env offers {}{}",
                    quoted(role),
                    part_suffix(component.part.as_deref()),
                    quoted_leaf_keys(states_by_role),
                    missing_role_hint(role, states_by_role.keys().map(|(r, _, _)| r.as_str()))
                ),
            ));
        };
        let env_state: &EnvState = bound.feature;
        let gather = label_gather(
            role,
            env_state.labels.as_deref(),
            component.labels.as_deref(),
            &at,
            "env leaf",
        )?;
        let model_set = component.encoding.as_ref().map(StateEncoding::accept_set);
        if let Some(custom) = custom {
            if custom.from_base.is_none() {
                return Err(err(
                    ErrorCode::Unsupported,
                    format!(
                        "state role {}: an observation custom encoding needs from_base",
                        quoted(role)
                    ),
                ));
            }
            let base_dims = custom.base.dims();
            if component.index.is_some() || component.dim.is_some_and(|dim| dim != base_dims) {
                return Err(err(
                    ErrorCode::Unsupported,
                    format!(
                        "state role {}: a custom encoding keeps its base width; drop \
                                 index and set dim to {base_dims} or omit it",
                        quoted(role)
                    ),
                ));
            }
        }
        let (src_encoding, dst_encoding) =
            select_state_encoding(role, env_state.encoding.as_ref(), model_set.as_ref())?;
        if let Some(src) = src_encoding
            && !src.is_source()
            && component.post_rotate.is_some()
        {
            return Err(err(
                ErrorCode::EncodingMismatch,
                format!(
                    "state role {}: post_rotate needs a rotation to decode but the env \
                     declares encoding {}, a direction",
                    quoted(role),
                    quoted_encoding(Some(src))
                ),
            ));
        }
        let frame = check_geometry(
            Attr::Frame,
            role,
            env_state.frame.as_ref(),
            component.frame.as_ref(),
            advisories,
        )?;
        let provenance = check_provenance(
            role,
            env_state.provenance.as_ref(),
            component.provenance.as_ref(),
            advisories,
        )?;
        let flip = check_state_polarity(role, &at, env_state, component, advisories, projections)?;
        if let (Some(src), Some(dst)) = (src_encoding, dst_encoding)
            && src != dst
            && let Some(env_dim) = env_state.dim
            && env_dim != src.width()
        {
            return Err(err(
                ErrorCode::DimMismatch,
                format!(
                    "state role {}: env feature {} declares {env_dim} dims but \
                 encoding {} has {}",
                    quoted(role),
                    quoted(&env_state.source.to_string()),
                    quoted_encoding(Some(src)),
                    src.width()
                ),
            ));
        }
        let converts = matches!(
            (src_encoding, dst_encoding),
            (Some(src), Some(dst)) if src != dst || component.post_rotate.is_some()
        );
        let source_width = if converts {
            dst_encoding.map(Rotation::width)
        } else if let Some(labels) = &component.labels {
            Some(labels.len() as u32)
        } else {
            env_state.dim
        };
        if let Some(width) = source_width {
            if let Some(index) = component.index {
                if index >= width {
                    return Err(err(
                        ErrorCode::SliceOutOfRange,
                        format!(
                            "state role {}: index {index} is out of range for the \
                         width-{width} source feature {}",
                            quoted(role),
                            quoted(&env_state.source.to_string())
                        ),
                    ));
                }
            } else if let Some(dim) = component.dim
                && dim > width
            {
                return Err(err(
                    ErrorCode::SliceOutOfRange,
                    format!(
                        "state role {}: requested {dim} dims but the source feature \
                     {} has width {width}",
                        quoted(role),
                        quoted(&env_state.source.to_string())
                    ),
                ));
            } else if let Some(dim) = component.dim
                && dim < width
            {
                projections.apply(
                    Projection::SelectState,
                    format!(
                        "model input {at}: state role {} reads the first {dim} of the {width} \
                         dims of env feature {}",
                        quoted(role),
                        quoted(&env_state.source.to_string())
                    ),
                    ErrorCode::DimMismatch,
                    format!(
                        "model input {at}: state role {} reads {dim} dims but the env feature \
                         {} has {width}",
                        quoted(role),
                        quoted(&env_state.source.to_string())
                    ),
                )?;
            }
        }
        let width = match (component.index, component.dim) {
            (Some(_), _) => Some(1),
            (_, Some(dim)) => Some(dim),
            (None, None) => source_width,
        };
        for (name, axis) in [
            ("axis_scale", component.axis_scale.as_deref()),
            ("axis_offset", component.axis_offset.as_deref()),
        ] {
            check_axis_width(axis, name, width, &locus)?;
        }
        let labels = component
            .labels
            .clone()
            .or_else(|| env_state.labels.clone())
            .filter(|labels| width.is_none_or(|width| labels.len() == width as usize));
        pieces.push(StatePiece {
            source: env_state.source.clone(),
            src_offset: env_state.slice_offset,
            src_dim: env_state.slice_offset.and(env_state.dim),
            src_encoding,
            dst_encoding,
            post_rotate: component
                .post_rotate
                .as_ref()
                .map(|literal| literal.matrix()),
            dim: component
                .dim
                .or_else(|| component.labels.as_ref().map(|labels| labels.len() as u32)),
            index: component.index,
            src_range: env_state.range,
            dst_range: component.range,
            scale: component.scale,
            offset: component.offset,
            axis_scale: component.axis_scale.clone(),
            axis_offset: component.axis_offset.clone(),
            gather,
            labels,
            fill: None,
            absent_role: None,
            previous: None,
            frame,
            provenance,
            part: bound.part,
            width,
            flip,
        });
    }
    let native_width = pieces.iter().try_fold(0u32, |total, piece| {
        piece.width.and_then(|width| total.checked_add(width))
    });
    Ok(StatePlan {
        placement,
        pieces,
        pad_to: model_input.pad_to,
        clip: model_input.clip,
        native_width,
        dtype,
        reshape: model_input.reshape.clone(),
        list: model_input.container == StateContainer::List,
    })
}

fn check_state_polarity(
    role: &str,
    at: &str,
    env_state: &EnvState,
    component: &ConcatPart,
    advisories: &mut Vec<Advisory>,
    projections: &mut Projections,
) -> Result<Option<f64>> {
    let (env_polarity, model_polarity) = match (env_state.polarity, component.polarity) {
        (Some(env_polarity), Some(model_polarity)) => (env_polarity, model_polarity),
        (None, None) => return Ok(None),
        (env_polarity, _) => {
            advisories.push(Advisory::info(format!(
                "model input {at}: state role {}: only the {} declares a gripper polarity, so \
                 it is not checked",
                quoted(role),
                if env_polarity.is_some() {
                    "env"
                } else {
                    "model"
                }
            )));
            return Ok(None);
        }
    };
    let delivered = env_polarity.through(false, component.scale);
    if delivered == model_polarity {
        return Ok(None);
    }
    projections.apply(
        Projection::FlipGripper,
        format!(
            "model input {at}: state role {}: the env's {} reading is reversed into the \
             model's {}",
            quoted(role),
            quoted(delivered.as_str()),
            quoted(model_polarity.as_str())
        ),
        ErrorCode::ConventionMismatch,
        format!(
            "model input {at}: state role {} reaches the model as {} (the env reads {}) but \
             the model reads {}",
            quoted(role),
            quoted(delivered.as_str()),
            quoted(env_polarity.as_str()),
            quoted(model_polarity.as_str())
        ),
    )?;
    let sum = component
        .range
        .or(env_state.range)
        .map_or(0.0, |(low, high)| low + high);
    Ok(Some(sum))
}

#[cfg(test)]
mod encoding_selection_tests {
    use super::*;

    fn set(json: &str) -> AcceptSet<RotationEncoding> {
        serde_json::from_str(json).expect("parse accept-set")
    }

    #[test]
    fn matching_single_encoding_does_not_convert() {
        let (env, model) = (set(r#""quat_xyzw""#), set(r#""quat_xyzw""#));
        let (src, dst) =
            select_state_encoding("proprio/rot", Some(&env), Some(&model)).expect("ok");
        assert_eq!(src, Some(Rotation::QuatXyzw));
        assert_eq!(dst, Some(Rotation::QuatXyzw));
    }

    #[test]
    fn differing_single_encodings_convert_native_to_target() {
        let (env, model) = (set(r#""quat_xyzw""#), set(r#""rot6d""#));
        let (src, dst) =
            select_state_encoding("proprio/rot", Some(&env), Some(&model)).expect("ok");
        assert_eq!(src, Some(Rotation::QuatXyzw));
        assert_eq!(dst, Some(Rotation::Rot6d));
    }

    #[test]
    fn prefers_no_conversion_when_model_accepts_the_native() {
        let (env, model) = (set(r#""quat_xyzw""#), set(r#"["rot6d", "quat_xyzw"]"#));
        let (src, dst) =
            select_state_encoding("proprio/rot", Some(&env), Some(&model)).expect("ok");
        assert_eq!(src, Some(Rotation::QuatXyzw));
        assert_eq!(dst, Some(Rotation::QuatXyzw));
    }

    #[test]
    fn falls_back_past_an_unrecognized_preference() {
        let (env, model) = (set(r#""quat_xyzw""#), set(r#"["rot10d", "quat_xyzw"]"#));
        let (src, dst) =
            select_state_encoding("proprio/rot", Some(&env), Some(&model)).expect("ok");
        assert_eq!(src, Some(Rotation::QuatXyzw));
        assert_eq!(dst, Some(Rotation::QuatXyzw));
    }

    #[test]
    fn wholly_unrecognized_declaration_errors_at_resolve() {
        let (env, model) = (set(r#""quat_xyzw""#), set(r#""rot10d""#));
        let error =
            select_state_encoding("proprio/rot", Some(&env), Some(&model)).expect_err("err");
        assert_eq!(error.code, ErrorCode::EncodingMismatch);
        assert!(
            error.message.contains("unrecognized"),
            "got: {}",
            error.message
        );
    }

    #[test]
    fn the_gravity_sink_converts_in_but_never_out() {
        let (env, model) = (set(r#""quat_wxyz""#), set(r#""gravity_xyz""#));
        let (src, dst) =
            select_state_encoding("proprio/base_rot", Some(&env), Some(&model)).expect("ok");
        assert_eq!(src, Some(Rotation::QuatWxyz));
        assert_eq!(dst, Some(Rotation::GravityXyz));
        let (env, model) = (
            set(r#""gravity_xyz""#),
            set(r#"["quat_wxyz", "gravity_xyz"]"#),
        );
        let (src, dst) =
            select_state_encoding("proprio/base_rot", Some(&env), Some(&model)).expect("ok");
        assert_eq!(
            (src, dst),
            (Some(Rotation::GravityXyz), Some(Rotation::GravityXyz))
        );
        let (env, model) = (set(r#""gravity_xyz""#), set(r#""quat_wxyz""#));
        let error =
            select_state_encoding("proprio/base_rot", Some(&env), Some(&model)).expect_err("err");
        assert_eq!(error.code, ErrorCode::EncodingMismatch);
        assert!(
            error.message.contains("a direction, not a rotation"),
            "{}",
            error.message
        );
    }

    #[test]
    fn one_sided_declaration_is_a_mismatch() {
        let model = set(r#""quat_xyzw""#);
        let error = select_state_encoding("proprio/rot", None, Some(&model)).expect_err("err");
        assert_eq!(error.code, ErrorCode::EncodingMismatch);
        assert!(
            error.message.contains("both sides"),
            "got: {}",
            error.message
        );
    }

    #[test]
    fn neither_side_declares_means_no_rotation() {
        let (src, dst) = select_state_encoding("proprio/rot", None, None).expect("ok");
        assert_eq!(src, None);
        assert_eq!(dst, None);
    }
}

#[cfg(test)]
mod plan_state_tests {
    use std::collections::BTreeMap;

    use crate::role::bind::{bind, declare};
    use crate::role::error::ErrorCode;
    use crate::role::path::NodePath;
    use crate::role::plan::{ObsPlan, StatePiece};
    use crate::spec::{
        AcceptSet, Action, ConcatPart, CustomEncoding, EnvFeature, EnvFeatures, EnvState,
        InputNode, ModelLeaf, ModelSpec, RotationEncoding, RotationLiteral, State, StateEncoding,
        Timing,
    };
    use rlmesh_protocol::spec::projection::Projection;

    const ROLE: &str = "proprio/eef_rot";

    type Width = Result<Option<u32>, ErrorCode>;

    fn piece() -> ConcatPart {
        serde_json::from_value(serde_json::json!(ROLE)).expect("part")
    }

    fn feature(dim: Option<u32>, encoding: Option<RotationEncoding>) -> EnvState {
        EnvState {
            source: NodePath::root().push_key("rot"),
            role: ROLE.into(),
            part: None,
            slice_offset: None,
            dim,
            encoding: encoding.map(AcceptSet::single),
            range: None,
            frame: None,
            provenance: None,
            labels: None,
            polarity: None,
        }
    }

    fn plan(
        model: ConcatPart,
        env: Option<EnvState>,
        allow: &[Projection],
    ) -> Result<StatePiece, ErrorCode> {
        let mut state: State =
            serde_json::from_value(serde_json::json!({"components": [ROLE]})).expect("state");
        state.components = vec![model];
        let spec = ModelSpec {
            input: InputNode::Dict(BTreeMap::from([(
                "state".to_owned(),
                InputNode::Leaf(ModelLeaf::State(state)),
            )])),
            output: Action {
                components: Vec::new(),
                clip: None,
            },
            allow: allow.iter().map(|p| p.name().to_owned()).collect(),
            timing: Timing::default(),
        };
        let env = EnvFeatures {
            observation: env.into_iter().map(EnvFeature::State).collect(),
            action: Action {
                components: Vec::new(),
                clip: None,
            },
            unknown: Vec::new(),
            advisories: Vec::new(),
        };
        let declared = declare(&spec).map_err(|e| e.code)?;
        let bound = bind(&declared, &env, false).map_err(|e| e.code)?;
        match bound.obs_plans.into_iter().next() {
            Some(ObsPlan::State(mut state)) => Ok(state.pieces.remove(0)),
            other => panic!("not a state plan: {other:?}"),
        }
    }

    #[test]
    fn an_absent_optional_part_fills_with_its_affine_folded_in() {
        let model = ConcatPart {
            optional: true,
            dim: Some(2),
            fill: 2.0,
            scale: Some(3.0),
            offset: Some(0.5),
            ..piece()
        };
        let filled = plan(model, None, &[]).expect("filled");
        assert_eq!(filled.fill, Some(6.5));
        assert_eq!(filled.absent_role.as_deref(), Some(ROLE));
        assert_eq!(filled.width, Some(2));
        let required = ConcatPart {
            dim: Some(2),
            ..piece()
        };
        assert_eq!(
            plan(required, None, &[]).err(),
            Some(ErrorCode::MissingRole)
        );
    }

    #[test]
    fn encodings_customs_and_post_rotations_bind_per_rule() {
        let quat = Some(RotationEncoding::QuatXyzw);
        let custom = |from_base: bool, dim: Option<u32>, index: Option<u32>| ConcatPart {
            encoding: Some(StateEncoding::Custom(CustomEncoding {
                base: RotationEncoding::QuatXyzw,
                name: "custom".to_owned(),
                from_base: from_base.then(|| "pkg.mod:pack".to_owned()),
                to_base: (!from_base).then(|| "pkg.mod:unpack".to_owned()),
            })),
            dim,
            index,
            ..piece()
        };
        let reads = |encoding: RotationEncoding| ConcatPart {
            encoding: Some(StateEncoding::Native(AcceptSet::single(encoding))),
            ..piece()
        };
        let rotated = |encoding: RotationEncoding| ConcatPart {
            post_rotate: Some(
                serde_json::from_value::<RotationLiteral>(serde_json::json!({
                    "encoding": "quat_xyzw",
                    "value": [0.0, 0.0, 0.0, 1.0],
                }))
                .expect("identity"),
            ),
            ..reads(encoding)
        };
        let gravity = Some(RotationEncoding::GravityXyz);
        let cases: Vec<(&str, ConcatPart, EnvState, Width)> = vec![
            (
                "a custom from its base",
                custom(true, None, None),
                feature(Some(4), quat),
                Ok(Some(4)),
            ),
            (
                "a custom restating its base width",
                custom(true, Some(4), None),
                feature(Some(4), quat),
                Ok(Some(4)),
            ),
            (
                "a custom with no from_base",
                custom(false, None, None),
                feature(Some(4), quat),
                Err(ErrorCode::Unsupported),
            ),
            (
                "a custom off its base width",
                custom(true, Some(3), None),
                feature(Some(4), quat),
                Err(ErrorCode::Unsupported),
            ),
            (
                "a custom keeping one element",
                custom(true, None, Some(0)),
                feature(Some(4), quat),
                Err(ErrorCode::Unsupported),
            ),
            (
                "an optional custom",
                ConcatPart {
                    optional: true,
                    ..custom(true, None, None)
                },
                feature(Some(4), quat),
                Err(ErrorCode::Unsupported),
            ),
            (
                "a conversion from a native of its width",
                reads(RotationEncoding::Rot6d),
                feature(Some(4), quat),
                Ok(Some(6)),
            ),
            (
                "a conversion from a native off its width",
                reads(RotationEncoding::Rot6d),
                feature(Some(3), quat),
                Err(ErrorCode::DimMismatch),
            ),
            (
                "no conversion, whatever the env's width",
                reads(RotationEncoding::QuatXyzw),
                feature(Some(3), quat),
                Ok(Some(3)),
            ),
            (
                "a post-rotation of a rotation",
                rotated(RotationEncoding::QuatXyzw),
                feature(Some(4), quat),
                Ok(Some(4)),
            ),
            (
                "a post-rotation of a direction",
                rotated(RotationEncoding::GravityXyz),
                feature(Some(3), gravity),
                Err(ErrorCode::EncodingMismatch),
            ),
        ];
        for (what, model, env, want) in cases {
            let got = plan(model, Some(env), &[]).map(|piece| piece.width);
            assert_eq!(got, want, "{what}");
        }
    }

    #[test]
    fn slices_are_checked_against_the_source_width() {
        let wide = || {
            let mut env = feature(Some(3), None);
            env.labels = Some(vec!["x".into(), "y".into(), "z".into()]);
            env
        };
        let sliced = |dim: Option<u32>, index: Option<u32>| ConcatPart {
            dim,
            index,
            ..piece()
        };
        let select = [Projection::SelectState];
        let cases: Vec<(&str, ConcatPart, &[Projection], Width)> = vec![
            ("the last index", sliced(None, Some(2)), &[], Ok(Some(1))),
            (
                "an index past the end",
                sliced(None, Some(3)),
                &[],
                Err(ErrorCode::SliceOutOfRange),
            ),
            ("every dim", sliced(Some(3), None), &[], Ok(Some(3))),
            (
                "more dims than there are",
                sliced(Some(4), None),
                &select,
                Err(ErrorCode::SliceOutOfRange),
            ),
            (
                "a leading slice, not allowed",
                sliced(Some(2), None),
                &[],
                Err(ErrorCode::DimMismatch),
            ),
            (
                "a leading slice, allowed",
                sliced(Some(2), None),
                &select,
                Ok(Some(2)),
            ),
        ];
        for (what, model, allow, want) in cases {
            let got = plan(model, Some(wide()), allow).map(|piece| piece.width);
            assert_eq!(got, want, "{what}");
        }
        let whole = plan(sliced(None, None), Some(wide()), &[]).expect("whole");
        assert_eq!(whole.labels.map(|l| l.len()), Some(3));
        let leading = plan(sliced(Some(2), None), Some(wide()), &select).expect("leading");
        assert_eq!(leading.labels, None);
    }
}
