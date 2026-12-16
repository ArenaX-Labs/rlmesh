use std::collections::{BTreeMap, BTreeSet};

use crate::advisory::Advisory;
use crate::role::bind::{LeafKey, Projections, Result, check_geometry, err, index_by_key, seek};
use crate::role::error::ErrorCode;
use crate::role::fmt::{missing_role_hint, quoted, quoted_encoding, quoted_leaf_keys};
use crate::role::frames::Attr;
use crate::role::plan::{ActionPlan, ActionSegment};
use crate::role::roles::registry;
use crate::role::state::{check_axis_width, label_permutation, part_suffix};
use crate::spec::Actuator;
use rlmesh_protocol::spec::projection::Projection;
use rlmesh_protocol::spec::rotation::Rotation;

fn encoding(actuator: &Actuator) -> Option<Rotation> {
    actuator
        .encoding
        .as_ref()
        .map(|encoding| encoding.base().into())
}

fn check_role_dim_law(role: &str, dim: u32) -> Result<()> {
    if let Some(def) = registry::role_def(role)
        && let registry::DimLaw::Fixed(expected) = def.dim
        && dim != expected
    {
        return Err(err(
            ErrorCode::DimMismatch,
            format!(
                "action role {}: model declares {dim} dims but the role is {expected}-D by convention",
                quoted(role)
            ),
        ));
    }
    Ok(())
}

fn label_scatter(role: &str, env: &Actuator, model: &Actuator) -> Result<Option<Vec<u32>>> {
    let Some(model_labels) = &model.labels else {
        return Ok(None);
    };
    let Some(env_labels) = &env.labels else {
        return Err(err(
            ErrorCode::LabelMismatch,
            format!(
                "action role {}: the model names labels {:?} but the env actuator declares \
                 none; label the env actuator (labels=) so the axes can be aligned",
                quoted(role),
                model_labels
            ),
        ));
    };
    label_permutation(env_labels, model_labels).map_err(|diff| {
        err(
            ErrorCode::LabelMismatch,
            format!(
                "action role {}: the model names labels {:?} but {}; the two must name the \
                 same set",
                quoted(role),
                model_labels,
                diff.describe("env actuator", "model"),
            ),
        )
    })
}

fn check_action_dims(model: &Actuator, env: &Actuator, role: &str) -> Result<()> {
    check_role_dim_law(role, model.dim)?;
    if let Some(custom) = model
        .encoding
        .as_ref()
        .and_then(|encoding| encoding.custom())
    {
        let base = Rotation::from(custom.base);
        if custom.to_base.is_none() {
            return Err(err(
                ErrorCode::Unsupported,
                format!(
                    "action role {}: an action custom encoding needs to_base",
                    quoted(role)
                ),
            ));
        }
        if model.dim != base.width() {
            return Err(err(
                ErrorCode::DimMismatch,
                format!(
                    "action role {}: a custom encoding preserves its base width {} but the actuator declares dim {}",
                    quoted(role),
                    base.width(),
                    model.dim
                ),
            ));
        }
    }
    if let Some(custom) = env.encoding.as_ref().and_then(|encoding| encoding.custom()) {
        let base = Rotation::from(custom.base);
        if env.dim != base.width() {
            return Err(err(
                ErrorCode::DimMismatch,
                format!(
                    "action role {}: a custom encoding preserves its base width {} but the env actuator declares dim {}",
                    quoted(role),
                    base.width(),
                    env.dim
                ),
            ));
        }
    }
    let model_encoding = encoding(model);
    let env_encoding = encoding(env);
    let converting = match (model_encoding, env_encoding) {
        (Some(model_encoding), Some(env_encoding)) => model_encoding != env_encoding,
        _ => false,
    };
    if converting {
        let model_encoding = model_encoding.expect("checked above");
        let env_encoding = env_encoding.expect("checked above");
        if model.dim != model_encoding.width() || env.dim != env_encoding.width() {
            return Err(err(
                ErrorCode::DimMismatch,
                format!(
                    "action role {}: dims {}->{} do not match encodings {}->{}",
                    quoted(role),
                    model.dim,
                    env.dim,
                    quoted_encoding(Some(model_encoding)),
                    quoted_encoding(Some(env_encoding))
                ),
            ));
        }
        if model.axis_scale.is_some() || model.axis_offset.is_some() {
            return Err(err(
                ErrorCode::Unsupported,
                format!(
                    "action role {}: the model's axis_scale/axis_offset cannot apply across a \
                 rotation conversion {}->{}; use a scalar scale/offset or declare them on the env",
                    quoted(role),
                    quoted_encoding(Some(model_encoding)),
                    quoted_encoding(Some(env_encoding))
                ),
            ));
        }
        return Ok(());
    }
    if model_encoding != env_encoding && (model_encoding.is_none() || env_encoding.is_none()) {
        return Err(err(
            ErrorCode::EncodingMismatch,
            format!(
                "action role {}: cannot convert encoding {} to {}; both sides must \
             declare a rotation encoding",
                quoted(role),
                quoted_encoding(model_encoding),
                quoted_encoding(env_encoding)
            ),
        ));
    }
    if model.dim != env.dim {
        return Err(err(
            ErrorCode::DimMismatch,
            format!(
                "action role {}: model outputs {} dims but the env expects {}",
                quoted(role),
                model.dim,
                env.dim
            ),
        ));
    }
    Ok(())
}

type PlacedOutput<'a> = (
    &'a str,
    Option<&'a str>,
    Option<&'a str>,
    (u32, &'a Actuator),
);

pub(super) struct ModelOutputs<'a> {
    pub by_key: BTreeMap<LeafKey, (u32, &'a Actuator)>,
    pub in_dim: u32,
}

pub(super) fn index_outputs(model: &[Actuator]) -> Result<ModelOutputs<'_>> {
    let mut placed: Vec<PlacedOutput<'_>> = Vec::new();
    let mut cursor: u32 = 0;
    for component in model {
        if let Some(role) = &component.role {
            placed.push((role, component.part.as_deref(), None, (cursor, component)));
        }
        cursor = cursor.checked_add(component.dim).ok_or_else(|| {
            err(
                ErrorCode::DimMismatch,
                "model action component dims overflow u32".to_owned(),
            )
        })?;
    }
    Ok(ModelOutputs {
        by_key: index_by_key(placed.into_iter(), "model action")?,
        in_dim: cursor,
    })
}

pub(super) fn unconsumed<'a>(
    outputs: &ModelOutputs<'a>,
    plan: &ActionPlan,
) -> Vec<(&'a str, Option<&'a str>, u32, u32)> {
    let read: BTreeSet<u32> = plan
        .segments
        .iter()
        .filter(|segment| segment.fill.is_none())
        .map(|segment| segment.start)
        .collect();
    let mut out: Vec<_> = outputs
        .by_key
        .values()
        .filter(|(start, _)| !read.contains(start))
        .map(|(start, actuator)| {
            (
                actuator.role.as_deref().unwrap_or_default(),
                actuator.part.as_deref(),
                *start,
                actuator.dim,
            )
        })
        .collect();
    out.sort_by_key(|(_, _, start, _)| *start);
    out
}

pub(super) fn plan_action(
    env: &[Actuator],
    clip: Option<(f64, f64)>,
    outputs: &ModelOutputs<'_>,
    advisories: &mut Vec<Advisory>,
    projections: &mut Projections,
) -> Result<ActionPlan> {
    let in_dim = outputs.in_dim;
    let offsets = &outputs.by_key;

    let mut segments: Vec<ActionSegment> = Vec::with_capacity(env.len());
    let mut seen_env: BTreeMap<LeafKey, ()> = BTreeMap::new();
    for env_component in env {
        let Some(role) = &env_component.role else {
            segments.push(ActionSegment {
                role: None,
                start: 0,
                stop: 0,
                src_encoding: None,
                dst_encoding: None,
                src_range: None,
                dst_range: None,
                model_scale: None,
                model_offset: None,
                model_axis_scale: None,
                model_axis_offset: None,
                model_invert: false,
                model_threshold: None,
                scale: None,
                offset: None,
                axis_scale: None,
                axis_offset: None,
                invert: false,
                threshold: None,
                scatter: None,
                labels: None,
                model_labels: None,
                binarize: false,
                working_range: None,
                binary_levels: (-1.0, 1.0),
                clip: None,
                frame: None,
                reference: None,
                part: None,
                fill: Some((env_component.dim, env_component.fill)),
                flip: None,
                unit_factor: None,
            });
            continue;
        };
        let env_key: LeafKey = (role.clone(), env_component.part.clone(), None);
        if seen_env.insert(env_key.clone(), ()).is_some() {
            // A repeated role would resolve every copy against the same model slice.
            return Err(err(
                ErrorCode::Duplicate,
                match &env_key.1 {
                    Some(part) => format!(
                        "duplicate env action role {} under part {}",
                        quoted(&env_key.0),
                        quoted(part)
                    ),
                    None => format!("duplicate env action role {}", quoted(&env_key.0)),
                },
            ));
        }
        let bound = seek(
            offsets,
            role,
            env_component.part.as_deref(),
            None,
            "env action",
            "role",
            "model",
            advisories,
        )?;
        let Some(bound) = bound else {
            if env_component.optional {
                segments.push(ActionSegment {
                    role: Some(role.clone()),
                    start: 0,
                    stop: 0,
                    src_encoding: None,
                    dst_encoding: None,
                    src_range: None,
                    dst_range: None,
                    model_scale: None,
                    model_offset: None,
                    model_axis_scale: None,
                    model_axis_offset: None,
                    model_invert: false,
                    model_threshold: None,
                    scale: None,
                    offset: None,
                    axis_scale: None,
                    axis_offset: None,
                    invert: false,
                    threshold: None,
                    scatter: None,
                    labels: env_component.labels.clone(),
                    model_labels: None,
                    binarize: false,
                    working_range: None,
                    binary_levels: (-1.0, 1.0),
                    clip: None,
                    frame: None,
                    reference: None,
                    part: env_component.part.clone(),
                    fill: Some((env_component.dim, env_component.fill)),
                    flip: None,
                    unit_factor: None,
                });
                continue;
            }
            return Err(err(
                ErrorCode::MissingRole,
                format!(
                    "env action needs role {}{} but the model only outputs {}{}",
                    quoted(role),
                    part_suffix(env_component.part.as_deref()),
                    quoted_leaf_keys(offsets),
                    missing_role_hint(role, offsets.keys().map(|(r, _, _)| r.as_str()))
                ),
            ));
        };
        let (start, model_component) = *bound.feature;
        let scatter = label_scatter(role, env_component, model_component)?;
        check_action_dims(model_component, env_component, role)?;
        let locus = format!("action role {}", quoted(role));
        for (name, axis, width) in [
            (
                "the model's axis_scale",
                model_component.axis_scale.as_deref(),
                model_component.dim,
            ),
            (
                "the model's axis_offset",
                model_component.axis_offset.as_deref(),
                model_component.dim,
            ),
            (
                "the env's axis_scale",
                env_component.axis_scale.as_deref(),
                env_component.dim,
            ),
            (
                "the env's axis_offset",
                env_component.axis_offset.as_deref(),
                env_component.dim,
            ),
        ] {
            check_axis_width(axis, name, Some(width), &locus)?;
        }
        if model_component.clip {
            return Err(err(
                ErrorCode::Unsupported,
                format!(
                    "action role {}: clip is an env-side clamp; declare it on the env actuator",
                    quoted(role)
                ),
            ));
        }
        let binarize = env_component.binary || model_component.binary;
        if (env_component.threshold.is_some() || model_component.threshold.is_some()) && !binarize {
            return Err(err(
                ErrorCode::Unsupported,
                format!(
                    "action role {}: threshold requires a binary component (set binary=true)",
                    quoted(role)
                ),
            ));
        }
        let clip = if env_component.clip {
            let Some(range) = env_component.range else {
                return Err(err(
                    ErrorCode::Unsupported,
                    format!(
                        "action role {}: clip=true clamps to range, but no range is declared",
                        quoted(role)
                    ),
                ));
            };
            Some(range)
        } else {
            None
        };
        let frame = check_geometry(
            Attr::Frame,
            role,
            env_component.frame.as_ref(),
            model_component.frame.as_ref(),
            advisories,
        )?;
        let reference = check_geometry(
            Attr::Reference,
            role,
            env_component.reference.as_ref(),
            model_component.reference.as_ref(),
            advisories,
        )?;
        let same_range = model_component.range == env_component.range;
        let flip = check_polarity(
            role,
            env_component,
            model_component,
            advisories,
            projections,
        )?;
        let unit_factor = check_unit(
            role,
            env_component,
            model_component,
            same_range,
            advisories,
            projections,
        )?;
        segments.push(ActionSegment {
            role: Some(role.clone()),
            start,
            stop: start + model_component.dim,
            src_encoding: encoding(model_component),
            dst_encoding: encoding(env_component),
            src_range: if same_range {
                None
            } else {
                model_component.range
            },
            dst_range: if same_range {
                None
            } else {
                env_component.range
            },
            model_scale: model_component.scale,
            model_offset: model_component.offset,
            model_axis_scale: model_component.axis_scale.clone(),
            model_axis_offset: model_component.axis_offset.clone(),
            model_invert: model_component.invert,
            model_threshold: model_component.threshold,
            unit_factor,
            flip,
            scale: env_component.scale,
            offset: env_component.offset,
            axis_scale: env_component.axis_scale.clone(),
            axis_offset: env_component.axis_offset.clone(),
            invert: env_component.invert,
            threshold: env_component.threshold,
            scatter,
            labels: env_component.labels.clone(),
            model_labels: model_component
                .labels
                .clone()
                .or_else(|| env_component.labels.clone()),
            binarize,
            working_range: finite(env_component.range).or(finite(model_component.range)),
            binary_levels: finite(env_component.range)
                .filter(|(low, high)| low + high != 0.0)
                .unwrap_or((-1.0, 1.0)),
            clip,
            frame,
            reference,
            part: bound.part,
            fill: None,
        });
        if let Some(segment) = segments.last() {
            stuck_binary_advisory(role, segment, advisories);
        }
    }
    Ok(ActionPlan {
        segments,
        clip,
        in_dim,
    })
}

/// Warns when a thresholded binary command's split lies outside its working range, so every value
/// in that range lands on one side.
fn stuck_binary_advisory(role: &str, segment: &ActionSegment, advisories: &mut Vec<Advisory>) {
    let Some((low, high)) = segment.working_range else {
        return;
    };
    let width = segment.stop - segment.start;
    for (index, split, open) in crate::role::apply::stuck_splits(segment) {
        let element = if width > 1 {
            format!(" element {index}")
        } else {
            String::new()
        };
        let at = split.map_or("nowhere".to_owned(), |split| format!("{split}"));
        advisories.push(Advisory::caution(format!(
            "action role {}{element}: its binary split is at {at}, outside its range \
             ({low}, {high}), so the command is always {}",
            quoted(role),
            if open { "open" } else { "closed" }
        )));
    }
}

fn finite(range: Option<(f64, f64)>) -> Option<(f64, f64)> {
    range.filter(|(low, high)| low.is_finite() && high.is_finite())
}

fn check_polarity(
    role: &str,
    env: &Actuator,
    model: &Actuator,
    advisories: &mut Vec<Advisory>,
    projections: &mut Projections,
) -> Result<Option<f64>> {
    let (model_polarity, env_polarity) = match (model.polarity, env.polarity) {
        (Some(model_polarity), Some(env_polarity)) => (model_polarity, env_polarity),
        (None, None) => return Ok(None),
        (model_polarity, _) => {
            advisories.push(Advisory::info(format!(
                "action role {}: only the {} declares a gripper polarity, so it is not checked",
                quoted(role),
                if model_polarity.is_some() {
                    "model"
                } else {
                    "env"
                }
            )));
            return Ok(None);
        }
    };
    let delivered = model_polarity
        .through(model.invert, model.scale)
        .through(env.invert, env.scale);
    if delivered == env_polarity {
        return Ok(None);
    }
    projections.apply(
        Projection::FlipGripper,
        format!(
            "action role {}: the model's {} command is reversed into the env's {}",
            quoted(role),
            quoted(delivered.as_str()),
            quoted(env_polarity.as_str())
        ),
        ErrorCode::ConventionMismatch,
        format!(
            "action role {}: the model's gripper command reaches the env as {} (polarity {} \
             through both sides' invert/scale) but the env's gripper is {}",
            quoted(role),
            quoted(delivered.as_str()),
            quoted(model_polarity.as_str()),
            quoted(env_polarity.as_str())
        ),
    )?;
    Ok(Some(
        finite(env.range)
            .or(finite(model.range))
            .map_or(0.0, |(low, high)| low + high),
    ))
}

fn check_unit(
    role: &str,
    env: &Actuator,
    model: &Actuator,
    same_range: bool,
    advisories: &mut Vec<Advisory>,
    projections: &mut Projections,
) -> Result<Option<f64>> {
    let (model_unit, env_unit) = match (model.unit, env.unit) {
        (Some(model_unit), Some(env_unit)) => (model_unit, env_unit),
        (None, None) => return Ok(None),
        (model_unit, _) => {
            advisories.push(Advisory::info(format!(
                "action role {}: only the {} declares a unit, so it is not checked",
                quoted(role),
                if model_unit.is_some() { "model" } else { "env" }
            )));
            return Ok(None);
        }
    };
    let span = |(low, high): (f64, f64)| high - low;
    let range_gain = match (model.range, env.range) {
        (Some(src), Some(dst)) if !same_range && span(src) != 0.0 => span(dst) / span(src),
        _ => 1.0,
    };
    let gain = range_gain * model.scale.unwrap_or(1.0).abs() * env.scale.unwrap_or(1.0).abs();
    let delivered = env_unit * gain;
    if ((model_unit - delivered) / model_unit).abs() <= 1e-9 {
        return Ok(None);
    }
    let factor = model_unit / delivered;
    projections.apply(
        Projection::ConvertUnits,
        format!(
            "action role {}: model unit {model_unit} rescaled by {factor} to the env's {env_unit}",
            quoted(role)
        ),
        ErrorCode::ConventionMismatch,
        format!(
            "action role {}: one model unit is {model_unit} but reaches the env as {delivered} \
             (env unit {env_unit} through the range map and scales)",
            quoted(role)
        ),
    )?;
    Ok(Some(factor))
}

#[cfg(test)]
mod tests {
    use super::{index_outputs, plan_action};
    use crate::advisory::Advisory;
    use crate::role::ErrorCode;
    use crate::role::bind::{Projections, Result};
    use crate::role::plan::ActionPlan;
    use crate::spec::{ActionEncoding, Actuator, CustomEncoding, RotationEncoding};

    fn plan(
        model: &[Actuator],
        env: &[Actuator],
        advisories: &mut Vec<Advisory>,
    ) -> Result<ActionPlan> {
        plan_action(
            env,
            None,
            &index_outputs(model)?,
            advisories,
            &mut Projections::allowing(&[]),
        )
    }

    fn component(role: &str) -> Actuator {
        serde_json::from_value(serde_json::json!({"role": role, "dim": 1})).expect("actuator")
    }

    fn opaque(dim: u32, fill: f64) -> Actuator {
        serde_json::from_value(serde_json::json!({"dim": dim, "fill": fill})).expect("actuator")
    }

    fn native(encoding: RotationEncoding) -> Option<ActionEncoding> {
        Some(ActionEncoding::Native(encoding))
    }

    fn custom_rot6d(to_base: bool) -> Option<ActionEncoding> {
        Some(ActionEncoding::Custom(CustomEncoding {
            base: RotationEncoding::Rot6d,
            name: "custom".to_owned(),
            from_base: (!to_base).then(|| "pkg.mod:pack".to_owned()),
            to_base: to_base.then(|| "pkg.mod:unpack".to_owned()),
        }))
    }

    fn layout(components: Vec<Actuator>) -> Vec<Actuator> {
        components
    }

    #[test]
    fn rejects_threshold_without_a_binary_component() {
        let model = layout(vec![component("action/gripper")]);
        let mut gripper = component("action/gripper");
        gripper.threshold = Some(0.5);
        let env = layout(vec![gripper]);
        let error = plan(&model, &env, &mut Vec::new()).unwrap_err();
        assert_eq!(error.code, ErrorCode::Unsupported);
        assert!(error.message.contains("threshold requires a binary"));
    }

    #[test]
    fn rejects_custom_action_encoding_with_a_non_base_width() {
        let mut model_rot = component("custom/rot");
        model_rot.dim = 3;
        model_rot.encoding = custom_rot6d(true);
        let mut env_rot = component("custom/rot");
        env_rot.dim = 6;
        env_rot.encoding = native(RotationEncoding::Rot6d);
        let error = plan(
            &layout(vec![model_rot]),
            &layout(vec![env_rot]),
            &mut Vec::new(),
        )
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::DimMismatch);
        assert!(
            error.message.contains("preserves its base width"),
            "{}",
            error.message
        );
    }

    #[test]
    fn rejects_model_axis_corrections_across_a_rotation_conversion() {
        let rotation = |dim, encoding| {
            let mut rot = component("custom/rot");
            rot.dim = dim;
            rot.encoding = native(encoding);
            rot
        };
        let mut model_rot = rotation(4, RotationEncoding::QuatXyzw);
        model_rot.axis_scale = Some(vec![1.0, 1.0, 1.0, 10.0]);
        let env_rot = rotation(3, RotationEncoding::EulerXyz);
        let error = plan(
            &layout(vec![model_rot.clone()]),
            &layout(vec![env_rot]),
            &mut Vec::new(),
        )
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::Unsupported);
        assert!(
            error
                .message
                .contains("cannot apply across a rotation conversion"),
            "{}",
            error.message
        );
        let same = rotation(4, RotationEncoding::QuatXyzw);
        assert!(
            plan(
                &layout(vec![model_rot]),
                &layout(vec![same]),
                &mut Vec::new()
            )
            .is_ok()
        );
    }

    #[test]
    fn threshold_with_a_binary_component_is_accepted() {
        let model = layout(vec![component("action/gripper")]);
        let mut gripper = component("action/gripper");
        gripper.threshold = Some(0.5);
        gripper.binary = true;
        let env = layout(vec![gripper]);
        assert!(plan(&model, &env, &mut Vec::new()).is_ok());
    }

    #[test]
    fn model_side_corrections_resolve_onto_the_segment() {
        let mut model_gripper = component("action/gripper");
        model_gripper.scale = Some(2.0);
        model_gripper.invert = true;
        let model = layout(vec![model_gripper]);
        let env = layout(vec![component("action/gripper")]);
        let plan = plan(&model, &env, &mut Vec::new()).unwrap();
        assert_eq!(plan.segments[0].model_scale, Some(2.0));
        assert!(plan.segments[0].model_invert);
        assert_eq!(plan.segments[0].scale, None);
        assert!(!plan.segments[0].invert);
    }

    #[test]
    fn the_working_range_is_the_envs_else_the_models_and_levels_follow_the_env() {
        let mut model_gripper = component("action/gripper");
        model_gripper.range = Some((0.0, 1.0));
        let mut env_gripper = component("action/gripper");
        env_gripper.range = Some((0.0, 2.0));
        let both = plan(
            &layout(vec![model_gripper.clone()]),
            &layout(vec![env_gripper]),
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(both.segments[0].working_range, Some((0.0, 2.0)));
        assert_eq!(both.segments[0].binary_levels, (0.0, 2.0));
        let model_only = plan(
            &layout(vec![model_gripper]),
            &layout(vec![component("action/gripper")]),
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(model_only.segments[0].working_range, Some((0.0, 1.0)));
        assert_eq!(model_only.segments[0].binary_levels, (-1.0, 1.0));
    }

    #[test]
    fn clip_resolves_to_the_env_actuator_range() {
        let model = layout(vec![component("action/x")]);
        let mut env_x = component("action/x");
        env_x.range = Some((-1.5, 1.5));
        env_x.clip = true;
        let env = layout(vec![env_x]);
        let plan = plan(&model, &env, &mut Vec::new()).unwrap();
        assert_eq!(plan.segments[0].clip, Some((-1.5, 1.5)));
    }

    #[test]
    fn rejects_clip_without_a_range() {
        let model = layout(vec![component("action/x")]);
        let mut env_x = component("action/x");
        env_x.clip = true;
        let env = layout(vec![env_x]);
        let error = plan(&model, &env, &mut Vec::new()).unwrap_err();
        assert_eq!(error.code, ErrorCode::Unsupported);
        assert!(
            error.message.contains("clamps to range"),
            "{}",
            error.message
        );
    }

    #[test]
    fn rejects_clip_declared_on_the_model_component() {
        let mut model_x = component("action/x");
        model_x.clip = true;
        let model = layout(vec![model_x]);
        let env = layout(vec![component("action/x")]);
        let error = plan(&model, &env, &mut Vec::new()).unwrap_err();
        assert_eq!(error.code, ErrorCode::Unsupported);
        assert!(
            error.message.contains("env-side clamp"),
            "{}",
            error.message
        );
    }

    #[test]
    fn opaque_env_actuator_resolves_to_a_fill_segment() {
        let model = layout(vec![component("action/gripper")]);
        let env = layout(vec![component("action/gripper"), opaque(2, 0.25)]);
        let plan = plan(&model, &env, &mut Vec::new()).unwrap();
        assert_eq!(plan.in_dim, 1);
        assert_eq!(plan.segments.len(), 2);
        assert!(plan.segments[0].role.is_some());
        assert_eq!(plan.segments[1].role, None);
        assert_eq!(plan.segments[1].fill, Some((2, 0.25)));
    }

    #[test]
    fn optional_roled_actuator_with_no_model_output_resolves_to_a_fill_segment() {
        let model = layout(vec![component("action/gripper")]);
        let mut base = component("x/base_motion");
        base.dim = 4;
        base.optional = true;
        base.fill = 0.0;
        let env = layout(vec![component("action/gripper"), base]);
        let plan = plan(&model, &env, &mut Vec::new()).unwrap();
        assert_eq!(plan.in_dim, 1);
        assert_eq!(plan.segments.len(), 2);
        assert_eq!(plan.segments[1].role.as_deref(), Some("x/base_motion"));
        assert_eq!(plan.segments[1].fill, Some((4, 0.0)));
    }

    #[test]
    fn optional_role_the_model_does_output_is_driven_normally() {
        let model = layout(vec![component("action/gripper")]);
        let mut env_gripper = component("action/gripper");
        env_gripper.optional = true;
        let env = layout(vec![env_gripper]);
        let plan = plan(&model, &env, &mut Vec::new()).unwrap();
        assert_eq!(plan.segments.len(), 1);
        assert_eq!(plan.segments[0].fill, None);
        assert_eq!(plan.in_dim, 1);
    }

    #[test]
    fn non_optional_unmatched_role_still_errors() {
        let model = layout(vec![component("action/gripper")]);
        let env = layout(vec![
            component("action/gripper"),
            component("x/base_motion"),
        ]);
        let error = plan(&model, &env, &mut Vec::new()).unwrap_err();
        assert_eq!(error.code, ErrorCode::MissingRole);
        assert!(error.message.contains("env action needs role"));
    }

    #[test]
    fn action_dims_are_checked_per_rule() {
        use super::check_action_dims;

        let rot = |dim: u32, encoding: Option<RotationEncoding>| Actuator {
            dim,
            encoding: encoding.map(ActionEncoding::Native),
            ..component("custom/rot")
        };
        let custom = |to_base: bool, dim: u32| Actuator {
            encoding: custom_rot6d(to_base),
            ..rot(dim, None)
        };
        let quat = Some(RotationEncoding::QuatXyzw);
        let euler = Some(RotationEncoding::EulerXyz);
        let scaled = Actuator {
            axis_scale: Some(vec![1.0; 4]),
            ..rot(4, quat)
        };
        let offset = Actuator {
            axis_offset: Some(vec![0.0; 4]),
            ..rot(4, quat)
        };
        let pos = |dim: u32| Actuator {
            dim,
            ..component("action/delta_eef_pos")
        };
        let cases: Vec<(&str, Actuator, Actuator, Option<ErrorCode>)> = vec![
            ("the role's fixed dims", pos(3), pos(3), None),
            (
                "off the role's fixed dims",
                pos(2),
                pos(2),
                Some(ErrorCode::DimMismatch),
            ),
            (
                "a custom with its action arm",
                custom(true, 6),
                rot(6, Some(RotationEncoding::Rot6d)),
                None,
            ),
            (
                "a custom without it",
                custom(false, 6),
                rot(6, Some(RotationEncoding::Rot6d)),
                Some(ErrorCode::Unsupported),
            ),
            (
                "an env custom off its base width",
                rot(3, Some(RotationEncoding::Rot6d)),
                custom(true, 3),
                Some(ErrorCode::DimMismatch),
            ),
            ("a quaternion to Euler", rot(4, quat), rot(3, euler), None),
            (
                "a model dim off its encoding",
                rot(3, quat),
                rot(3, euler),
                Some(ErrorCode::DimMismatch),
            ),
            (
                "an env dim off its encoding",
                rot(4, quat),
                rot(4, euler),
                Some(ErrorCode::DimMismatch),
            ),
            (
                "model axis_scale across a conversion",
                scaled.clone(),
                rot(3, euler),
                Some(ErrorCode::Unsupported),
            ),
            (
                "model axis_offset across a conversion",
                offset.clone(),
                rot(3, euler),
                Some(ErrorCode::Unsupported),
            ),
            (
                "model axis corrections, no conversion",
                scaled,
                rot(4, quat),
                None,
            ),
            (
                "an encoding on the model alone",
                rot(4, quat),
                rot(4, None),
                Some(ErrorCode::EncodingMismatch),
            ),
            (
                "an encoding on the env alone",
                rot(4, None),
                rot(4, quat),
                Some(ErrorCode::EncodingMismatch),
            ),
            (
                "no encoding, the same dims",
                rot(2, None),
                rot(2, None),
                None,
            ),
            (
                "no encoding, other dims",
                rot(2, None),
                rot(3, None),
                Some(ErrorCode::DimMismatch),
            ),
            (
                "one encoding, other dims",
                offset,
                rot(3, quat),
                Some(ErrorCode::DimMismatch),
            ),
        ];
        for (what, model, env, want) in cases {
            let role = model.role.clone().expect("a role");
            let got = check_action_dims(&model, &env, &role).err().map(|e| e.code);
            assert_eq!(got, want, "{what}");
        }
    }

    #[test]
    fn a_unit_mismatch_is_the_factor_that_rescales_it() {
        use super::check_unit;
        use crate::advisory::AdvisorySeverity;
        use rlmesh_protocol::spec::projection::Projection;

        let side = |unit: Option<f64>, range: Option<(f64, f64)>, scale: Option<f64>| Actuator {
            unit,
            range,
            scale,
            ..component("action/delta_eef_pos")
        };
        let allowed = || Projections::allowing(&[Projection::ConvertUnits]);
        let cases: Vec<(&str, Actuator, Actuator, bool, Option<f64>)> = vec![
            (
                "no units",
                side(None, None, None),
                side(None, None, None),
                false,
                None,
            ),
            (
                "equal units",
                side(Some(1000.0), None, None),
                side(Some(1000.0), None, None),
                false,
                None,
            ),
            (
                "within a relative 1e-9",
                side(Some(1000.0), None, None),
                side(Some(1000.0 * (1.0 + 1e-10)), None, None),
                false,
                None,
            ),
            (
                "other units",
                side(Some(0.01), None, None),
                side(Some(0.04), None, None),
                false,
                Some(0.25),
            ),
            (
                "a range map",
                side(Some(0.04), Some((1.0, 3.0)), None),
                side(Some(0.01), Some((2.0, 10.0)), None),
                false,
                None,
            ),
            (
                "a range map the caller found the same",
                side(Some(0.04), Some((1.0, 3.0)), None),
                side(Some(0.01), Some((2.0, 10.0)), None),
                true,
                Some(4.0),
            ),
            (
                "an empty model range maps nothing",
                side(Some(0.04), Some((2.0, 2.0)), None),
                side(Some(0.01), Some((2.0, 10.0)), None),
                false,
                Some(4.0),
            ),
            (
                "both scales, by magnitude",
                side(Some(0.06), None, Some(-2.0)),
                side(Some(0.01), None, Some(3.0)),
                false,
                None,
            ),
            (
                "the model's scale alone",
                side(Some(0.06), None, Some(2.0)),
                side(Some(0.01), None, None),
                false,
                Some(3.0),
            ),
            (
                "the env's scale alone",
                side(Some(0.06), None, None),
                side(Some(0.01), None, Some(2.0)),
                false,
                Some(3.0),
            ),
        ];
        for (what, model, env, same_range, want) in cases {
            let mut advisories = Vec::new();
            let mut projections = allowed();
            let got = check_unit(
                "action/delta_eef_pos",
                &env,
                &model,
                same_range,
                &mut advisories,
                &mut projections,
            )
            .expect(what);
            match (got, want) {
                (Some(got), Some(want)) => {
                    assert!((got - want).abs() < 1e-12, "{what}: {got} != {want}")
                }
                (got, want) => assert_eq!(got, want, "{what}"),
            }
            assert!(advisories.is_empty(), "{what}: {advisories:?}");
        }
        let refused = check_unit(
            "action/delta_eef_pos",
            &side(Some(0.04), None, None),
            &side(Some(0.01), None, None),
            false,
            &mut Vec::new(),
            &mut Projections::allowing(&[]),
        )
        .unwrap_err();
        assert_eq!(refused.code, ErrorCode::ConventionMismatch);
        for (model, env, who) in [(Some(0.01), None, "model"), (None, Some(0.01), "env")] {
            let mut advisories = Vec::new();
            let got = check_unit(
                "action/delta_eef_pos",
                &side(env, None, None),
                &side(model, None, None),
                false,
                &mut advisories,
                &mut allowed(),
            )
            .expect("noted");
            assert_eq!(got, None);
            assert_eq!(advisories.len(), 1, "{who}");
            assert_eq!(advisories[0].severity, AdvisorySeverity::Info);
            assert!(
                advisories[0]
                    .message
                    .contains(&format!("only the {who} declares a unit")),
                "{}",
                advisories[0].message
            );
        }
    }
}
