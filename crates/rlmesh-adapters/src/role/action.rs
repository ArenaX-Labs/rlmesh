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
        drops_nonfinite: env.iter().any(|a| a.drops_nonfinite),
    })
}

/// Warns when a thresholded binary command decides the same for every value in its working range.
fn stuck_binary_advisory(role: &str, segment: &ActionSegment, advisories: &mut Vec<Advisory>) {
    let Some((low, high)) = segment.working_range else {
        return;
    };
    use crate::role::apply::{stuck_splits, with_threshold};
    let width = segment.stop - segment.start;
    // One threshold serves every element, so one that frees only some of them is no advice.
    let frees_all = |threshold: &f64| stuck_splits(&with_threshold(segment, *threshold)).is_empty();
    for stuck in stuck_splits(segment) {
        let element = if width > 1 {
            format!(" element {}", stuck.element)
        } else {
            String::new()
        };
        let at = stuck
            .split
            .map_or("nowhere".to_owned(), |split| format!("{}", split as f32));
        let fix = stuck
            .threshold
            .filter(frees_all)
            .map_or(String::new(), |threshold| {
                format!(
                    "; set the {}'s threshold to {} to split that range in the middle",
                    if segment.threshold.is_some() {
                        "env"
                    } else {
                        "model"
                    },
                    threshold as f32
                )
            });
        advisories.push(Advisory::caution(format!(
            "action role {}{element}: its binary split is at {at}, {} its range ({low}, {high}), \
             so the command is always {}{fix}",
            quoted(role),
            if stuck.at_edge {
                "at the edge of"
            } else {
                "outside"
            },
            if stuck.open { "open" } else { "closed" }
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
        .through(model.invert, model.scale, model.axis_scale.as_deref())
        .through(env.invert, env.scale, env.axis_scale.as_deref());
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
    // The model's own scale comes before its unit, so it is no part of the gain between the two.
    let gain = range_gain * env.scale.unwrap_or(1.0).abs();
    let delivered = env_unit * gain;
    if ((model_unit - delivered) / model_unit).abs() <= 1e-9 {
        return Ok(None);
    }
    let factor = model_unit / delivered;
    let means = |scale: f64| format!("1.0 from the model is {} in SI", tidy(model_unit * scale));
    twice(
        &format!("action role {}", quoted(role)),
        (model.scale, model.axis_scale.as_deref()),
        (model_unit, delivered),
        factor,
        means,
    )?;
    projections.apply(
        Projection::ConvertUnits,
        format!(
            "action role {}: model unit {model_unit} rescaled by {factor} to the env's {env_unit}",
            quoted(role)
        ),
        ErrorCode::ConventionMismatch,
        format!(
            "action role {}: one model unit is {model_unit} but reaches the env as {delivered} \
             (env unit {env_unit} through the range map and the env's scale)",
            quoted(role)
        ),
    )?;
    Ok(Some(factor))
}

/// Refuses a model whose own scale already is the `factor` between its unit and the one `delivered`.
/// The unit is on the env's side of the scale, so the two together would convert twice, and either
/// may be the one that was meant. `means` says what the model's values are at a scale.
pub(super) fn twice(
    of: &str,
    (scale, axis_scale): (Option<f64>, Option<&[f64]>),
    (unit, delivered): (f64, f64),
    factor: f64,
    means: impl Fn(f64) -> String,
) -> Result<()> {
    let sizes = scale
        .as_slice()
        .iter()
        .chain(axis_scale.unwrap_or_default());
    let same = |scale: &f64| (scale.abs() / factor.abs() - 1.0).abs() <= 1e-2;
    if sizes.clone().count() == 0 || !sizes.clone().all(same) {
        return Ok(());
    }
    let (once, both) = (tidy(factor.abs()), tidy(factor * factor));
    let delivered = tidy(delivered);
    Err(err(
        ErrorCode::ConventionMismatch,
        format!(
            "{of}: the scale {once} already converts between the unit {unit} and the env's \
             {delivered}, and the unit is on the env's side of the spec's own scale and offset, so \
             together they convert twice. If {}, keep the scale and write unit={delivered}. If {}, \
             write unit={delivered} and scale={both}",
            means(1.0),
            means(factor.abs())
        ),
    ))
}

/// `value` to six significant digits.
pub(super) fn tidy(value: f64) -> f64 {
    format!("{value:.5e}").parse().unwrap_or(value)
}

#[cfg(test)]
mod tests;
