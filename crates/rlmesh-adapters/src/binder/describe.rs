use core::fmt::Write as _;

use crate::advisory::Advisory;
use crate::binder::fmt::{number, quoted, quoted_range};
use crate::binder::frames::{Attr, FrameRef};
use crate::binder::plan::{ActionSegment, Binding, ImagePlan, ObsPlan, StatePlan, TextPlan};
use crate::spec::StackPad;
use rlmesh_protocol::spec::controller::ImageLayout;
use rlmesh_protocol::spec::plan::Fit;

fn describe_obs_plan(plan: &ObsPlan) -> String {
    match plan {
        ObsPlan::Image(image) => describe_image(image),
        ObsPlan::State(state) => describe_state(state),
        ObsPlan::Text(text) => describe_text(text),
        ObsPlan::Custom(custom) => {
            format!(
                "{} <- custom transform",
                quoted(&custom.placement.to_string())
            )
        }
    }
}

pub(crate) fn binding_advisories(adapter: &Binding) -> Vec<Advisory> {
    let mut notes: Vec<Advisory> = Vec::new();
    for plan in &adapter.obs_plans {
        match plan {
            ObsPlan::Image(image) if image.zero_fill.is_some() => {
                notes.push(Advisory::caution(format!(
                    "image {}: the env provides no source camera; using a blank (zero) frame",
                    quoted(&image.placement.to_string())
                )))
            }
            ObsPlan::Image(image) if image.size.is_some() => match image.fit {
                Fit::Crop => notes.push(Advisory::info(format!(
                    "image {}: aspect crop drops edge pixels",
                    quoted(&image.placement.to_string())
                ))),
                Fit::Pad => notes.push(Advisory::info(format!(
                    "image {}: aspect pad adds letterbox borders",
                    quoted(&image.placement.to_string())
                ))),
                Fit::Stretch => {}
            },
            ObsPlan::State(state) => {
                let absent: Vec<String> = state
                    .pieces
                    .iter()
                    .filter_map(|piece| {
                        let role = quoted(piece.absent_role.as_deref()?);
                        Some(match piece.part.as_deref() {
                            Some(part) => format!("{role} (part {})", quoted(part)),
                            None => role,
                        })
                    })
                    .collect();
                if !absent.is_empty() {
                    notes.push(Advisory::caution(format!(
                        "state {}: {} component(s) zero-filled because the env offers no match for {}",
                        quoted(&state.placement.to_string()),
                        absent.len(),
                        absent.join(", ")
                    )));
                }
            }
            _ => {}
        }
    }
    for segment in &adapter.action_plan.segments {
        if let (Some(role), Some((width, value))) = (&segment.role, segment.fill) {
            notes.push(Advisory::caution(format!(
                "action {}: the model does not output this optional role; \
                 fabricating {width} dim(s) of {value}",
                quoted(role)
            )));
        }
    }
    notes
}

pub(crate) fn describe_binding(adapter: &Binding) -> String {
    let mut lines: Vec<String> = vec!["observation:".to_owned()];
    for plan in &adapter.obs_plans {
        lines.push(format!("  {}", describe_obs_plan(plan)));
    }
    lines.push("action:".to_owned());
    for segment in &adapter.action_plan.segments {
        lines.push(format!("  {}", describe_segment(segment)));
    }
    if let Some(clip) = adapter.action_plan.clip {
        lines.push(format!("  clip to {}", quoted_range(clip)));
    }
    lines.join("\n")
}

fn write_geometry(note: &mut String, attr: Attr, value: Option<&FrameRef>) {
    if let Some(value) = value {
        let _ = write!(note, "{}{value}", attr.sigil());
    }
}

fn write_part(note: &mut String, part: Option<&str>) {
    if let Some(part) = part {
        let _ = write!(note, "#{part}");
    }
}

fn axis_list(values: &[f64], labels: Option<&[String]>) -> String {
    let entries: Vec<String> = values
        .iter()
        .enumerate()
        .map(
            |(index, value)| match labels.and_then(|labels| labels.get(index)) {
                Some(label) => format!("{label}:{}", number(*value)),
                None => number(*value),
            },
        )
        .collect();
    format!("[{}]", entries.join(","))
}

fn axis_affine_tokens(
    axis_scale: Option<&[f64]>,
    axis_offset: Option<&[f64]>,
    labels: Option<&[String]>,
) -> Vec<String> {
    let mut tokens = Vec::new();
    if let Some(scale) = axis_scale {
        tokens.push(format!("*{}", axis_list(scale, labels)));
    }
    if let Some(offset) = axis_offset {
        tokens.push(format!("+{}", axis_list(offset, labels)));
    }
    tokens
}

/// In the order they are applied: `value * scale + offset`.
fn affine_tokens(
    (scale, axis_scale): (Option<f64>, Option<&[f64]>),
    (offset, axis_offset): (Option<f64>, Option<&[f64]>),
    labels: Option<&[String]>,
) -> Vec<String> {
    let mut tokens: Vec<String> = scale
        .map(|scale| format!("*{}", number(scale)))
        .into_iter()
        .collect();
    tokens.extend(axis_affine_tokens(axis_scale, axis_offset, labels));
    if let Some(offset) = offset {
        let sign = if offset.is_sign_negative() { "" } else { "+" };
        tokens.push(format!("{sign}{}", number(offset)));
    }
    tokens
}

fn index_list(indices: &[u32]) -> String {
    indices
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn describe_segment(segment: &ActionSegment) -> String {
    if let Some((width, value)) = segment.fill {
        return match &segment.role {
            Some(role) => {
                let mut note = format!(
                    "{} <- fill {value} ({width}d; model did not output this optional role)",
                    quoted(role)
                );
                write_part(&mut note, segment.part.as_deref());
                note
            }
            None => format!("(opaque {width}d) <- fill {value}"),
        };
    }
    let role = segment.role.as_deref().unwrap_or("?");
    let mut note = format!(
        "{} <- model[{}:{}]",
        quoted(role),
        segment.start,
        segment.stop
    );
    if segment.src_encoding != segment.dst_encoding {
        let src = segment
            .src_encoding
            .expect("conversions require both encodings");
        let dst = segment
            .dst_encoding
            .expect("conversions require both encodings");
        let _ = write!(note, " ({}->{})", src.name(), dst.name());
    }
    if let (Some(src_range), Some(dst_range)) = (segment.src_range, segment.dst_range) {
        let _ = write!(
            note,
            " (range {}->{})",
            quoted_range(src_range),
            quoted_range(dst_range)
        );
    }
    let mut model_affine = affine_tokens(
        (segment.model_scale, segment.model_axis_scale.as_deref()),
        (segment.model_offset, segment.model_axis_offset.as_deref()),
        segment.model_labels.as_deref(),
    );
    let invert = match segment.working_range {
        Some(range) if range.0 + range.1 != 0.0 && !segment.binarize => {
            format!("invert within {}", quoted_range(range))
        }
        _ => "invert".to_owned(),
    };
    if segment.model_invert {
        model_affine.push(invert.clone());
    }
    if let Some(threshold) = segment.model_threshold {
        model_affine.push(format!("-{}", number(threshold)));
    }
    if !model_affine.is_empty() {
        let _ = write!(note, " (model {})", model_affine.join(" "));
    }
    if let Some(scatter) = &segment.scatter {
        let _ = write!(note, " perm[{}]", index_list(scatter));
    }
    if let Some(scale) = segment.scale {
        let _ = write!(note, " (*{scale})");
    }
    for token in axis_affine_tokens(
        segment.axis_scale.as_deref(),
        segment.axis_offset.as_deref(),
        segment.labels.as_deref(),
    ) {
        let _ = write!(note, " ({token})");
    }
    if let Some(offset) = segment.offset {
        let _ = write!(note, " (+{})", number(offset));
    }
    if segment.invert {
        let _ = write!(note, " ({invert})");
    }
    if let Some(threshold) = segment.threshold {
        let _ = write!(note, " (-{threshold})");
    }
    if segment.binarize {
        let thresholded = segment.threshold.is_some() || segment.model_threshold.is_some();
        let middle = match segment.working_range {
            Some((low, high)) if !thresholded && low + high != 0.0 => Some((low + high) / 2.0),
            _ => None,
        };
        let (low, high) = segment.binary_levels;
        match middle {
            None if (low, high) == (-1.0, 1.0) => note.push_str(" (sign)"),
            None => {
                let _ = write!(note, " (snap to {} or {})", number(low), number(high));
            }
            Some(middle) => {
                let _ = write!(
                    note,
                    " (snap to {} or {}, split at {})",
                    number(low),
                    number(high),
                    number(middle)
                );
            }
        }
    }
    if let Some(range) = segment.working_range {
        for stuck in crate::binder::apply::stuck_splits(segment) {
            let element = if segment.stop - segment.start > 1 {
                format!(" element {}", stuck.element)
            } else {
                String::new()
            };
            let at = stuck.split.map_or("nowhere".to_owned(), number);
            let state = match (stuck.always, stuck.open) {
                (false, _) => "unchecked",
                (true, true) => "always open",
                (true, false) => "always closed",
            };
            let _ = write!(
                note,
                " ({state}{element}: split at {at} is {} {})",
                if stuck.at_edge {
                    "at the edge of"
                } else {
                    "outside"
                },
                quoted_range(range)
            );
        }
    }
    if let Some(clip) = segment.clip {
        let _ = write!(note, " (clip to {})", quoted_range(clip));
    }
    write_geometry(&mut note, Attr::Frame, segment.frame.as_ref());
    write_geometry(&mut note, Attr::Reference, segment.reference.as_ref());
    write_part(&mut note, segment.part.as_deref());
    note
}

fn describe_image(plan: &ImagePlan) -> String {
    if let Some((height, width, channels)) = plan.zero_fill {
        let mut note = format!(
            "{} <- zeros({height}x{width}x{channels})",
            quoted(&plan.placement.to_string())
        );
        write_part(&mut note, plan.part.as_deref());
        return note;
    }
    let mut steps: Vec<String> = Vec::new();
    if let Some((height, width)) = plan.render {
        steps.push(format!("render {height}x{width}"));
    }
    if plan.src_layout != ImageLayout::Hwc {
        steps.push(format!("{}->hwc", plan.src_layout.name()));
    }
    if plan.flip {
        steps.push("flip 180".to_owned());
    }
    if let Some(quality) = plan.jpeg_quality {
        steps.push(format!("jpeg q{quality}"));
    }
    if let Some(crop) = &plan.crop {
        let mut step = if crop.slice {
            format!("crop {:.3} (slice)", crop.fraction)
        } else {
            format!("zoom {:.3}", crop.fraction)
        };
        if let Some(area) = crop.area {
            let _ = write!(step, " (crop {:.1}% area)", area * 100.0);
        }
        if let Some((height, width)) = crop.cut {
            let _ = write!(step, " -> {height}x{width}");
        }
        steps.push(step);
    }
    if let Some((height, width)) = plan.size {
        steps.push(format!(
            "resize {height}x{width} ({})",
            plan.resample.name()
        ));
    }
    if plan.swap_rb {
        steps.push("bgr".to_owned());
    }
    if let Some((low, high)) = plan.normalize {
        if (low, high) == (0.0, 1.0) {
            steps.push("normalize /255".to_owned());
        } else {
            steps.push(format!("normalize [{low}, {high}]"));
        }
    }
    steps.push(plan.dtype.name().to_owned());
    if plan.dst_layout != ImageLayout::Hwc {
        steps.push(format!("hwc->{}", plan.dst_layout.name()));
    }
    if plan.lead_dims > 0 {
        steps.push(format!("+{} lead dims", plan.lead_dims));
    }
    if let Some(offsets) = &plan.offsets {
        let listed: Vec<String> = offsets.iter().map(i32::to_string).collect();
        steps.push(format!("stack {} @[{}]", plan.stack, listed.join(",")));
    }
    if plan.stack_pad != StackPad::First {
        steps.push("pad black".to_owned());
    }
    let mut source = quoted(&plan.source.to_string());
    write_part(&mut source, plan.part.as_deref());
    format!(
        "{} <- image {} ({})",
        quoted(&plan.placement.to_string()),
        source,
        steps.join(", ")
    )
}

fn describe_state(plan: &StatePlan) -> String {
    let mut parts: Vec<String> = Vec::new();
    for piece in &plan.pieces {
        if let Some(action) = &piece.previous {
            let mut note = format!("previous {}", action.role);
            if let Some(gather) = &piece.gather {
                let _ = write!(note, " perm[{}]", index_list(gather));
            }
            let _ = write!(
                note,
                " (fill {})",
                number(piece.fill.expect("action pieces carry their fill"))
            );
            write_part(&mut note, piece.part.as_deref());
            parts.push(note);
            continue;
        }
        if let Some(fill) = piece.fill {
            let width = piece.dim.expect("fill pieces always carry a width");
            let mut note = match (piece.absent_role.is_some(), fill == 0.0) {
                (true, true) => format!("zeros({width})"),
                (true, false) => format!("fill({width})={}", number(fill)),
                (false, _) => format!("const({width})={}", number(fill)),
            };
            let affine = axis_affine_tokens(
                piece.axis_scale.as_deref(),
                piece.axis_offset.as_deref(),
                piece.labels.as_deref(),
            );
            if !affine.is_empty() {
                let _ = write!(note, " ({})", affine.join(" "));
            }
            write_part(&mut note, piece.part.as_deref());
            parts.push(note);
            continue;
        }
        let mut note = piece.source.to_string();
        if let Some(offset) = piece.src_offset {
            let width = piece.src_dim.expect("layout fields carry src_dim");
            let _ = write!(note, "[{offset}:{}]", offset + width);
        }
        if let Some(gather) = &piece.gather {
            let _ = write!(note, " perm[{}]", index_list(gather));
        }
        if piece.src_encoding != piece.dst_encoding {
            let src = piece
                .src_encoding
                .expect("conversions require both encodings");
            let dst = piece
                .dst_encoding
                .expect("conversions require both encodings");
            let _ = write!(note, " ({}->{})", src.name(), dst.name());
        }
        if let Some(index) = piece.index {
            let _ = write!(note, "[{index}]");
        } else if let Some(dim) = piece.dim {
            // Only a cut that narrows the env's slice further.
            if piece.src_dim != Some(dim) && piece.gather.is_none() {
                let _ = write!(note, "[:{dim}]");
            }
        }
        if let (Some(src), Some(dst)) = (piece.src_range, piece.dst_range) {
            let _ = write!(
                note,
                " (range {}->{})",
                quoted_range(src),
                quoted_range(dst)
            );
        }
        if piece.post_rotate.is_some() {
            note.push_str(" (post_rotate)");
        }
        let affine = affine_tokens(
            (piece.scale, piece.axis_scale.as_deref()),
            (piece.offset, piece.axis_offset.as_deref()),
            piece.labels.as_deref(),
        );
        if !affine.is_empty() {
            let _ = write!(note, " ({})", affine.join(" "));
        }
        write_geometry(&mut note, Attr::Frame, piece.frame.as_ref());
        write_part(&mut note, piece.part.as_deref());
        write_geometry(&mut note, Attr::Provenance, piece.provenance.as_ref());
        parts.push(note);
    }
    let mut suffix = String::new();
    if let Some((low, high)) = plan.clip {
        let _ = write!(suffix, " clip[{},{}]", number(low), number(high));
    }
    if let Some(pad_to) = plan.pad_to {
        let _ = write!(suffix, ", pad to {pad_to}");
    }
    format!(
        "{} <- concat({}){}",
        quoted(&plan.placement.to_string()),
        parts.join(", "),
        suffix
    )
}

fn describe_text(plan: &TextPlan) -> String {
    let source = match &plan.source {
        None => format!(
            "fill {}",
            match &plan.fill {
                Some(fill) => quoted(fill),
                None => "None".to_owned(),
            }
        ),
        Some(source) => quoted(&source.to_string()),
    };
    format!("{} <- text {}", quoted(&plan.placement.to_string()), source)
}
