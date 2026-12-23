use crate::role::apply::err;
use crate::role::apply::geometry::convert_rotation_with;
use crate::role::apply::state::{apply_affine, map_range};
use crate::role::plan::{ActionPlan, ActionSegment};
use rlmesh_protocol::spec::apply::ApplyError;
use rlmesh_protocol::spec::rotation::proper;

impl ActionPlan {
    /// The env action vector for one model action (`f32`, in model order).
    pub fn apply(&self, action: &[f32]) -> Result<Vec<f32>, ApplyError> {
        let plan = self;
        if action.len() != plan.in_dim as usize {
            return Err(err(format!(
                "expected {}-dim model action, got shape ({},)",
                plan.in_dim,
                action.len()
            )));
        }
        // A rotation with no direction left would convert into no turn at all, which nobody meant.
        let faint = |s: &ActionSegment| {
            let turn = action.get(s.start as usize..s.stop as usize);
            let turn = turn.map(|turn| turn.iter().map(|v| f64::from(*v)).collect::<Vec<_>>());
            s.fill.is_none()
                && s.src_encoding
                    .zip(turn)
                    .is_some_and(|(from, turn)| proper(&turn, from).is_none())
        };
        let lost = |plan: &ActionPlan| {
            action.iter().any(|v| !v.is_finite()) || plan.segments.iter().any(faint)
        };
        if plan.drops_nonfinite && lost(plan) {
            let width = |s: &ActionSegment| match (s.fill, s.dst_encoding) {
                (Some((width, _)), _) => width,
                (None, Some(encoding)) => encoding.width(),
                (None, None) => s.stop - s.start,
            };
            let width = plan.segments.iter().map(width).sum::<u32>();
            return Ok(vec![f32::INFINITY; width as usize]);
        }
        let mut pieces: Vec<f32> = Vec::new();
        for segment in &plan.segments {
            if let Some((width, value)) = segment.fill {
                pieces.extend(core::iter::repeat_n(value as f32, width as usize));
                continue;
            }
            let mut piece: Vec<f32> =
                action[segment.start as usize..segment.stop as usize].to_vec();
            if let (Some(src), Some(dst)) = (segment.src_encoding, segment.dst_encoding)
                && src != dst
            {
                piece = convert_rotation_with(&piece, src, dst, None)?;
            }
            if let (Some(src_range), Some(dst_range)) = (segment.src_range, segment.dst_range) {
                map_range(&mut piece, src_range, dst_range)?;
            }
            let reflect = segment.working_range.map_or(0.0, |(low, high)| low + high);
            let mapped = piece;
            let mut piece = corrected(segment, &mapped, reflect, true);
            if segment.binarize {
                // The decision keeps `invert` a sign change, so a declared `threshold` splits where it
                // always has; with none, the split is the working range's middle, carried through
                // the same signs and scales (zero for a range symmetric about zero).
                let mut decision = corrected(segment, &mapped, 0.0, true);
                let thresholded = segment.threshold.is_some() || segment.model_threshold.is_some();
                if !thresholded && reflect != 0.0 {
                    let middle = corrected(
                        segment,
                        &vec![(reflect / 2.0) as f32; mapped.len()],
                        0.0,
                        false,
                    );
                    let zero = corrected(segment, &vec![0.0; mapped.len()], 0.0, false);
                    for ((entry, middle), zero) in decision.iter_mut().zip(middle).zip(zero) {
                        *entry -= middle - zero;
                    }
                }
                let (low, high) = segment.binary_levels;
                for (entry, decided) in piece.iter_mut().zip(decision) {
                    // TODO: verify intended binary-gripper behavior at raw 0.0. A robot is only
                    // ever given one of the two levels.
                    if thresholded || decided != 0.0 || plan.drops_nonfinite {
                        *entry = if decided >= 0.0 { high } else { low } as f32;
                    }
                }
            }
            if let Some((low, high)) = segment.clip {
                let (low, high) = (low as f32, high as f32);
                for entry in &mut piece {
                    *entry = entry.clamp(low, high);
                }
            }
            pieces.extend(piece);
        }
        if let Some((low, high)) = plan.clip {
            let (low, high) = (low as f32, high as f32);
            for entry in &mut pieces {
                *entry = entry.clamp(low, high);
            }
        }
        Ok(pieces)
    }
}

/// An element of a thresholded binary command that decides the same for every value in its
/// working range.
pub(in crate::role) struct StuckSplit {
    pub(in crate::role) element: usize,
    /// Where the decision changes, in the working range's units; `None` when it never does.
    pub(in crate::role) split: Option<f64>,
    /// The split is on the edge of the working range, which decides as the rest of it does.
    pub(in crate::role) at_edge: bool,
    pub(in crate::role) open: bool,
    /// The threshold that splits the working range in the middle, on the side that declares one
    /// (the env's when both do).
    pub(in crate::role) threshold: Option<f64>,
}

/// `segment` with `threshold` on the side that declares one (the env's when both do).
pub(in crate::role) fn with_threshold(
    segment: &crate::role::plan::ActionSegment,
    threshold: f64,
) -> crate::role::plan::ActionSegment {
    let mut segment = segment.clone();
    match segment.threshold {
        Some(_) => segment.threshold = Some(threshold),
        None => segment.model_threshold = Some(threshold),
    }
    segment
}

/// The elements of a thresholded binary command whose decision is the same at both ends of the
/// working range, and so throughout it.
pub(in crate::role) fn stuck_splits(segment: &crate::role::plan::ActionSegment) -> Vec<StuckSplit> {
    let (Some((low, high)), Some(declared), true) = (
        segment.working_range,
        segment.threshold.or(segment.model_threshold),
        segment.binarize,
    ) else {
        return Vec::new();
    };
    let width = (segment.stop - segment.start) as usize;
    let decision = |segment: &_, x: f64| corrected(segment, &vec![x as f32; width], 0.0, true);
    let middle = (low + high) / 2.0;
    let raised = with_threshold(segment, declared + 1.0);
    let ends = decision(segment, low)
        .into_iter()
        .zip(decision(segment, high));
    let line = decision(segment, 0.0)
        .into_iter()
        .zip(decision(segment, 1.0));
    let centre = decision(segment, middle)
        .into_iter()
        .zip(decision(&raised, middle));
    ends.zip(line)
        .zip(centre)
        .enumerate()
        .filter_map(|(element, (((at_low, at_high), (d0, d1)), (dm, raised)))| {
            let slope = f64::from(d1 - d0);
            // A split declared on an edge may land beside it once rounded to f32.
            let rounding = 4.0 * f64::from(f32::EPSILON) * slope.abs() * low.abs().max(high.abs());
            let same = |slack: f64| (f64::from(at_low) >= -slack) == (f64::from(at_high) >= -slack);
            if !same(0.0) && !same(rounding) {
                return None;
            }
            let per_threshold = f64::from(dm - raised);
            Some(StuckSplit {
                element,
                split: (slope != 0.0).then(|| f64::from((0.0 - f64::from(d0) / slope) as f32)),
                at_edge: slope != 0.0 && f64::from(at_low.abs().min(at_high.abs())) <= rounding,
                open: dm >= 0.0,
                threshold: (slope != 0.0 && per_threshold != 0.0).then(|| {
                    let span = (slope * (high - low) / per_threshold).abs();
                    // The decision is in f32: digits this far below the span are its rounding.
                    let digit = 10_f64.powf(span.log10().floor() - 4.0);
                    ((declared + f64::from(dm) / per_threshold) / digit).round() * digit
                }),
            })
        })
        .collect()
}

/// The model-side corrections, the unit and polarity bridges, the reorder onto the env's axes,
/// then the env-side corrections. `invert` and the polarity flip reflect about `reflect / 2`
/// (zero is a sign change); `thresholds` false leaves both sides' `threshold` out.
pub(in crate::role) fn corrected(
    segment: &crate::role::plan::ActionSegment,
    mapped: &[f32],
    reflect: f64,
    thresholds: bool,
) -> Vec<f32> {
    let mut piece = mapped.to_vec();
    apply_affine(
        &mut piece,
        segment.model_scale,
        segment.model_axis_scale.as_deref(),
        segment.model_offset,
        segment.model_axis_offset.as_deref(),
        segment.model_invert,
        segment.model_threshold.filter(|_| thresholds),
        reflect,
    );
    if let Some(factor) = segment.unit_factor {
        for entry in &mut piece {
            *entry = (f64::from(*entry) * factor) as f32;
        }
    }
    if segment.flip.is_some() {
        for entry in &mut piece {
            *entry = (reflect - f64::from(*entry)) as f32;
        }
    }
    if let Some(scatter) = &segment.scatter {
        piece = scatter
            .iter()
            .map(|&model_index| piece[model_index as usize])
            .collect();
    }
    apply_affine(
        &mut piece,
        segment.scale,
        segment.axis_scale.as_deref(),
        segment.offset,
        segment.axis_offset.as_deref(),
        segment.invert,
        segment.threshold.filter(|_| thresholds),
        reflect,
    );
    piece
}

#[cfg(test)]
mod tests;
