use crate::role::apply::err;
use crate::role::apply::geometry::convert_rotation_with;
use crate::role::apply::state::{apply_affine, map_range};
use crate::role::plan::ActionPlan;
use rlmesh_protocol::spec::apply::ApplyError;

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
                    // TODO: verify intended binary-gripper behavior at raw 0.0.
                    if thresholded || decided != 0.0 {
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

/// For a thresholded binary command, each element whose split lies outside the working range, so
/// every value in that range lands on one side: its index, the split in the working range's
/// units (`None` when the decision does not depend on the value), and whether it is always open.
pub(in crate::role) fn stuck_splits(
    segment: &crate::role::plan::ActionSegment,
) -> Vec<(usize, Option<f64>, bool)> {
    let thresholded = segment.threshold.is_some() || segment.model_threshold.is_some();
    let Some((low, high)) = segment.working_range else {
        return Vec::new();
    };
    if !segment.binarize || !thresholded {
        return Vec::new();
    }
    let width = (segment.stop - segment.start) as usize;
    let at = |x: f64| corrected(segment, &vec![x as f32; width], 0.0, true);
    let (zero, one, middle) = (at(0.0), at(1.0), at((low + high) / 2.0));
    let mut stuck = Vec::new();
    for (index, ((d0, d1), dm)) in zero.iter().zip(&one).zip(&middle).enumerate() {
        let slope = f64::from(d1 - d0);
        let split = (slope != 0.0).then(|| -f64::from(*d0) / slope);
        if !split.is_some_and(|split| (low..=high).contains(&split)) {
            stuck.push((index, split, *dm >= 0.0));
        }
    }
    stuck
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
