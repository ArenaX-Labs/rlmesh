//! Pure verdict and comparison helpers the checks share: action spreads,
//! replay divergence, conformance, the probe's actions and the
//! contract-branch verdict.

use rlmesh_spaces::spaces::SpaceKind;
use rlmesh_spaces::{
    BoxBounds, BoxSpec, Conformance, DType, Scalar, SpaceSpec, SpaceValue, Tensor, assemble_value,
    conform, decode_scalars, encode_scalars, leaf_specs,
};
use serde_json::Value;

use super::report::{CheckStatus, ProbeCheck};

pub(super) const IMAGE_REPLAY_ATOL: f64 = 2.0;
pub(super) const IMAGE_REPLAY_MAX_FRACTION: f64 = 0.01;
pub(super) const ENV_STEP_SEED: u64 = 0x5EED_0057;
pub(super) const ENV_BRANCH_METADATA_KEY: &str = rlmesh_adapters::v1::ENV_BRANCH_METADATA_KEY;

pub(super) type Frames = Vec<Vec<SpaceValue>>;

pub(super) fn first_difference(live: &Value, declared: &Value) -> Option<String> {
    diff_at(live, declared, "$")
}

fn diff_at(live: &Value, declared: &Value, path: &str) -> Option<String> {
    match (live, declared) {
        (Value::Number(a), Value::Number(b)) => {
            (a.as_f64() != b.as_f64()).then(|| format!("{path}: {a} vs declared {b}"))
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return Some(format!(
                    "{path}: {} item(s) vs declared {}",
                    a.len(),
                    b.len()
                ));
            }
            a.iter()
                .zip(b)
                .enumerate()
                .find_map(|(i, (x, y))| diff_at(x, y, &format!("{path}[{i}]")))
        }
        (Value::Object(a), Value::Object(b)) => {
            let mut keys: Vec<&String> = a.keys().chain(b.keys()).collect();
            keys.sort();
            keys.dedup();
            keys.into_iter().find_map(|key| {
                let x = a.get(key).unwrap_or(&Value::Null);
                let y = b.get(key).unwrap_or(&Value::Null);
                diff_at(x, y, &format!("{path}.{key}"))
            })
        }
        (a, b) if a == b => None,
        (a, b) => Some(format!("{path}: {a} vs declared {b}")),
    }
}

pub(super) fn env_contract_check(
    contracts: &Value,
    served_branch: &Value,
    served_tags: &Value,
) -> ProbeCheck {
    let name = "env_contract";
    if !contracts.is_object() {
        return ProbeCheck::skipped(
            name,
            "the image's describe envelope declares no contract branches (a factory with no tag_params serves one contract)",
        );
    }
    if let Some(error) = contracts.get("error").and_then(Value::as_str) {
        return ProbeCheck::new(
            name,
            CheckStatus::Fail,
            format!(
                "the image's contract-branch table is an error badge: {error}; nothing can say which protocol this env serves"
            ),
        )
        .tag("env_contracts_unusable");
    }
    if !served_branch.is_object() {
        return ProbeCheck::new(
            name,
            CheckStatus::Fail,
            format!(
                "the image declares contract branches but the running env stamps no {ENV_BRANCH_METADATA_KEY}; nothing can tell which branch it is serving"
            ),
        )
        .tag("env_branch_missing");
    }
    let Some(branches) = contracts.get("branches").and_then(Value::as_array) else {
        return ProbeCheck::new(
            name,
            CheckStatus::Fail,
            "the image's contract-branch table carries no branches list".to_string(),
        )
        .tag("env_contracts_unusable");
    };
    let Some(declared) = branches
        .iter()
        .find(|branch| branch.get("params") == Some(served_branch))
    else {
        let known: Vec<String> = branches
            .iter()
            .filter_map(|branch| branch.get("params"))
            .map(ToString::to_string)
            .collect();
        return ProbeCheck::new(
            name,
            CheckStatus::Fail,
            format!(
                "the env serves contract branch {served_branch}, which its own describe envelope does not declare (it lists {}); the image's label and its code disagree",
                known.join(", ")
            ),
        )
        .tag("env_branch_undeclared");
    };
    let declared_tags = declared.get("env_tags").cloned().unwrap_or(Value::Null);
    match first_difference(served_tags, &declared_tags) {
        Some(diff) => ProbeCheck::new(
            name,
            CheckStatus::Fail,
            format!(
                "the env serves contract branch {served_branch} but its tags differ from the ones that branch declares: {diff}"
            ),
        )
        .tag("env_contract_tags_mismatch"),
        None => ProbeCheck::new(
            name,
            CheckStatus::Pass,
            format!(
                "the env serves contract branch {served_branch}, and its live tags match the ones that branch declares"
            ),
        ),
    }
}

pub(super) enum Drift {
    Shape,
    Within(f64),
    Beyond(f64),
}

pub(super) fn replay_drift(delta: Option<f64>, tolerance: f64) -> Drift {
    match delta {
        None => Drift::Shape,
        Some(delta) if delta <= tolerance => Drift::Within(delta),
        Some(delta) => Drift::Beyond(delta),
    }
}

pub(super) fn stateful_check(
    replay: f64,
    tolerance: f64,
    after_reset: Result<Option<f64>, String>,
) -> ProbeCheck {
    let check = ProbeCheck::new("stateless", CheckStatus::Warn, String::new())
        .tag("stateful")
        .metric("replayMaxAbsDiff", replay)
        .metric("tolerance", tolerance);
    match after_reset {
        Ok(Some(after)) if after <= tolerance => ProbeCheck {
            detail: format!(
                "replaying input A around input B drifted {replay:.3e} (> tolerance {tolerance:.3e}); the model carries per-episode state that the episode end clears"
            ),
            ..check
        }
        .tag("resets_on_episode_end")
        .metric("resetMaxAbsDiff", after),
        Ok(Some(after)) => ProbeCheck {
            status: CheckStatus::Fail,
            detail: format!(
                "state survives the episode end: input A replayed in a fresh episode still drifted {after:.3e} (> tolerance {tolerance:.3e})"
            ),
            ..check
        }
        .metric("resetMaxAbsDiff", after),
        Ok(None) => ProbeCheck {
            status: CheckStatus::Fail,
            detail: "input A replayed in a fresh episode returned incomparable action shapes"
                .to_string(),
            ..check
        }
        .tag("nondeterministic_shape"),
        Err(error) => ProbeCheck {
            status: CheckStatus::Fail,
            detail: format!("after stateful drift {replay:.3e}: {error}"),
            ..check
        },
    }
}

pub(super) fn observation_conformance(
    name: &str,
    lanes: &[SpaceValue],
    space: &SpaceSpec,
) -> ProbeCheck {
    let mut range_warning = None;
    for (lane, observation) in lanes.iter().enumerate() {
        match conform(space, observation) {
            Conformance::Ok => {}
            Conformance::Structural(err) => {
                return ProbeCheck::new(
                    name,
                    CheckStatus::Fail,
                    format!("lane {lane} observation does not fit the observation space: {err}"),
                )
                .tag("observation_shape_mismatch");
            }
            Conformance::Range(err) => {
                range_warning.get_or_insert(format!("lane {lane}: {err}"));
            }
        }
    }
    match range_warning {
        Some(detail) => ProbeCheck::new(
            name,
            CheckStatus::Warn,
            format!("step observation out of range: {detail}"),
        )
        .tag("observation_out_of_range"),
        None => ProbeCheck::new(
            name,
            CheckStatus::Pass,
            format!(
                "step observation for {} lane(s) conforms to the observation space",
                lanes.len()
            ),
        ),
    }
}

pub(super) fn shape_check(
    name: &str,
    frames: &Frames,
    rows: usize,
    action: &SpaceSpec,
) -> ProbeCheck {
    let mut range_warning = None;
    for (frame_index, frame) in frames.iter().enumerate() {
        for (lane, value) in frame.iter().enumerate() {
            match conform(action, value) {
                Conformance::Ok => {}
                Conformance::Structural(err) => {
                    return ProbeCheck::new(
                        name,
                        CheckStatus::Fail,
                        format!(
                            "frame {frame_index} lane {lane} does not fit the action space: {err}"
                        ),
                    )
                    .tag("action_shape_mismatch");
                }
                Conformance::Range(err) => {
                    range_warning.get_or_insert(format!("frame {frame_index} lane {lane}: {err}"));
                }
            }
        }
    }
    let check = ProbeCheck::new(name, CheckStatus::Pass, String::new())
        .metric("frames", frames.len() as f64)
        .metric("rows", rows as f64);
    match range_warning {
        Some(detail) => ProbeCheck {
            status: CheckStatus::Warn,
            detail: format!("actions out of range: {detail}"),
            ..check
        }
        .tag("action_out_of_range"),
        None => ProbeCheck {
            detail: format!(
                "{} frame(s) x {rows} row(s) conform to the action space",
                frames.len()
            ),
            ..check
        },
    }
}

pub(super) struct Replay {
    pub(super) observations: Vec<SpaceValue>,
    pub(super) rewards: Vec<f64>,
    pub(super) dones: Vec<bool>,
    pub(super) reset_ms: f64,
}

#[derive(Debug, Default, PartialEq)]
pub(super) struct ReplayDivergence {
    pub(super) steps: usize,
    pub(super) state_max: f64,
    pub(super) image_max: f64,
    pub(super) image_over_fraction: f64,
    pub(super) state_first: Option<usize>,
    pub(super) image_first: Option<usize>,
}

impl ReplayDivergence {
    fn state(&mut self, index: usize, diff: f64) {
        self.state_max = self.state_max.max(diff);
        if diff > 0.0 {
            self.state_first.get_or_insert(index);
        }
    }

    fn image(&mut self, index: usize, stats: &DiffStats) {
        self.image_max = self.image_max.max(stats.max);
        let over = stats.over_atol_fraction();
        self.image_over_fraction = self.image_over_fraction.max(over);
        if over > IMAGE_REPLAY_MAX_FRACTION {
            self.image_first.get_or_insert(index);
        }
    }
}

pub(super) fn compare_replays(
    a: &Replay,
    b: &Replay,
    space: &SpaceSpec,
    image_paths: &[Vec<String>],
) -> Option<ReplayDivergence> {
    let mut divergence = ReplayDivergence {
        steps: a
            .observations
            .len()
            .min(b.observations.len())
            .saturating_sub(1),
        ..ReplayDivergence::default()
    };
    for (index, (obs_a, obs_b)) in a.observations.iter().zip(&b.observations).enumerate() {
        let mut leaves = Vec::new();
        leaf_max_diffs(space, obs_a, obs_b, Vec::new(), &mut leaves)?;
        for (path, stats) in leaves {
            if image_paths.contains(&path) {
                divergence.image(index, &stats);
            } else {
                divergence.state(index, stats.max);
            }
        }
    }
    for (step, (reward_a, reward_b)) in a.rewards.iter().zip(&b.rewards).enumerate() {
        divergence.state(step + 1, (reward_a - reward_b).abs());
    }
    for (step, (done_a, done_b)) in a.dones.iter().zip(&b.dones).enumerate() {
        divergence.state(step + 1, f64::from(done_a != done_b));
    }
    if a.observations.len() != b.observations.len() {
        divergence.state(divergence.steps, 1.0);
    }
    Some(divergence)
}

fn leaf_max_diffs(
    space: &SpaceSpec,
    a: &SpaceValue,
    b: &SpaceValue,
    path: Vec<String>,
    out: &mut Vec<(Vec<String>, DiffStats)>,
) -> Option<()> {
    match (space.spec.as_ref(), a, b) {
        (Some(SpaceKind::Dict(spec)), SpaceValue::Dict(a), SpaceValue::Dict(b)) => {
            for (key, child) in spec.keys.iter().zip(&spec.spaces) {
                let mut child_path = path.clone();
                child_path.push(key.clone());
                leaf_max_diffs(child, a.get(key)?, b.get(key)?, child_path, out)?;
            }
            Some(())
        }
        (Some(SpaceKind::Tuple(spec)), SpaceValue::Tuple(a), SpaceValue::Tuple(b)) => {
            for (index, child) in spec.spaces.iter().enumerate() {
                let mut child_path = path.clone();
                child_path.push(index.to_string());
                leaf_max_diffs(child, a.get(index)?, b.get(index)?, child_path, out)?;
            }
            Some(())
        }
        _ => {
            out.push((path, value_diff_stats(a, b)?));
            Some(())
        }
    }
}

pub(super) fn is_image_space(space: &SpaceSpec) -> bool {
    matches!(space.spec.as_ref(), Some(SpaceKind::Box(_)))
        && space.dtype == DType::Uint8
        && matches!(
            space.shape.as_slice(),
            [_, _] | [_, _, 1 | 3 | 4] | [1 | 3 | 4, _, _]
        )
}

pub(super) fn image_leaves(space: &SpaceSpec, path: Vec<String>, out: &mut Vec<Vec<String>>) {
    match space.spec.as_ref() {
        Some(SpaceKind::Box(_)) if is_image_space(space) => out.push(path),
        Some(SpaceKind::Dict(spec)) => {
            for (key, child) in spec.keys.iter().zip(&spec.spaces) {
                let mut child_path = path.clone();
                child_path.push(key.clone());
                image_leaves(child, child_path, out);
            }
        }
        _ => {}
    }
}

pub(super) fn neutral_action(space: &SpaceSpec) -> Result<SpaceValue, String> {
    probe_action(space, None)
}

pub(super) fn bounded_action(space: &SpaceSpec, seed: u64) -> Result<SpaceValue, String> {
    probe_action(space, Some(seed))
}

fn probe_action(space: &SpaceSpec, seed: Option<u64>) -> Result<SpaceValue, String> {
    let leaves = leaf_specs(space)
        .into_iter()
        .map(|spec| action_leaf(spec, seed))
        .collect::<Result<Vec<_>, _>>()?;
    assemble_value(space, leaves).map_err(|err| format!("build action: {err}"))
}

fn action_leaf(spec: &SpaceSpec, seed: Option<u64>) -> Result<SpaceValue, String> {
    let sample = |seed: u64| {
        rlmesh_spaces::sample_seeded(spec, seed).map_err(|err| format!("sample action: {err}"))
    };
    let Some(SpaceKind::Box(box_spec)) = spec.spec.as_ref() else {
        return sample(seed.unwrap_or(ENV_STEP_SEED));
    };
    let dtype = match spec.dtype {
        DType::Unspecified => DType::Float32,
        dtype => dtype,
    };
    let numel = spec.shape.iter().product::<i64>().max(0) as usize;
    let (low, high) = box_bounds(box_spec, numel, dtype);
    let drawn = match seed {
        Some(seed) => match sample(seed)? {
            SpaceValue::Box(tensor) => decode_scalars(&tensor.to_contiguous_bytes(), dtype).ok(),
            _ => None,
        },
        None => None,
    };
    let scalars: Vec<Scalar> = low
        .iter()
        .zip(&high)
        .enumerate()
        .map(
            |(index, (low, high))| match drawn.as_ref().and_then(|drawn| drawn.get(index)) {
                Some(scalar) if low.is_finite() && high.is_finite() => *scalar,
                _ => neutral_scalar(*low, *high, dtype),
            },
        )
        .collect();
    let bytes = encode_scalars(&scalars, dtype).map_err(|err| format!("encode action: {err}"))?;
    Tensor::from_slice(&bytes, &spec.shape, dtype)
        .map(SpaceValue::Box)
        .map_err(|err| format!("action tensor: {err}"))
}

fn neutral_scalar(low: f64, high: f64, dtype: DType) -> Scalar {
    let clamped_zero = 0.0_f64.max(low).min(high);
    let neutral = if low.is_finite() && high.is_finite() {
        low + (high - low) / 2.0
    } else {
        clamped_zero
    };
    match dtype {
        DType::Bool => Scalar::Bool(clamped_zero != 0.0),
        DType::Float16 | DType::Float32 | DType::Float64 => Scalar::Float(neutral),
        _ => Scalar::Int(neutral.max(low.ceil()).min(high.floor()) as i64),
    }
}

fn box_bounds(spec: &BoxSpec, numel: usize, dtype: DType) -> (Vec<f64>, Vec<f64>) {
    let typed = |bytes: &[u8], fill: f64| -> Vec<f64> {
        match decode_scalars(bytes, dtype) {
            Ok(scalars) if scalars.len() == numel => {
                scalars.into_iter().map(|s| s.to_f64(dtype)).collect()
            }
            Ok(scalars) if !scalars.is_empty() => vec![scalars[0].to_f64(dtype); numel],
            _ => vec![fill; numel],
        }
    };
    let spread = |values: &[f64], fill: f64| -> Vec<f64> {
        if values.len() == numel {
            values.to_vec()
        } else {
            vec![fill; numel]
        }
    };
    match spec.bounds.as_ref() {
        Some(BoxBounds::Uniform(bounds)) => (vec![bounds.low; numel], vec![bounds.high; numel]),
        Some(BoxBounds::Elementwise(bounds)) => (
            spread(&bounds.low, f64::NEG_INFINITY),
            spread(&bounds.high, f64::INFINITY),
        ),
        Some(BoxBounds::TypedUniform(bounds)) => (
            typed(&bounds.low, f64::NEG_INFINITY),
            typed(&bounds.high, f64::INFINITY),
        ),
        Some(BoxBounds::TypedElementwise(bounds)) => (
            typed(&bounds.low, f64::NEG_INFINITY),
            typed(&bounds.high, f64::INFINITY),
        ),
        Some(BoxBounds::Unbounded(_)) | None => {
            (vec![f64::NEG_INFINITY; numel], vec![f64::INFINITY; numel])
        }
    }
}

pub(super) fn action_range(space: &SpaceSpec) -> Option<f64> {
    let widest = |spaces: &[SpaceSpec]| spaces.iter().filter_map(action_range).reduce(f64::max);
    match space.spec.as_ref()? {
        SpaceKind::Dict(dict) => widest(&dict.spaces),
        SpaceKind::Tuple(tuple) => widest(&tuple.spaces),
        SpaceKind::Box(spec) => {
            let dtype = match space.dtype {
                DType::Unspecified => DType::Float32,
                dtype => dtype,
            };
            let typed = |bytes: &[u8]| -> Option<Vec<f64>> {
                let scalars = decode_scalars(bytes, dtype).ok()?;
                Some(scalars.into_iter().map(|s| s.to_f64(dtype)).collect())
            };
            let (low, high) = match spec.bounds.as_ref()? {
                BoxBounds::Uniform(bounds) => (vec![bounds.low], vec![bounds.high]),
                BoxBounds::Elementwise(bounds) => (bounds.low.clone(), bounds.high.clone()),
                BoxBounds::TypedUniform(bounds) => (typed(&bounds.low)?, typed(&bounds.high)?),
                BoxBounds::TypedElementwise(bounds) => (typed(&bounds.low)?, typed(&bounds.high)?),
                BoxBounds::Unbounded(_) => return None,
            };
            low.iter()
                .zip(&high)
                .map(|(low, high)| high - low)
                .filter(|span| span.is_finite() && *span > 0.0)
                .reduce(f64::max)
        }
        _ => None,
    }
}

pub(super) fn range_fraction_note(diff: f64, range: Option<f64>) -> String {
    range.map_or_else(String::new, |range| {
        format!(" ({:.1}% of the action range)", diff / range * 100.0)
    })
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub(super) struct DiffStats {
    pub(super) max: f64,
    sum: f64,
    pub(super) count: usize,
    differing: usize,
    over_atol: usize,
}

impl DiffStats {
    fn scalar(diff: f64) -> Self {
        Self {
            max: diff,
            sum: diff,
            count: 1,
            differing: usize::from(diff != 0.0),
            over_atol: usize::from(diff > IMAGE_REPLAY_ATOL),
        }
    }

    fn merge(self, other: Self) -> Self {
        Self {
            max: self.max.max(other.max),
            sum: self.sum + other.sum,
            count: self.count + other.count,
            differing: self.differing + other.differing,
            over_atol: self.over_atol + other.over_atol,
        }
    }

    fn over_atol_fraction(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.over_atol as f64 / self.count as f64
        }
    }

    fn mean(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.sum / self.count as f64
        }
    }

    fn differing_fraction(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.differing as f64 / self.count as f64
        }
    }
}

pub(super) struct TrialSpread {
    pub(super) max: f64,
    mean_sum: f64,
    differing_sum: f64,
    comparisons: usize,
    pub(super) elements: usize,
}

impl TrialSpread {
    pub(super) fn mean(&self) -> f64 {
        if self.comparisons == 0 {
            0.0
        } else {
            self.mean_sum / self.comparisons as f64
        }
    }

    pub(super) fn differing_fraction(&self) -> f64 {
        if self.comparisons == 0 {
            0.0
        } else {
            self.differing_sum / self.comparisons as f64
        }
    }
}

pub(super) fn trials_spread(trials: &[Frames]) -> Option<TrialSpread> {
    let (first, rest) = trials.split_first()?;
    let mut spread = TrialSpread {
        max: 0.0,
        mean_sum: 0.0,
        differing_sum: 0.0,
        comparisons: 0,
        elements: frames_diff_stats(first, first)?.count,
    };
    for trial in rest {
        let stats = frames_diff_stats(first, trial)?;
        spread.max = spread.max.max(stats.max);
        spread.mean_sum += stats.mean();
        spread.differing_sum += stats.differing_fraction();
        spread.comparisons += 1;
    }
    Some(spread)
}

pub(super) fn frames_max_abs_diff(a: &Frames, b: &Frames) -> Option<f64> {
    frames_diff_stats(a, b).map(|stats| stats.max)
}

fn frames_diff_stats(a: &Frames, b: &Frames) -> Option<DiffStats> {
    if a.len() != b.len() {
        return None;
    }
    let mut stats = DiffStats::default();
    for (frame_a, frame_b) in a.iter().zip(b) {
        if frame_a.len() != frame_b.len() {
            return None;
        }
        for (x, y) in frame_a.iter().zip(frame_b) {
            stats = stats.merge(value_diff_stats(x, y)?);
        }
    }
    Some(stats)
}

fn value_diff_stats(left: &SpaceValue, right: &SpaceValue) -> Option<DiffStats> {
    let fold = |diffs: &mut dyn Iterator<Item = f64>| {
        diffs
            .map(DiffStats::scalar)
            .fold(DiffStats::default(), DiffStats::merge)
    };
    match (left, right) {
        (SpaceValue::Box(a), SpaceValue::Box(b)) => {
            if a.shape() != b.shape() || a.dtype() != b.dtype() {
                return None;
            }
            let xs = tensor_f64(a)?;
            let ys = tensor_f64(b)?;
            Some(fold(&mut xs.iter().zip(&ys).map(|(x, y)| (x - y).abs())))
        }
        (SpaceValue::Discrete(a), SpaceValue::Discrete(b)) => {
            Some(DiffStats::scalar((a - b).abs() as f64))
        }
        (SpaceValue::MultiBinary(a), SpaceValue::MultiBinary(b)) if a.len() == b.len() => {
            Some(fold(&mut a.iter().zip(b).map(|(x, y)| f64::from(x != y))))
        }
        (SpaceValue::MultiDiscrete(a), SpaceValue::MultiDiscrete(b)) if a.len() == b.len() => Some(
            fold(&mut a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64)),
        ),
        (SpaceValue::Text(a), SpaceValue::Text(b)) => Some(DiffStats::scalar(f64::from(a != b))),
        (SpaceValue::Dict(a), SpaceValue::Dict(b)) if a.len() == b.len() => {
            let mut stats = DiffStats::default();
            for (key, x) in a {
                stats = stats.merge(value_diff_stats(x, b.get(key)?)?);
            }
            Some(stats)
        }
        (SpaceValue::Tuple(a), SpaceValue::Tuple(b)) if a.len() == b.len() => {
            let mut stats = DiffStats::default();
            for (x, y) in a.iter().zip(b) {
                stats = stats.merge(value_diff_stats(x, y)?);
            }
            Some(stats)
        }
        _ => None,
    }
}

fn tensor_f64(tensor: &Tensor) -> Option<Vec<f64>> {
    let dtype: DType = tensor.dtype();
    let scalars = decode_scalars(&tensor.to_contiguous_bytes(), dtype).ok()?;
    Some(scalars.into_iter().map(|s| s.to_f64(dtype)).collect())
}

#[cfg(test)]
mod tests;
