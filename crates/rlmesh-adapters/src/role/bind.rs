use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet};

use crate::advisory::Advisory;
use crate::role::error::{Error, ErrorCode};
use crate::role::fmt::quoted;
use crate::role::frames::{Attr, FrameRef, Provenance};
use crate::role::path::NodePath;
use crate::role::plan::{ActionPlan, AppliedProjection, Binding, ObsPlan};
use crate::role::roles::registry;
use crate::role::{action, custom, image, state, text};
use crate::spec::{
    AcceptSet, Actuator, Custom, EnvFeature, EnvFeatures, EnvImage, EnvState, EnvText, Image,
    ModelLeaf, ModelSpec, PartSource, State, Text,
};
use rlmesh_protocol::spec::projection::Projection;
use rlmesh_protocol::wire::part::DType;

pub(super) type Result<T> = core::result::Result<T, Error>;

pub(super) fn err(code: ErrorCode, message: String) -> Error {
    Error::new(code, message)
}

/// Fails with [`ErrorCode::UnsupportedKind`] instead of `MissingRole` when the env declares `role`
/// only as an unrecognized observation kind. Call before any fallback.
pub(super) fn reject_referenced_unknown(
    role: &str,
    placement: &NodePath,
    unknown_roles: &BTreeMap<String, String>,
) -> Result<()> {
    if let Some(kind) = unknown_roles.get(role) {
        return Err(err(
            ErrorCode::UnsupportedKind,
            format!(
                "model input {} needs role {} but the env declares it as unrecognized \
                 observation kind {}; upgrade the runtime",
                quoted(&placement.to_string()),
                quoted(role),
                quoted(kind)
            ),
        ));
    }
    Ok(())
}

/// The `frame` and `reference` geometry rules: returns the agreed value to record on the plan and
/// pushes at most one advisory. Differing declarations, or an unrecognized value, are an
/// [`ErrorCode::FrameMismatch`].
pub(super) fn check_geometry(
    attr: Attr,
    role: &str,
    env: Option<&FrameRef>,
    model: Option<&FrameRef>,
    advisories: &mut Vec<Advisory>,
) -> Result<Option<FrameRef>> {
    let name = attr.name();
    for (side, declared) in [("env", env), ("model", model)] {
        if let Some(value) = declared
            && !attr.recognizes(value)
        {
            return Err(err(
                ErrorCode::FrameMismatch,
                format!(
                    "role {}: the {side} declares unrecognized {name} {}; this core knows {:?}",
                    quoted(role),
                    quoted(value.as_str()),
                    attr.vocabulary()
                ),
            ));
        }
    }
    match (env, model) {
        (None, None) => Ok(None),
        (Some(env), None) => Ok(Some(env.clone())),
        (None, Some(model)) => {
            advisories.push(Advisory::caution(format!(
                "role {}: the model declares {name} {} but the env declares none, so the \
                 {name} it was trained against cannot be verified -- declare it on the env \
                 to silence this",
                quoted(role),
                quoted(model.as_str()),
            )));
            Ok(Some(model.clone()))
        }
        (Some(env), Some(model)) if env == model => Ok(Some(env.clone())),
        (Some(env), Some(model)) => Err(err(
            ErrorCode::FrameMismatch,
            format!(
                "role {}: the model expects {name} {} but the env declares {}",
                quoted(role),
                quoted(model.as_str()),
                quoted(env.as_str()),
            ),
        )),
    }
}

pub(super) type LeafKey = (String, Option<String>, Option<String>);

fn leaf_key(role: &str, part: Option<&str>, provenance: Option<&str>) -> LeafKey {
    (
        role.to_owned(),
        part.map(str::to_owned),
        provenance.map(str::to_owned),
    )
}

pub(super) fn check_provenance(
    role: &str,
    env: Option<&FrameRef>,
    model: Option<&AcceptSet<Provenance>>,
    advisories: &mut Vec<Advisory>,
) -> Result<Option<FrameRef>> {
    let attr = Attr::Provenance;
    if let Some(value) = env
        && !attr.recognizes(value)
    {
        return Err(err(
            ErrorCode::ProvenanceMismatch,
            format!(
                "role {}: the env declares unrecognized provenance {}; this core knows {:?}",
                quoted(role),
                quoted(value.as_str()),
                attr.vocabulary()
            ),
        ));
    }
    if let Some(set) = model
        && set.first_known().is_none()
    {
        return Err(err(
            ErrorCode::ProvenanceMismatch,
            format!(
                "role {}: the model declares unrecognized provenance {:?}; this core knows {:?}",
                quoted(role),
                set.wire_names(),
                attr.vocabulary()
            ),
        ));
    }
    match (env, model) {
        (None, None) => Ok(None),
        (Some(env), None) => Ok(Some(env.clone())),
        (None, Some(set)) => {
            let declared = set.wire_names().join("|");
            advisories.push(Advisory::caution(format!(
                "role {}: the model declares provenance {} but the env declares none, so where \
                 the values it was trained on came from cannot be verified -- declare it on the \
                 env to silence this",
                quoted(role),
                quoted(&declared),
            )));
            Ok(Some(FrameRef::from(declared.as_str())))
        }
        (Some(env), Some(set)) if set.wire_names().contains(&env.as_str()) => Ok(Some(env.clone())),
        (Some(env), Some(set)) => Err(err(
            ErrorCode::ProvenanceMismatch,
            format!(
                "role {}: the model expects provenance {:?} but the env declares {}",
                quoted(role),
                set.wire_names(),
                quoted(env.as_str()),
            ),
        )),
    }
}

fn index_by_role<'spec, T>(
    features: impl Iterator<Item = (&'spec String, T)>,
    label: &str,
) -> Result<BTreeMap<String, T>> {
    let mut by_role: BTreeMap<String, T> = BTreeMap::new();
    for (role, feature) in features {
        if by_role.contains_key(role) {
            return Err(err(
                ErrorCode::Duplicate,
                format!("duplicate {label} role {}", quoted(role)),
            ));
        }
        by_role.insert(role.clone(), feature);
    }
    Ok(by_role)
}

pub(super) fn index_by_key<'spec, T>(
    features: impl Iterator<Item = (&'spec str, Option<&'spec str>, Option<&'spec str>, T)>,
    label: &str,
) -> Result<BTreeMap<LeafKey, T>> {
    let mut by_key: BTreeMap<LeafKey, T> = BTreeMap::new();
    for (role, part, provenance, feature) in features {
        let key = leaf_key(role, part, provenance);
        if by_key.contains_key(&key) {
            let mut message = format!("duplicate {label} role {}", quoted(&key.0));
            if let Some(part) = &key.1 {
                let _ = write!(message, " under part {}", quoted(part));
            }
            if let Some(provenance) = &key.2 {
                let _ = write!(message, " with provenance {}", quoted(provenance));
            }
            return Err(err(ErrorCode::Duplicate, message));
        }
        by_key.insert(key, feature);
    }
    Ok(by_key)
}

pub(super) fn has_role<T>(by_key: &BTreeMap<LeafKey, T>, role: &str) -> bool {
    by_key.keys().any(|(indexed, _, _)| indexed == role)
}

pub(super) struct Bound<'a, T> {
    pub feature: &'a T,
    /// The part the leaf was bound under.
    pub part: Option<String>,
}

/// The `part` and `provenance` identity rules shared by every planner: a named part binds only
/// that leaf; otherwise the part-less leaf, else the only leaf of the role under any part.
/// Ambiguity is never guessed through.
///
/// Among the leaves under that `(role, part)`, a seeker that accepts provenances binds the first
/// of them the offerer declares; with no match, a single leaf binds and [`check_provenance`]
/// reports the disagreement, while several are a `ProvenanceMismatch`. A seeker that pins none
/// binds the only leaf; several are `Ambiguous`.
#[allow(
    clippy::too_many_arguments,
    reason = "the seeker's identity (role, part, provenance) plus the three message words; \
              a struct for the words would name nothing the call sites do not already say"
)]
pub(super) fn seek<'a, T>(
    by_key: &'a BTreeMap<LeafKey, T>,
    role: &str,
    part: Option<&str>,
    provenance: Option<&AcceptSet<Provenance>>,
    seeker: &str,
    what: &str,
    offerer: &str,
    advisories: &mut Vec<Advisory>,
) -> Result<Option<Bound<'a, T>>> {
    let (role_key, part_key, _) = leaf_key(role, part, None);
    let under_part = |wanted: Option<&str>| -> Vec<(&LeafKey, &T)> {
        by_key
            .iter()
            .filter(|((indexed_role, indexed_part, _), _)| {
                *indexed_role == role_key && indexed_part.as_deref() == wanted
            })
            .collect()
    };
    let mut candidates = under_part(part_key.as_deref());
    if candidates.is_empty() {
        if part_key.is_some() {
            return Ok(None);
        }
        let parts: BTreeSet<&str> = by_key
            .keys()
            .filter(|(indexed_role, _, _)| *indexed_role == role_key)
            .filter_map(|(_, indexed_part, _)| indexed_part.as_deref())
            .collect();
        match parts.iter().copied().collect::<Vec<_>>().as_slice() {
            [] => return Ok(None),
            [only] => {
                advisories.push(Advisory::info(format!(
                    "{seeker}: {what} {} declares no part and the {offerer} declares it only \
                     under part {}; bound to that leaf (declare part= to pin it)",
                    quoted(role),
                    quoted(only)
                )));
                candidates = under_part(Some(only));
            }
            several => {
                return Err(err(
                    ErrorCode::MissingRole,
                    format!(
                        "{seeker} needs {what} {} but the {offerer} declares it under parts \
                         {several:?}; declare part=",
                        quoted(role),
                    ),
                ));
            }
        }
    }
    let chosen = match provenance {
        Some(set) => set
            .wire_names()
            .into_iter()
            .find_map(|wanted| {
                candidates
                    .iter()
                    .find(|((_, _, indexed), _)| indexed.as_deref() == Some(wanted))
                    .copied()
            })
            .or_else(|| (candidates.len() == 1).then(|| candidates[0])),
        None => (candidates.len() == 1).then(|| candidates[0]),
    };
    let Some(((_, bound_part, _), feature)) = chosen else {
        let offered: Vec<&str> = candidates
            .iter()
            .map(|((_, _, indexed), _)| indexed.as_deref().unwrap_or("none"))
            .collect();
        return Err(match provenance {
            None => err(
                ErrorCode::Ambiguous,
                format!(
                    "{seeker}: {what} {} declares no provenance and the {offerer} declares it \
                     under provenances {offered:?}; declare provenance= to pin one",
                    quoted(role),
                ),
            ),
            Some(set) => err(
                ErrorCode::ProvenanceMismatch,
                format!(
                    "{seeker}: {what} {} accepts provenance {:?} but the {offerer} declares it \
                     under {offered:?}",
                    quoted(role),
                    set.wire_names(),
                ),
            ),
        });
    };
    Ok(Some(Bound {
        feature,
        part: bound_part.clone(),
    }))
}

pub(super) struct Projections {
    allowed: Vec<Projection>,
    applied: Vec<AppliedProjection>,
}

impl Projections {
    #[cfg(test)]
    pub(super) fn allowing(allowed: &[Projection]) -> Self {
        Self {
            allowed: allowed.to_vec(),
            applied: Vec::new(),
        }
    }

    pub(super) fn apply(
        &mut self,
        projection: Projection,
        target: String,
        code: ErrorCode,
        refusal: String,
    ) -> Result<()> {
        if !self.allowed.contains(&projection) {
            return Err(err(
                code,
                format!(
                    "{refusal}. Binding anyway is the named projection {}; add it to the \
                     model spec's allow to bind",
                    quoted(projection.name())
                ),
            ));
        }
        self.applied.push(AppliedProjection { projection, target });
        Ok(())
    }
}

fn project(
    projections: &mut Projections,
    outputs: &action::ModelOutputs<'_>,
    plan: &ActionPlan,
    env: &[Actuator],
) -> Result<()> {
    let unconsumed = action::unconsumed(outputs, plan);
    let Some((role, part, _, dim)) = unconsumed.first().copied() else {
        return Ok(());
    };
    if !projections.allowed.contains(&Projection::DropAction) {
        let takes: Vec<String> = env
            .iter()
            .filter_map(|actuator| {
                actuator.role.as_ref().map(|role| match &actuator.part {
                    Some(part) => format!("{role}#{part}"),
                    None => role.clone(),
                })
            })
            .collect();
        return Err(err(
            ErrorCode::MissingRole,
            format!(
                "model output role {}{} ({dim} dims) drives no env actuator: the env takes {takes:?}. \
                 Discarding it is the named projection {}; add it to the model spec's allow to \
                 bind anyway",
                quoted(role),
                state::part_suffix(part),
                quoted(Projection::DropAction.name()),
            ),
        ));
    }
    projections
        .applied
        .extend(
            unconsumed
                .into_iter()
                .map(|(role, part, start, dim)| AppliedProjection {
                    projection: Projection::DropAction,
                    target: format!(
                        "model output {}{} [{start}, {}) is discarded",
                        quoted(role),
                        state::part_suffix(part),
                        start + dim
                    ),
                }),
        );
    Ok(())
}

/// A model input leaf whose declaration holds on its own, with what its names resolve to.
enum Leaf<'a> {
    Image(&'a Image, image::Checked),
    State(&'a State, DType),
    Text(&'a Text),
    Custom(&'a Custom),
}

/// A model spec whose declarations hold on their own: its input leaves in tree order, its
/// action layout and the projections it allows.
pub struct Declared<'a> {
    leaves: Vec<(NodePath, Leaf<'a>)>,
    output: &'a [Actuator],
    allow: Vec<Projection>,
}

/// Checks what `spec` alone can get wrong, before it meets an env: an unknown projection, kind,
/// role, resample, crop mode, channel order or dtype, a contradictory crop or fill, and a clip
/// on the model's action.
pub fn declare(spec: &ModelSpec) -> Result<Declared<'_>> {
    let allow = spec
        .allow
        .iter()
        .map(|name| {
            Projection::from_name(name).ok_or_else(|| {
                let known: Vec<&str> = Projection::ALL.iter().map(|p| p.name()).collect();
                err(
                    ErrorCode::Unsupported,
                    format!(
                        "model spec allows unknown projection {}; the named projections are {known:?}",
                        quoted(name)
                    ),
                )
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let leaves = spec
        .input
        .leaves()
        .into_iter()
        .map(|(placement, leaf)| {
            let leaf = declare_leaf(leaf, &placement)?;
            Ok((placement, leaf))
        })
        .collect::<Result<Vec<_>>>()?;
    if spec.output.clip.is_some() {
        return Err(err(
            ErrorCode::Unsupported,
            "clip is an env-side actuator clamp; the model action declaration must leave it unset"
                .to_owned(),
        ));
    }
    Ok(Declared {
        leaves,
        output: &spec.output.components,
        allow,
    })
}

fn declare_leaf<'a>(leaf: &'a ModelLeaf, placement: &NodePath) -> Result<Leaf<'a>> {
    let at = quoted(&placement.to_string());
    let check = |role: &str| {
        registry::check_role(role).map_err(|reason| {
            err(
                ErrorCode::UnsupportedKind,
                format!(
                    "model input {at}: {reason}; if a newer peer wrote it, upgrade the runtime"
                ),
            )
        })
    };
    Ok(match leaf {
        ModelLeaf::Image(input) => {
            check(&input.role)?;
            Leaf::Image(input, image::check(input, &at)?)
        }
        ModelLeaf::State(input) => {
            for piece in &input.components {
                if let Some(role) = &piece.role {
                    check(role)?;
                }
            }
            Leaf::State(input, dtype(&input.dtype, &at)?)
        }
        ModelLeaf::Text(input) => {
            check(&input.role)?;
            Leaf::Text(input)
        }
        ModelLeaf::Custom(input) => Leaf::Custom(input),
        ModelLeaf::Unknown { kind, .. } => {
            return Err(err(
                ErrorCode::UnsupportedKind,
                format!(
                    "model input {at} is of unrecognized kind {}; upgrade the runtime",
                    quoted(kind)
                ),
            ));
        }
    })
}

pub(super) fn dtype(name: &str, at: &str) -> Result<DType> {
    rlmesh_spaces::DType::from_name(name)
        .and_then(|dtype| DType::from_code(dtype as u32))
        .ok_or_else(|| {
            err(
                ErrorCode::Unsupported,
                format!("model input {at}: unknown dtype {}", quoted(name)),
            )
        })
}

/// Binds `model` to `env` by role: every model input leaf to the env
/// feature it reads (or its fill), every env actuator to the model output
/// that drives it (or its fill), refusing the first pairing that cannot be
/// made. Custom inputs need `trust_entrypoints`.
pub fn bind(model: &Declared<'_>, env: &EnvFeatures, trust_entrypoints: bool) -> Result<Binding> {
    let mut projections = Projections {
        allowed: model.allow.clone(),
        applied: Vec::new(),
    };
    let outputs = action::index_outputs(model.output)?;
    let images = env.observation.iter().filter_map(|feature| match feature {
        EnvFeature::Image(image) => Some((image.role.as_str(), image.part.as_deref(), None, image)),
        _ => None,
    });
    let states = env.observation.iter().filter_map(|feature| match feature {
        EnvFeature::State(state) => Some((
            state.role.as_str(),
            state.part.as_deref(),
            state.provenance.as_ref().map(FrameRef::as_str),
            state,
        )),
        _ => None,
    });
    let texts = env.observation.iter().filter_map(|feature| match feature {
        EnvFeature::Text(text) => Some((&text.role, text)),
        _ => None,
    });
    let images_by_role: BTreeMap<LeafKey, &EnvImage> = index_by_key(images, "env image")?;
    let states_by_role: BTreeMap<LeafKey, &EnvState> = index_by_key(states, "env state")?;
    let texts_by_role: BTreeMap<String, &EnvText> = index_by_role(texts, "env text")?;

    let unknown_roles: BTreeMap<String, String> = env
        .unknown
        .iter()
        .filter_map(|unknown| {
            unknown
                .role
                .clone()
                .map(|role| (role, unknown.kind.clone()))
        })
        .collect();

    let mut quiet: Vec<Advisory> = env.advisories.clone();
    let mut obs_plans: Vec<ObsPlan> = Vec::with_capacity(model.leaves.len());
    for (placement, leaf) in &model.leaves {
        let placement = placement.clone();
        obs_plans.push(match leaf {
            Leaf::Image(input, checked) => ObsPlan::Image(image::plan_image(
                input,
                checked,
                placement,
                &images_by_role,
                &unknown_roles,
                &mut quiet,
                &mut projections,
            )?),
            Leaf::State(input, dtype) => ObsPlan::State(state::plan_state(
                input,
                *dtype,
                placement,
                &states_by_role,
                &outputs,
                &unknown_roles,
                &mut quiet,
                &mut projections,
            )?),
            Leaf::Text(input) => ObsPlan::Text(text::plan_text(
                input,
                placement,
                &texts_by_role,
                &unknown_roles,
            )?),
            Leaf::Custom(input) => ObsPlan::Custom(custom::plan_custom(
                &input.transform,
                placement,
                trust_entrypoints,
            )?),
        });
    }

    let mut advisories: Vec<Advisory> = env
        .unknown
        .iter()
        .map(|unknown| {
            Advisory::info(format!(
                "env feature {} (role {}): unrecognized kind {}; ignored (no model input requires it)",
                quoted(&unknown.source.to_string()),
                quoted(unknown.role.as_deref().unwrap_or("<none>")),
                quoted(&unknown.kind)
            ))
        })
        .collect();

    let action_plan = action::plan_action(
        &env.action.components,
        env.action.clip,
        &outputs,
        &mut quiet,
        &mut projections,
    )?;
    project(
        &mut projections,
        &outputs,
        &action_plan,
        &env.action.components,
    )?;

    let mut ad_hoc: BTreeSet<&str> = BTreeSet::new();
    for (_, leaf) in &model.leaves {
        match leaf {
            Leaf::Image(input, _) => {
                if !has_role(&images_by_role, &input.role) {
                    ad_hoc.insert(&input.role);
                }
            }
            Leaf::State(input, _) => {
                ad_hoc.extend(
                    input
                        .components
                        .iter()
                        .filter(|piece| piece.source != PartSource::Action)
                        .filter_map(|piece| piece.role.as_deref())
                        .filter(|role| !has_role(&states_by_role, role)),
                );
            }
            Leaf::Text(input) if !texts_by_role.contains_key(&input.role) => {
                ad_hoc.insert(&input.role);
            }
            _ => {}
        }
    }
    advisories.extend(
        ad_hoc
            .into_iter()
            .filter(|role| !registry::is_sanctioned_role(role))
            .map(|role| {
                let mut message = format!(
                    "model declares ad-hoc role {} that this env does not: an ad-hoc role \
                     matches only on the exact string, so it resolves to a fill here -- use \
                     a registered role, or the {} namespace to mark it intentionally \
                     non-standard",
                    quoted(role),
                    quoted("x/"),
                );
                if let Some(hint) = registry::kindless_hint(role) {
                    message.push_str(". ");
                    message.push_str(&hint);
                }
                Advisory::info(message)
            }),
    );

    for obs_plan in &obs_plans {
        if let ObsPlan::State(state) = obs_plan
            && state.pieces.iter().any(|piece| {
                piece.fill.is_none() && piece.dst_range.is_some() && piece.src_range.is_none()
            })
        {
            advisories.push(Advisory::info(format!(
                "model input {}: a state range is set but the env feature is \
                     unbounded, so the range is a no-op (it remaps an env range, it \
                     does not clamp)",
                quoted(&state.placement.to_string()),
            )));
        }
        if let ObsPlan::State(state) = obs_plan
            && state.pieces.iter().any(|piece| {
                piece.dst_range.is_some() && (piece.scale.is_some() || piece.offset.is_some())
            })
        {
            advisories.push(Advisory::info(format!(
                "model input {}: a state part sets both range and scale/offset; the \
                     range map runs first and the affine applies to its result",
                quoted(&state.placement.to_string()),
            )));
        }
    }
    for segment in &action_plan.segments {
        if segment.src_range.is_some() && segment.dst_range.is_none() {
            advisories.push(Advisory::info(format!(
                "model action (role {}): a range is set but the env actuator is \
                 unbounded, so the range is a no-op (it remaps into an env range, it \
                 does not clamp)",
                quoted(segment.role.as_deref().unwrap_or("?")),
            )));
        }
    }
    advisories.sort_by(|a, b| a.message.cmp(&b.message));
    quiet.sort_by(|a, b| a.message.cmp(&b.message));

    Ok(Binding::new(obs_plans, action_plan, advisories, quiet)
        .with_projections(projections.applied))
}

#[cfg(test)]
mod geometry_rule_tests {
    use super::check_geometry;
    use crate::advisory::{Advisory, AdvisorySeverity};
    use crate::role::frames::{Attr, FrameRef};
    use crate::role::{Error, ErrorCode};

    fn check(
        attr: Attr,
        env: Option<&str>,
        model: Option<&str>,
    ) -> (Result<Option<FrameRef>, Error>, Vec<Advisory>) {
        let mut notes = Vec::new();
        let result = check_geometry(
            attr,
            "proprio/eef_pos",
            env.map(FrameRef::from).as_ref(),
            model.map(FrameRef::from).as_ref(),
            &mut notes,
        );
        (result, notes)
    }

    #[test]
    fn agreement_and_env_only_are_silent() {
        for (env, model, expected) in [
            (None, None, None),
            (Some("robot_base"), None, Some("robot_base")),
            (Some("world"), Some("world"), Some("world")),
        ] {
            let (result, notes) = check(Attr::Frame, env, model);
            assert_eq!(
                result.expect("resolves").as_ref().map(FrameRef::as_str),
                expected
            );
            assert!(notes.is_empty(), "expected silence, got {notes:?}");
        }
    }

    #[test]
    fn a_model_only_declaration_is_a_caution() {
        let (result, notes) = check(Attr::Frame, None, Some("robot_base"));
        assert_eq!(
            result.expect("resolves").as_ref().map(FrameRef::as_str),
            Some("robot_base")
        );
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].severity, AdvisorySeverity::Caution);
        assert!(
            notes[0].message.contains("declares frame \"robot_base\"")
                && notes[0].message.contains("cannot be verified"),
            "got: {}",
            notes[0].message
        );
    }

    #[test]
    fn a_disagreement_is_a_hard_frame_mismatch() {
        let (result, _) = check(Attr::Frame, Some("world"), Some("robot_base"));
        let error = result.expect_err("mismatch");
        assert_eq!(error.code, ErrorCode::FrameMismatch);
        assert_eq!(
            error.message,
            "role \"proprio/eef_pos\": the model expects frame \"robot_base\" \
             but the env declares \"world\""
        );

        let (result, _) = check(Attr::Reference, Some("current"), Some("target"));
        let error = result.expect_err("mismatch");
        assert_eq!(error.code, ErrorCode::FrameMismatch);
        assert_eq!(
            error.message,
            "role \"proprio/eef_pos\": the model expects reference \"target\" \
             but the env declares \"current\""
        );
    }

    #[test]
    fn an_unrecognized_value_is_a_hard_frame_mismatch_on_either_side() {
        for (attr, env, model) in [
            (Attr::Frame, Some("gripper"), None),
            (Attr::Frame, None, Some("base")),
            (Attr::Reference, None, Some("previous")),
        ] {
            let (result, _) = check(attr, env, model);
            let error = result.expect_err("unrecognized");
            assert_eq!(error.code, ErrorCode::FrameMismatch);
            assert!(
                error.message.contains("unrecognized"),
                "got: {}",
                error.message
            );
        }
    }
}
