//! Binding: a controller spec against the robot maps in a session, to a
//! binding table or the full list of refusals.
//!
//! 1. **Normalise** the controller ([`ControllerSpec::parse`]).
//! 2. **Selectors**, with run-time `at=` overrides.
//! 3. **Structural candidates**: parts whose path matches and whose kind
//!    equals the entry's (custom kinds by exact name); other parts of the
//!    kind are kept for diagnostics.
//! 4. **Captures**: domains from the required entries' candidates,
//!    intersected; the assignments (at most 4096) under which every required
//!    entry has exactly one candidate survive. One binds; none reports each
//!    entry with no candidate (`unbound`) or several (`ambiguous`) under the
//!    assignment that satisfies most; several is `ambiguous_capture`.
//! 5. **Optional entries** under the chosen assignment: absent binds `blank`
//!    (inputs) or `drop` (actions) when allowed.
//! 6. **Compatibility** against the one candidate: each difference is
//!    automatic, allowed, or refused (`not_allowed`, naming the
//!    conversion, or `incompatible`).
//! 7. **Duplicate targets**: two actions on one part, or on two members of
//!    one command group.
//! 8. **Emit** the table, its delivery contracts, its action grids and
//!    its fingerprint (BLAKE3 over the canonical table).
//!
//! Lease availability is not part of binding.
//!
//! In a session of several robots, a run that names no robot binds against
//! the view ([`crate::spec::view`]): selectors resolve from the view root, a
//! qualified selector (`gimbal-1:servos`) in that robot's own map, and actions
//! may target any of its robots, aligned by `t0` only. Lockstep sessions keep
//! every action on one robot.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::wire::part::{DType, FieldSpec, PartSpec};
use crate::wire::{AuthoritySnapshot, ParticipantId, ParticipantInfo};

use crate::spec::controller::{Action, ControllerSpec, Entry, Input, RunOptions};
use crate::spec::explain::hz;
use crate::spec::kinds::Kind;
use crate::spec::normalise::attrs;
use crate::spec::selector::Selector;
use crate::spec::view::{self, Place, VIEW};

mod action;
mod image;
mod input;
mod problem;
mod resolve;
mod steps;
mod table;
pub use problem::{BindError, Code, Problem, Refusal};
pub(crate) use problem::{NamesClash, RunCall};
pub use table::{ActionRow, Binding, Dir, InputRow, Status};

/// The most capture assignments the binder enumerates.
pub const MAX_ASSIGNMENTS: usize = 4096;

struct Slot<'a> {
    dir: Dir,
    entry: &'a Entry,
    input: Option<&'a Input>,
    action: Option<&'a Action>,
    selector: Option<Selector>,
    overridden: bool,
    robot: ParticipantId,
}

impl Slot<'_> {
    fn required(&self) -> bool {
        !self.entry.optional
    }

    fn subject(&self) -> String {
        let kind = &self.entry.kind_name;
        match &self.selector {
            Some(sel) => format!(
                "{} {:?} (kind {kind}, at {:?})",
                self.dir.word(),
                self.entry.name,
                sel.to_string()
            ),
            None => format!("{} {:?} (kind {kind})", self.dir.word(), self.entry.name),
        }
    }

    fn name(&self) -> String {
        format!("{} {:?}", self.dir.word(), self.entry.name)
    }
}

#[derive(Clone)]
struct Candidate<'a> {
    part: &'a PartSpec,
    captures: Vec<(String, String)>,
}

impl Candidate<'_> {
    fn fits(&self, assignment: &[(String, String)]) -> bool {
        self.captures
            .iter()
            .all(|(n, v)| assignment.iter().any(|(an, av)| an == n && av == v))
    }
}

fn summary(part: &PartSpec) -> String {
    let kind = Kind::parse(&part.kind).unwrap_or(Kind::Custom);
    let rate = format!("@{} Hz", hz(part.hz));
    match kind {
        Kind::Camera | Kind::Depth => {
            let shape = &part.fields[0].shape;
            format!("{} {}x{} {rate}", part.kind, shape[1], shape[0])
        }
        Kind::Joints | Kind::Hand => {
            format!("{} {} joints {rate}", part.kind, joint_count(&part.fields))
        }
        Kind::Wrench | Kind::Imu | Kind::Velocity => {
            format!("{} in {} {rate}", part.kind, part.frame)
        }
        Kind::Pose => format!(
            "pose {} in {} {rate}",
            part.attrs.get(attrs::CHILD).map_or("", String::as_str),
            part.frame
        ),
        Kind::Text | Kind::Reward | Kind::Success => part.kind.clone(),
        _ => format!("{} {rate}", part.kind),
    }
}

fn joint_count(fields: &[FieldSpec]) -> u32 {
    fields
        .iter()
        .find_map(|f| f.shape.first().copied())
        .unwrap_or(0)
}

impl Binder<'_> {
    fn declared<'p>(&'p self, part: &'p PartSpec) -> &'p PartSpec {
        self.parts
            .iter()
            .find(|p| p.channel == part.channel)
            .unwrap_or(part)
    }

    fn part_name(&self, part: &PartSpec) -> String {
        let own = self.declared(part);
        own.qualified()
    }

    fn applied_name(&self, part: &PartSpec) -> String {
        let own = self.declared(part);
        format!("{}:{}", own.owner, own.path.applied())
    }
}

fn two_columns(rows: &[(String, String)], gap: usize) -> Vec<String> {
    let width = rows
        .iter()
        .map(|(a, _)| a.chars().count())
        .max()
        .unwrap_or(0)
        + gap;
    rows.iter()
        .map(|(a, b)| format!("{a}{}{b}", " ".repeat(width - a.chars().count())))
        .collect()
}

fn cast(from: DType, to: DType) -> Option<bool> {
    use DType::*;
    if from == to {
        return Some(true);
    }
    let int_bits = |d: DType| match d {
        U8 | I8 => Some(8),
        U16 | I16 => Some(16),
        U32 | I32 => Some(32),
        U64 | I64 => Some(64),
        _ => None,
    };
    let signed = |d: DType| matches!(d, I8 | I16 | I32 | I64);
    let mantissa = |d: DType| match d {
        F16 => Some(11),
        F32 => Some(24),
        F64 => Some(53),
        _ => None,
    };
    match (from, to) {
        (Bool, t) if t.is_float() => None,
        (f, Bool) if f.is_float() => None,
        (Bool, _) => Some(true),
        (_, Bool) => Some(false),
        (Utf8, _) | (_, Utf8) => None,
        (f, t) if f.is_float() && t.is_float() => Some(mantissa(t) >= mantissa(f)),
        (f, t) if f.is_float() => {
            let _ = t;
            Some(false)
        }
        (f, t) if t.is_float() => Some(int_bits(f).zip(mantissa(t)).is_some_and(|(b, m)| b <= m)),
        (f, t) => {
            let (fb, tb) = (int_bits(f).unwrap_or(64), int_bits(t).unwrap_or(0));
            Some(match (signed(f), signed(t)) {
                (false, false) | (true, true) => tb >= fb,
                (false, true) => tb > fb,
                (true, false) => false,
            })
        }
    }
}

struct Binder<'a> {
    spec: &'a ControllerSpec,
    options: &'a RunOptions,
    robot: ParticipantId,
    parts: &'a [PartSpec],
    /// The view's parts under their view paths, when binding a view.
    view: Option<&'a [PartSpec]>,
    places: &'a [Place],
    roster: &'a [ParticipantInfo],
    scope: Vec<String>,
    run: RunCall,
    pending: Vec<ParticipantId>,
    problems: Vec<Problem>,
    warnings: Vec<String>,
}

impl<'a> Binder<'a> {
    fn new(spec: &'a ControllerSpec, options: &'a RunOptions, robot: ParticipantId) -> Self {
        Self {
            spec,
            options,
            robot,
            parts: &[],
            view: None,
            places: &[],
            roster: &[],
            scope: options
                .under
                .as_ref()
                .map(|u| u.as_str().split('/').map(String::from).collect())
                .unwrap_or_default(),
            run: RunCall::of(options),
            pending: Vec::new(),
            problems: Vec::new(),
            warnings: Vec::new(),
        }
    }
}

/// What a controller binds against: every robot's parts and who is present.
#[derive(Clone, Copy, Debug, Default)]
pub struct Target<'a> {
    /// Every declared part.
    pub parts: &'a [PartSpec],
    /// Who is in the session (empty: unknown, every robot counts as
    /// present).
    pub roster: &'a [ParticipantInfo],
}

impl<'a> Target<'a> {
    /// What `state` offers a binder.
    pub fn of(state: &'a AuthoritySnapshot) -> Self {
        Self {
            parts: &state.parts,
            roster: &state.roster,
        }
    }
}

/// Binds `spec` against the session's `parts` (every robot's), with the
/// run-time `options`.
pub fn bind(
    spec: &ControllerSpec,
    parts: &[PartSpec],
    options: &RunOptions,
) -> Result<Binding, BindError> {
    bind_in(
        spec,
        &Target {
            parts,
            ..Target::default()
        },
        options,
    )
}

/// The refusals `spec` gets with `options` whatever robots the session
/// holds: an `optional` entry that nothing allows to stay unbound (`blank`
/// for an input, `drop` for an action). A caller about to wait for robots
/// checks this first, since no robot could make such a binding stand.
///
/// # Errors
/// [`BindError::Refused`], naming each such entry and its fix.
pub fn refuse_regardless(spec: &ControllerSpec, options: &RunOptions) -> Result<(), BindError> {
    let robot = match &options.robot {
        Some(robot) => robot.clone(),
        None => ParticipantId::new(VIEW).map_err(|e| BindError::Options(e.to_string()))?,
    };
    Binder::new(spec, options, robot).check_optionals()
}

/// What a bind of `spec` with `options` waits for while no robot has
/// declared parts, in [`BindError::waiting_for`]'s words: the robots its
/// required entries name, when `options` names no robot and every one of
/// those entries names its robot. `None` otherwise (an entry that names no
/// robot may be served by whichever robot comes).
pub fn waiting_before_any(spec: &ControllerSpec, options: &RunOptions) -> Option<String> {
    if options.robot.is_some() {
        return None;
    }
    let view = ParticipantId::new(VIEW).ok()?;
    Binder::new(spec, options, view)
        .bind()
        .err()
        .and_then(|err| err.waiting_for())
}

/// Binds `spec` against `target` with the run-time `options`: against
/// its view ([`view`](mod@view)) when it has several robots and `options`
/// names none, else against one robot.
pub fn bind_in(
    spec: &ControllerSpec,
    target: &Target<'_>,
    options: &RunOptions,
) -> Result<Binding, BindError> {
    refuse_regardless(spec, options)?;
    let parts = target.parts;
    let mut owners: Vec<&ParticipantId> = Vec::new();
    for part in parts {
        if !owners.contains(&&part.owner) {
            owners.push(&part.owner);
        }
    }
    let places: Vec<Place> = if options.robot.is_none() && owners.len() > 1 {
        view::each_at_its_name(&owners)
    } else {
        Vec::new()
    };
    let view = if places.is_empty() {
        None
    } else {
        Some(view::parts(parts, &places).map_err(BindError::Options)?)
    };
    let robot = match (&options.robot, owners.as_slice()) {
        (None, _) if view.is_some() => {
            ParticipantId::new(VIEW).map_err(|e| BindError::Options(e.to_string()))?
        }
        (Some(robot), _) if owners.contains(&robot) => robot.clone(),
        (Some(robot), _) => {
            return Err(BindError::Options(format!("{robot} has declared no parts")));
        }
        (None, [one]) => (*one).clone(),
        (None, []) => return Err(BindError::Options("no robot has declared parts".into())),
        (None, many) => {
            let names: Vec<String> = many.iter().map(ToString::to_string).collect();
            return Err(BindError::Options(format!(
                "{} robots ({}): pass robot=",
                many.len(),
                names.join(", ")
            )));
        }
    };
    let names: Vec<&str> = spec
        .inputs
        .iter()
        .map(|i| i.entry.name.as_str())
        .chain(spec.actions.iter().map(|a| a.entry.name.as_str()))
        .collect();
    for entry in options.at.keys().chain(&options.positional) {
        if !names.contains(&entry.as_str()) {
            return Err(BindError::Options(format!(
                "an override names {entry:?}, which is not an entry of {}",
                options.name
            )));
        }
    }
    let binder = Binder {
        parts,
        view: view.as_deref(),
        places: &places,
        roster: target.roster,
        ..Binder::new(spec, options, robot)
    };
    binder.bind()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_casts_are_automatic() {
        assert_eq!(cast(DType::U8, DType::F32), Some(true));
        assert_eq!(cast(DType::I16, DType::F32), Some(true));
        assert_eq!(cast(DType::I32, DType::F32), Some(false));
        assert_eq!(cast(DType::F32, DType::F64), Some(true));
        assert_eq!(cast(DType::F64, DType::F32), Some(false));
        assert_eq!(cast(DType::U16, DType::I16), Some(false));
        assert_eq!(cast(DType::U16, DType::I32), Some(true));
        assert_eq!(cast(DType::Bool, DType::F32), None);
        assert_eq!(cast(DType::Bool, DType::U8), Some(true));
        assert_eq!(cast(DType::U8, DType::U8), Some(true));
        assert_eq!(cast(DType::F16, DType::F32), Some(true));
        assert_eq!(cast(DType::U32, DType::F64), Some(true));
        assert_eq!(cast(DType::U64, DType::F64), Some(false));
        assert_eq!(cast(DType::F32, DType::U64), Some(false));
        assert_eq!(cast(DType::F64, DType::I64), Some(false));
        assert_eq!(cast(DType::F16, DType::I8), Some(false));
        assert_eq!(cast(DType::I8, DType::I16), Some(true));
        assert_eq!(cast(DType::I8, DType::U64), Some(false));
        assert_eq!(cast(DType::U8, DType::Bool), Some(false));
        assert_eq!(cast(DType::F32, DType::Bool), None);
        assert_eq!(cast(DType::U8, DType::Utf8), None);
        assert_eq!(cast(DType::U32, DType::U64), Some(true));
        assert_eq!(cast(DType::I32, DType::I64), Some(true));
        assert_eq!(cast(DType::U8, DType::F16), Some(true));
        assert_eq!(cast(DType::I16, DType::F16), Some(false));
    }

    #[test]
    fn a_named_robot_without_parts_is_an_options_error() {
        let parts = crate::spec::normalise(
            &ParticipantId::new("bot").expect("id"),
            crate::wire::version::SPEC_VERSION,
            r#"{"task": {"kind": "text"}}"#,
        )
        .expect("robot");
        let spec = ControllerSpec::parse(r#"{"hz": 10, "inputs": {"t": {"kind": "text"}}}"#)
            .expect("controller");
        let options = RunOptions::named("t").robot("ghost").expect("robot");
        assert_eq!(
            bind(&spec, &parts, &options).err(),
            Some(BindError::Options("ghost has declared no parts".into()))
        );
        let options = RunOptions::named("t").robot("bot").expect("robot");
        assert!(bind(&spec, &parts, &options).is_ok());
    }

    #[test]
    fn with_no_capture_binding_everything_the_refusal_is_under_the_one_binding_most() {
        let robot = r#"{"l/a": {"kind": "text"}, "r/a": {"kind": "text"},
            "l/b/x": {"kind": "text"}, "l/b/y": {"kind": "text"}, "r/b/x": {"kind": "text"},
            "l/c/x": {"kind": "text"}, "l/c/y": {"kind": "text"},
            "r/c/x": {"kind": "text"}, "r/c/y": {"kind": "text"}}"#;
        let parts = crate::spec::normalise(
            &ParticipantId::new("bot").expect("id"),
            crate::wire::version::SPEC_VERSION,
            robot,
        )
        .expect("robot");
        let spec = ControllerSpec::parse(
            r#"{"hz": 10, "inputs": {"a": {"kind": "text", "at": "{s}/a"},
                "b": {"kind": "text", "at": "{s}/b/*"}, "c": {"kind": "text", "at": "{s}/c/*"}}}"#,
        )
        .expect("controller");
        let Err(BindError::Refused(refusal)) = bind(&spec, &parts, &RunOptions::named("t")) else {
            panic!("bound");
        };
        let problems: Vec<(Code, &str)> = refusal
            .problems
            .iter()
            .map(|p| (p.code, p.entry.as_str()))
            .collect();
        assert_eq!(problems, [(Code::Ambiguous, "c")]);
    }
}
