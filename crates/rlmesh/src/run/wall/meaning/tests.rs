use rlmesh_adapters::v1::ModelSpec;
use rlmesh_session::spec::{Kind, kinds, units};
use rlmesh_session::wire::{FieldSpec, PartSpec, ParticipantId};
use serde_json::{Value as Json, json};

use super::super::agree::{agree, unproven};
use super::*;
use crate::lockstep::robot_env::tests::parts;
use crate::lockstep::robot_env::{PartRole, RobotContract};

const CUSTOM: &str = "acme/thing";

fn every_kind() -> impl Iterator<Item = &'static str> {
    Kind::CORE.into_iter().map(Kind::name).chain([CUSTOM])
}

fn modes(kind: &str) -> &'static [&'static str] {
    match kind {
        CUSTOM => &["go"],
        kind => Kind::parse(kind).unwrap().command_modes(),
    }
}

/// A part of `kind`, at the path its roles expect, publishing every field it can.
fn declared(kind: &str, mode: Option<&str>) -> (&'static str, Json) {
    let (path, mut part) = match kind {
        "camera" => ("scene/cam", json!({"width": 4, "height": 3, "hz": 30})),
        "depth" => ("depth", json!({"width": 4, "height": 3, "hz": 30})),
        "joints" => (
            "arm",
            json!({"names": ["a", "b"], "fields": ["pos", "vel", "effort"]}),
        ),
        "hand" => (
            "hand",
            json!({"names": ["a", "b"], "fields": ["pos", "vel", "effort"]}),
        ),
        "wrench" => ("wrist/ft", json!({"frame": "tool"})),
        "imu" => (
            "imu",
            json!({"frame": "robot_base", "rotation": "axis_angle",
                   "fields": ["orientation", "ang_vel", "lin_acc", "gravity"]}),
        ),
        "pose" => (
            "tcp",
            json!({"frame": "robot_base", "child": "tool0", "rotation": "axis_angle"}),
        ),
        "gripper" => ("gripper", json!({})),
        "switch" => ("switch", json!({})),
        "value" => ("dial", json!({"unit": "pct"})),
        "velocity" => ("twist", json!({"frame": "robot_base", "dof": "spatial"})),
        "tactile" => ("skin", json!({"shape": [4]})),
        "text" => ("task", json!({})),
        "reward" => ("reward", json!({})),
        "success" => ("success", json!({})),
        CUSTOM => (
            "thing",
            json!({"frame": "tool", "fields": {"v": ["float32", [2]]}}),
        ),
        other => panic!("a part kind was added: give {other} a sample here and rows in TABLE"),
    };
    part["kind"] = json!(kind);
    if let Some(mode) = mode {
        part["command"] = json!(mode);
        part["safe"] = json!("stop");
    }
    (path, part)
}

/// A robot of one part, and a gripper to drive when the part itself is only read.
fn robot(path: &str, part: &Json) -> Vec<PartSpec> {
    let mut map = serde_json::Map::from_iter([(path.to_string(), part.clone())]);
    if part.get("command").is_none() {
        let gripper = json!({"kind": "gripper", "command": "position", "safe": "hold"});
        map.insert("left/gripper".into(), gripper);
    }
    let mut robot = parts(&Json::Object(map).to_string());
    robot.sort_by_key(|p| p.path.as_str() != path);
    robot
}

fn fields<'p>(part: &'p PartSpec, mode: Option<&str>) -> &'p [FieldSpec] {
    match mode {
        Some(_) => &part.command.as_ref().expect("a command").fields,
        None => &part.fields,
    }
}

#[test]
fn every_number_of_every_part_has_a_row_and_every_row_a_number() {
    let mut used = vec![false; TABLE.len()];
    for kind in every_kind() {
        for mode in [None]
            .into_iter()
            .chain(modes(kind).iter().copied().map(Some))
        {
            let (path, part) = declared(kind, mode);
            for field in fields(&robot(path, &part)[0], mode) {
                let row = row(kind, &field.name, mode).unwrap_or_else(|| {
                    panic!(
                        "no row says what {} of a {kind} part means ({mode:?})",
                        field.name
                    )
                });
                let at = TABLE.iter().position(|r| std::ptr::eq(r, row)).unwrap();
                used[at] = true;
            }
        }
    }
    let stale = TABLE.iter().zip(used).filter(|(_, used)| !used);
    let stale: Vec<_> = stale.map(|(r, _)| (r.kind, r.fields, r.mode)).collect();
    assert!(stale.is_empty(), "rows no part has: {stale:?}");
}

/// The kinds whose optional fields a robot leaves out one by one are read whole here.
#[test]
fn every_optional_field_of_a_kind_is_in_its_sample() {
    for kind in Kind::CORE {
        let (path, part) = declared(kind.name(), None);
        let robot = robot(path, &part);
        for field in kind.optional_fields() {
            let given = robot[0].fields.iter().any(|f| f.name == *field);
            assert!(given, "{kind}: its sample leaves out {field}");
        }
    }
}

fn arm() -> ParticipantId {
    ParticipantId::new("arm").unwrap()
}

/// Whether a run's checks let `spec` drive `robot`, the adapter's among them.
fn checked(robot: &[PartSpec], spec: &Json) -> Result<Vec<String>, String> {
    let text = spec.to_string();
    let parsed: ModelSpec = serde_json::from_str(&text).map_err(|e| format!("{e}: {text}"))?;
    let (_, contract) = agree(&arm(), robot, Some(&parsed)).map_err(|e| e.to_string())?;
    let tags = crate::lockstep::map::contract_tags(&contract.contract).expect("tags");
    let space = |space: &Option<rlmesh_spaces::SpaceSpec>| {
        crate::spaces::SpaceSpec::from_wire(space.clone().expect("a space"))
    };
    crate::adapters::resolve(
        &tags,
        &space(&contract.contract.observation_space),
        &space(&contract.contract.action_space),
        &serde_json::from_str(&text).unwrap(),
        crate::adapters::ResolveOptions::default(),
    )
    .map_err(|e| e.to_string())?;
    Ok(unproven(
        &arm(),
        robot,
        &contract,
        Some(&parsed),
        |_, _| true,
        8,
        10.0,
    ))
}

/// The leaf a spec that says all `at` says would hold.
fn honest(at: &PartRole) -> Json {
    let keys = [
        "role",
        "dim",
        "encoding",
        "range",
        "frame",
        "reference",
        "part",
        "labels",
        "polarity",
        "unit",
    ];
    let said = at.states.as_object().expect("a tag");
    let ranged = at.kind == "gripper";
    let said = said.iter().filter(|(key, value)| {
        keys.contains(&key.as_str()) && !value.is_null() && (key.as_str() != "range" || ranged)
    });
    Json::Object(said.map(|(k, v)| (k.clone(), v.clone())).collect())
}

/// A spec of `robot`'s own words for every role it gives or takes, with `edit` applied to the
/// leaves of the part at `path`.
fn spec_of(
    robot: &[PartSpec],
    path: &str,
    mode: Option<&str>,
    allow: &[&str],
    edit: impl Fn(&PartRole, &mut Json),
) -> Json {
    let contract = RobotContract::from_parts("arm", robot, None, None).expect("a contract");
    let mut input = serde_json::Map::new();
    let mut output = Vec::new();
    for at in &contract.roles {
        let mut leaf = honest(at);
        let key = format!("{}_{}", at.role, at.path).replace('/', "_");
        if at.path == path && at.mode.is_some() == mode.is_some() {
            edit(at, &mut leaf);
        }
        match (&at.mode, at.kind.as_str()) {
            (Some(_), _) => output.push(leaf),
            (None, "camera") => {
                let image = json!({"type": "image", "role": at.role, "height": 3, "width": 4});
                input.insert(key, image);
            }
            (None, "text") => {
                let text = json!({"type": "text", "role": at.role});
                input.insert(key, text);
            }
            (None, _) => {
                let state = json!({"type": "state", "components": [leaf]});
                input.insert(key, state);
            }
        }
    }
    json!({"input": input, "output": {"components": output}, "allow": allow})
}

/// The key a spec states `aspect` under, and another value for it.
fn stated(aspect: Aspect, at: &PartRole) -> Option<(&'static str, Json)> {
    Some(match aspect {
        Aspect::Unit => ("unit", json!(0.0174533)),
        Aspect::Sign => ("polarity", json!("close")),
        Aspect::Range => ("range", json!([-1, 1])),
        Aspect::Frame => ("frame", json!("world")),
        Aspect::Reference => ("reference", json!("target")),
        Aspect::Order => ("labels", json!(["b", "a"])),
        Aspect::Encoding => ("encoding", json!("euler_xyz")),
        Aspect::Zero | Aspect::Point | Aspect::Rate | Aspect::Step => return None,
    })
    .filter(|(key, _)| at.states.get(*key).is_some_and(|v| !v.is_null()) || *key == "range")
}

/// Whether two sides that state `aspect` differently still meet, once the spec allows it.
fn converts(aspect: Aspect) -> Option<&'static str> {
    match aspect {
        Aspect::Unit => Some("convert_units"),
        Aspect::Sign => Some("flip_gripper"),
        Aspect::Range | Aspect::Order | Aspect::Encoding => Some(""),
        _ => None,
    }
}

#[test]
fn every_rule_does_what_the_table_says_of_it() {
    let mut walked = 0;
    for row in TABLE.iter().filter(|row| row.counts()) {
        let kind = if row.kind.is_empty() {
            CUSTOM
        } else {
            row.kind
        };
        let mode = match row.mode {
            Some("*") => Some("go"),
            mode => mode,
        };
        let (path, mut part) = declared(kind, mode);
        if row.fields == ["gravity"] {
            part["fields"] = json!(["gravity"]);
            part.as_object_mut().unwrap().remove("rotation");
        }
        let robot = robot(path, &part);
        let contract = RobotContract::from_parts("arm", &robot, None, None).unwrap();
        let place = format!("{kind} {:?} {mode:?}", row.fields);
        let whole = spec_of(&robot, path, mode, &[], |_, _| {});
        let said = checked(&robot, &whole)
            .unwrap_or_else(|why| panic!("{place}: a spec that says it all is refused: {why}"));
        let covers = |at: &PartRole| {
            let named = super::super::agree::fields(at, &robot[0]);
            at.path == path
                && at.mode.is_some() == mode.is_some()
                && named
                    .iter()
                    .any(|field| row.fields.is_empty() || row.fields.contains(field))
        };
        let role = contract.roles.iter().find(|at| covers(at));
        for aspect in Aspect::ALL {
            walked += 1;
            match row.rule(aspect) {
                Rule::Fixed | Rule::None => {}
                Rule::Said(gap) => {
                    let about = |line: &&String| line.starts_with(&format!("arm:{path} "));
                    let about: Vec<&String> = said.iter().filter(about).collect();
                    let raw = role.is_none().then_some("a function of the model's own");
                    let what = raw.unwrap_or(gap.what);
                    assert!(
                        about.iter().any(|line| line.contains(what)),
                        "{place} {aspect:?}: nothing says {what:?}: {said:#?}"
                    );
                    if raw.is_none() {
                        let after = gap.remedy.split_at(1).1;
                        assert!(about.iter().any(|line| line.contains(after)), "{said:#?}");
                    }
                }
                Rule::Proven if aspect == Aspect::Rate => {
                    let commanded = [&robot[0]];
                    let rate = |clock: crate::clock::Wall, timing| {
                        super::super::spec::tick_rate(&clock, timing, false, "arm", &commanded)
                    };
                    let why = rate(crate::Clock::wall(), None).unwrap_err().to_string();
                    assert!(
                        why.contains("clock's tick_hz") && why.contains("timing"),
                        "{why}"
                    );
                    let own = rate(crate::Clock::wall(), Some(10.0)).unwrap();
                    assert_eq!(own, (10.0, None));
                    let both = rate(crate::Clock::wall().tick_hz(20.0), Some(10.0));
                    let both = both.unwrap_err().to_string();
                    for named in ["is 20", "gives 10", "2 times as fast", "\"change_rate\""] {
                        assert!(both.contains(named), "{named}: {both}");
                    }
                }
                Rule::Proven => {
                    let role = role.unwrap_or_else(|| panic!("{place}: no role"));
                    let (key, other) = stated(aspect, role)
                        .unwrap_or_else(|| panic!("{place} {aspect:?}: the robot states nothing"));
                    let silent = spec_of(&robot, path, mode, &[], |at, leaf| {
                        if covers(at) {
                            leaf.as_object_mut().unwrap().remove(key);
                        }
                    });
                    let why = checked(&robot, &silent)
                        .expect_err(&format!("{place} {aspect:?}: the spec's silence passes"));
                    assert!(why.contains(key), "{place} {aspect:?}: {why}");
                    if aspect != Aspect::Encoding {
                        let lines = why.split("the spec's lines read:").nth(1);
                        let lines = lines.unwrap_or_else(|| panic!("{place} {aspect:?}: {why}"));
                        assert!(lines.contains(&format!("{key}=")), "{place}: {why}");
                    }
                    let differ = |allow: &[&str]| {
                        let spec = spec_of(&robot, path, mode, allow, |at, leaf| {
                            if covers(at) {
                                leaf[key] = other.clone();
                            }
                        });
                        checked(&robot, &spec)
                    };
                    // A direction is no rotation, so nothing converts it.
                    let direction = row.fields == ["gravity"] && aspect == Aspect::Encoding;
                    match converts(aspect).filter(|_| !direction) {
                        Some("") => {
                            differ(&[]).unwrap_or_else(|why| panic!("{place} {aspect:?}: {why}"));
                        }
                        Some(allow) => {
                            let why = differ(&[]).unwrap_err();
                            assert!(why.contains(allow), "{place} {aspect:?}: {why}");
                            differ(&[allow])
                                .unwrap_or_else(|why| panic!("{place} {aspect:?}: {why}"));
                        }
                        None => {
                            let why = differ(&[]).unwrap_err();
                            let both = [&other, &role.states[key]];
                            for value in both {
                                assert!(why.contains(&value.to_string()), "{place}: {why}");
                            }
                        }
                    }
                }
                Rule::Ordered => {
                    let role = role.unwrap_or_else(|| panic!("{place}: no role"));
                    let names = role.states["labels"].as_array().expect("an order").clone();
                    let labelled = |labels: Json| {
                        let spec = spec_of(&robot, path, mode, &[], |at, leaf| {
                            if covers(at) {
                                leaf["labels"] = labels.clone();
                            }
                        });
                        checked(&robot, &spec)
                    };
                    let said = labelled(Json::Null).unwrap_or_else(|why| panic!("{place}: {why}"));
                    let own: Vec<&str> = names.iter().filter_map(Json::as_str).collect();
                    let plain = super::super::agree::plain(&own);
                    assert_eq!(
                        said.iter().any(|line| line.contains("in that order")),
                        !plain,
                        "{place}: {said:#?}"
                    );
                    let turned: Vec<Json> = names.iter().rev().cloned().collect();
                    labelled(json!(turned)).unwrap_or_else(|why| panic!("{place}: {why}"));
                    let mut strange = names;
                    strange[0] = json!("yaw");
                    let why = labelled(json!(strange)).unwrap_err();
                    assert!(why.contains("its labels name \"yaw\""), "{place}: {why}");
                }
                Rule::IfStated => {
                    let ranged = |range: Json| {
                        let spec = spec_of(&robot, path, mode, &[], |at, leaf| {
                            if covers(at) {
                                leaf["range"] = range.clone();
                            }
                        });
                        checked(&robot, &spec)
                    };
                    let why = ranged(json!([0, 1])).unwrap_err();
                    assert!(why.contains("only a gripper's range is mapped"), "{why}");
                }
            }
        }
    }
    assert!(walked > 300, "{walked}");
}

/// What `row` leaves unproven of what `part` states for `role`, or says nothing of.
fn weak(row: &Row, role: &PartRole, part: &PartSpec) -> Vec<String> {
    let mut weak = Vec::new();
    for (key, value) in role.states.as_object().expect("a tag") {
        let aspect = match key.as_str() {
            _ if value.is_null() || *value == json!(false) => continue,
            "unit" => Aspect::Unit,
            "polarity" => Aspect::Sign,
            "range" => Aspect::Range,
            "frame" => Aspect::Frame,
            "reference" => Aspect::Reference,
            "labels" => Aspect::Order,
            "encoding" => Aspect::Encoding,
            "type" | "role" | "dim" | "part" | "provenance" | "drops_nonfinite" | "layout"
            | "upside_down" => {
                continue;
            }
            other => panic!("a part states {other}: say which aspect of the table it is"),
        };
        let ranged = aspect == Aspect::Range && row.rule(aspect) == Rule::IfStated;
        if !matches!(row.rule(aspect), Rule::Proven | Rule::Ordered) && !ranged {
            weak.push(format!("{key} is stated and {:?}", row.rule(aspect)));
        }
    }
    // A place has a zero: a joint's is where its maker put it, any other's its frame's.
    let place = role.role.ends_with("rot")
        || fields(part, role.mode.as_deref())
            .iter()
            .filter(|f| row.fields.contains(&f.name.as_str()))
            .any(|f| ["rad", "deg", "m", "mm"].contains(&f.unit.as_str()));
    let zero = row.rule(Aspect::Zero);
    let joints = ["joints", "hand"].contains(&part.kind.as_str());
    let kept = matches!(zero, Rule::Said(_)) || zero == Rule::Fixed && !joints;
    if place && role.mode.as_deref() != Some("delta") && !kept {
        weak.push(format!("its zero is {zero:?}"));
    }
    weak
}

#[test]
fn whatever_a_part_states_for_a_role_is_proven_and_a_place_has_a_zero() {
    let check = |table: &[Row]| -> Vec<String> {
        let mut found = Vec::new();
        for kind in every_kind() {
            for mode in [None]
                .into_iter()
                .chain(modes(kind).iter().copied().map(Some))
            {
                // A model commands no switch.
                if (kind, mode) == ("switch", Some("set")) {
                    continue;
                }
                let (path, part) = declared(kind, mode);
                let robot = robot(path, &part);
                let contract = RobotContract::from_parts("arm", &robot, None, None).unwrap();
                let roles = contract.roles.iter();
                for role in roles.filter(|r| r.path == path && r.mode.is_some() == mode.is_some()) {
                    for field in super::super::agree::fields(role, &robot[0]) {
                        let row = row_of(table, kind, field, mode).unwrap();
                        let weak = weak(row, role, &robot[0]);
                        found.extend(weak.iter().map(|w| format!("{kind} {field} {mode:?}: {w}")));
                    }
                }
            }
        }
        found
    };
    assert_eq!(check(TABLE), [""; 0]);

    // Each of these passed every other test when it was weakened, with the document written again.
    for (kind, field, mode, aspect) in [
        ("velocity", "angular", None, Aspect::Frame),
        ("joints", "pos", Some("position"), Aspect::Zero),
        ("wrench", "force", Some("wrench"), Aspect::Unit),
        ("pose", "pos", Some("delta"), Aspect::Reference),
    ] {
        let mut table = TABLE.to_vec();
        let at = table
            .iter()
            .position(|r| r.kind == kind && r.fields.contains(&field) && r.mode == mode);
        table[at.unwrap()].rules[aspect as usize] = Rule::None;
        assert!(!check(&table).is_empty(), "{kind} {field} {aspect:?}");
    }
}

#[test]
fn a_model_meets_every_unit_a_part_may_declare_in_si() {
    let mut walked = Vec::new();
    for kind in Kind::CORE {
        for mode in [None]
            .into_iter()
            .chain(kind.command_modes().iter().copied().map(Some))
        {
            let (path, part) = declared(kind.name(), mode);
            let plain = robot(path, &part);
            for field in fields(&plain[0], mode) {
                let quantity = kinds::quantity(kind, &field.name, &field.unit);
                let linear = kinds::joint_quantity(&field.name, true);
                let mut declarable = quantity.alternatives();
                if kind.is_joint_set() {
                    declarable.extend(linear.alternatives());
                }
                for unit in declarable {
                    let mut part = part.clone();
                    if kind.is_joint_set() && linear.accepts(unit) {
                        part["prismatic"] = json!(true);
                    }
                    match kind {
                        Kind::Depth if unit == "mm" => part["dtype"] = json!("uint16"),
                        Kind::Depth => {}
                        _ => part["units"] = json!({ field.name.clone(): unit }),
                    }
                    if unit == "m" && kind == Kind::Gripper {
                        part["width_m"] = json!([0, 0.08]);
                    }
                    let place = format!("{kind} {} {mode:?} in {unit}", field.name);
                    let robot = robot(path, &part);
                    let at = fields(&robot[0], mode)
                        .iter()
                        .find(|f| f.name == field.name);
                    assert_eq!(at.unwrap().unit, unit, "{place}: not declared");
                    let factor = through(&robot, mode, &field.name)
                        .unwrap_or_else(|why| panic!("{place}: {why}"));
                    let quantity = kinds::quantity(kind, &field.name, unit);
                    let expected = match unit {
                        "m" if kind == Kind::Gripper => 0.08,
                        unit => 1.0 / units::to_si(quantity, unit, 1.0).unwrap(),
                    };
                    assert!((factor / expected - 1.0).abs() < 1e-5, "{place}: {factor}");
                    walked.push(place);
                }
            }
        }
    }
    assert!(walked.len() > 50, "{walked:#?}");
}

/// The robot's own value for one SI unit of `field`, as the run's bound controller delivers or
/// packs it.
fn through(robot: &[PartSpec], mode: Option<&str>, field: &str) -> Result<f64, String> {
    use rlmesh_session::spec::apply::{Tensor, Value, encode, unpack_actions};
    use rlmesh_session::wire::Layout;
    let part = &robot[0];
    let cadence = super::super::spec::Cadence {
        tick_hz: 10.0,
        tick_hz_given: true,
        replan_every: 1,
        chunk: 4,
    };
    let entry = crate::lockstep::robot_env::dotted(part.path.as_str());
    let commanded: Vec<&PartSpec> = robot.iter().filter(|p| p.command.is_some()).collect();
    let read = [(entry.as_str(), part)];
    let read = if mode.is_none() { &read[..] } else { &[] };
    let mut robot = robot.to_vec();
    for (i, part) in robot.iter_mut().enumerate() {
        part.owner = arm();
        part.channel = rlmesh_session::wire::ChannelId(2 * i as u32 + 1);
        part.applied_channel = Some(rlmesh_session::wire::ChannelId(2 * i as u32 + 2));
    }
    let controlled = super::super::spec::controlled("m", &arm(), read, &commanded, &cadence, None)
        .map_err(|e| e.to_string())?;
    let binding = rlmesh_session::spec::bind(&controlled.spec, &robot, &controlled.options)
        .map_err(|e| e.to_string())?;
    let ones =
        |f: &FieldSpec, frames: usize| vec![1.0; f.elements().unwrap_or(1) as usize * frames];
    if mode.is_none() {
        let layout = Layout::of(&part.fields)?;
        let mut sample = vec![0; layout.stride().unwrap_or(0)];
        for (i, f) in part.fields.iter().enumerate() {
            if f.name == field {
                sample[layout.field(i).unwrap()].copy_from_slice(&encode(f.dtype, &ones(f, 1)));
            }
        }
        let row = binding.inputs.first().ok_or("no input")?;
        let value = row.apply(&[&sample]).map_err(|e| e.0)?;
        let at = part.fields.iter().take_while(|f| f.name != field);
        let skip: u64 = at.filter_map(FieldSpec::elements).sum();
        let delivered = match value {
            Value::Tensor(t) => t.to_f64()[skip as usize],
            Value::Dict(all) => all.iter().find(|(n, _)| n == field).unwrap().1.to_f64()[0],
            Value::Text(_) => return Err("a text".into()),
        };
        return Ok(1.0 / delivered);
    }
    let command = &part.command.as_ref().unwrap().fields;
    let tensors = command.iter().map(|f| {
        let shape = std::iter::once(4).chain(f.shape.iter().copied()).collect();
        let values = match f.name == field {
            true => ones(f, 4),
            false => vec![0.0; ones(f, 4).len()],
        };
        (f.name.clone(), Tensor::from_f64(f.dtype, shape, &values))
    });
    let packed = binding.actions[0]
        .pack(&Value::Dict(tensors.collect()))
        .map_err(|e| e.0)?;
    let Value::Dict(fields) = unpack_actions(command, &packed).map_err(|e| e.0)? else {
        return Err("no fields".into());
    };
    Ok(fields.iter().find(|(n, _)| n == field).unwrap().1.to_f64()[0])
}

#[test]
fn a_part_that_cannot_say_what_a_spec_can_is_named_with_what_to_do() {
    let spec = |robot: &[PartSpec], path: &str, mode, frame: &str| {
        let frame = frame.to_string();
        spec_of(robot, path, mode, &[], move |_, leaf| {
            if !frame.is_empty() {
                leaf["frame"] = json!(frame);
            }
        })
    };
    for (kind, mode) in [
        ("pose", Some("delta")),
        ("wrench", None),
        ("velocity", Some("velocity")),
    ] {
        let (path, mut part) = declared(kind, mode);
        let known = robot(path, &part);
        part["frame"] = json!("base");
        let robot = robot(path, &part);
        for frame in ["", "robot_base"] {
            let why = checked(&robot, &spec(&known, path, mode, frame)).unwrap_err();
            for named in [
                "\"base\"",
                "x forward, y left",
                "converts nothing",
                "robot's driver",
            ] {
                assert!(why.contains(named), "{kind} {frame:?} {named}: {why}");
            }
        }
    }
    let nameless =
        parts(r#"{"arm": {"kind": "joints", "count": 2, "command": "position", "safe": "stop"}}"#);
    for labels in [None, Some(json!(["a", "b"]))] {
        let spec = spec_of(&nameless, "arm", Some("position"), &[], |_, leaf| {
            if let Some(labels) = &labels {
                leaf["labels"] = labels.clone();
            }
        });
        let said = checked(&nameless, &spec).unwrap_or_else(|why| panic!("{labels:?}: {why}"));
        let none = said
            .iter()
            .any(|line| line.contains("names none of its joints"));
        assert!(none, "{said:?}");
    }
}

fn mark(row: &Row, aspect: Aspect) -> String {
    match row.rule(aspect) {
        Rule::Proven => "**proven**".into(),
        Rule::IfStated => "if stated".into(),
        Rule::Fixed => "fixed".into(),
        Rule::Ordered => "ordered".into(),
        Rule::None => String::new(),
        Rule::Said(_) => "said".into(),
    }
}

fn rendered() -> String {
    let mut out = String::from(include_str!("head.md"));
    let names: Vec<String> = Aspect::ALL
        .iter()
        .map(|a| format!("{a:?}").to_lowercase())
        .collect();
    out.push_str(&format!("\n| Part | {} |\n", names.join(" | ")));
    out.push_str(&format!("|---|{}\n", "---|".repeat(names.len())));
    let mut gaps: Vec<Gap> = Vec::new();
    for row in TABLE {
        let kind = if row.kind.is_empty() {
            "a kind of its own"
        } else {
            row.kind
        };
        let fields = row.fields.join(", ");
        let how = match row.mode {
            None => "read".to_string(),
            Some("*") => "commanded".to_string(),
            Some(mode) => format!("commanded, {mode}"),
        };
        let place = format!("{kind} {fields}").trim().to_string();
        let marks: Vec<String> = Aspect::ALL.iter().map(|a| mark(row, *a)).collect();
        out.push_str(&format!("| {place} ({how}) | {} |\n", marks.join(" | ")));
        for rule in row.rules {
            if let Rule::Said(gap) = rule
                && !gaps.contains(&gap)
            {
                gaps.push(gap);
            }
        }
    }
    out.push_str(
        "\nWhat is said, and what the user can do:\n\n| Nothing checks | What to do |\n|---|---|\n",
    );
    for gap in gaps {
        out.push_str(&format!("| {} | {} |\n", gap.what, gap.remedy));
    }
    out
}

#[test]
fn the_table_the_docs_show_is_the_one_the_run_reads() {
    let rendered = rendered();
    if std::env::var_os("RLMESH_WRITE_MEANING").is_some() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/run/wall/meaning.md");
        std::fs::write(path, &rendered).unwrap();
        return;
    }
    // The repository's formatter pads the table's columns.
    let words = |text: &str| {
        let kept = text.chars().filter(|c| !c.is_whitespace() && *c != '-');
        kept.collect::<String>()
    };
    assert_eq!(
        words(&rendered),
        words(include_str!("../meaning.md")),
        "write it again with RLMESH_WRITE_MEANING=1"
    );
}
