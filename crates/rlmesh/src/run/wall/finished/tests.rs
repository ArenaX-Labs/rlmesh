use rlmesh_adapters::v1::{ModelSpec, SpaceView};
use rlmesh_session::wire::ParticipantId;
use serde_json::{Value as Json, json};

use super::super::agree::{agree, unproven};
use super::*;
use crate::lockstep::robot_env::tests::parts;

const DEG: f64 = 0.017453292519943295;
const PI: f64 = std::f64::consts::PI;

/// The `Actuator` or `State` a printed line builds, as JSON.
fn pasted(line: &str) -> (bool, Json) {
    let (call, args) = line
        .trim()
        .strip_suffix(')')
        .unwrap()
        .split_once('(')
        .unwrap();
    let mut depth = 0;
    let mut args: Vec<String> = args
        .split(|c| {
            depth += i32::from("([".contains(c)) - i32::from(")]".contains(c));
            depth == 0 && c == ','
        })
        .map(|arg| arg.trim().to_string())
        .collect();
    let mut leaf = json!({"role": args.remove(0).trim_matches('"')});
    for arg in args {
        let (key, value) = arg.split_once('=').unwrap();
        let value = value
            .replace('(', "[")
            .replace(')', "]")
            .replace("True", "true");
        let value: Json = serde_json::from_str(&value).unwrap_or_else(|_| panic!("{line}"));
        let listed = value.is_array() && ["scale", "offset"].contains(&key);
        leaf[if listed {
            format!("axis_{key}")
        } else {
            key.into()
        }] = value;
    }
    (call == "Actuator", leaf)
}

/// A spec of one output, or of one state read beside a gripper's command.
fn spec(leaf: &Json, allow: &[String]) -> Json {
    let grip = json!({"role": "action/gripper", "dim": 1, "polarity": "open", "range": [0, 1]});
    match leaf["role"].as_str().unwrap().starts_with("proprio") {
        true => json!({"input": {"s": {"type": "state", "components": [leaf]}},
                       "output": {"components": [grip]}, "allow": allow}),
        false => json!({"input": {}, "output": {"components": [leaf]}, "allow": allow}),
    }
}

/// What `values` arrive as once the run's checks let `spec` pass, and what the run warns of.
fn run(robot: &str, spec: &Json, values: &[f32]) -> Result<(Vec<f64>, Vec<String>), String> {
    let arm = ParticipantId::new("arm").unwrap();
    let spec: ModelSpec =
        serde_json::from_value(spec.clone()).map_err(|e| format!("{e}: {spec}"))?;
    let (robot, contract) = agree(&arm, &parts(robot), Some(&spec)).map_err(|e| e.to_string())?;
    let env = &contract.contract;
    let plan = rlmesh_adapters::v1::resolve(
        &crate::lockstep::map::contract_tags(env).unwrap(),
        &SpaceView::from(env.observation_space.as_ref().unwrap()),
        &SpaceView::from(env.action_space.as_ref().unwrap()),
        &spec,
        true,
    )
    .map_err(|e| e.to_string())?;
    let said = unproven(&arm, &robot, &contract, Some(&spec), |_, _| true, 8);
    let arrives = match plan.obs_plans.first() {
        Some(ObsPlan::State(state)) => state
            .apply(&mut |_| Ok(values.to_vec()), None)
            .map_err(|e| e.to_string())?
            .to_f64(),
        _ => {
            let out = plan.action_plan.apply(values).map_err(|e| e.to_string())?;
            out.into_iter().map(f64::from).collect()
        }
    };
    Ok((arrives, said))
}

fn close(got: &[f64], want: &[f64]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-4)
}

/// Runs `leaf` until nothing refuses it, pasting what each refusal prints, and gives what `values`
/// arrive as with every refusal met.
fn followed(robot: &str, leaf: &Json, allow: &[&str], values: &[f32]) -> (Vec<f64>, Vec<String>) {
    let (mut leaf, mut met) = (leaf.clone(), Vec::new());
    let mut allow: Vec<String> = allow.iter().map(|a| (*a).to_string()).collect();
    loop {
        let why = match run(robot, &spec(&leaf, &allow), values) {
            Ok((arrives, _)) => return (arrives, met),
            Err(why) => why,
        };
        assert!(met.len() < 4, "following it never ends: {met:#?} {why}");
        let printed = why.lines().find(|l| l.starts_with("    "));
        if let Some(line) = printed {
            leaf = pasted(line).1;
        }
        let words = [CONVERT_UNITS, FLIP_GRIPPER].map(String::from);
        let asked: Vec<String> = words
            .into_iter()
            .filter(|w| why.contains(&format!("{w:?}")) && !allow.contains(w))
            .collect();
        assert!(
            printed.is_some() || !asked.is_empty(),
            "nothing to follow: {why}"
        );
        allow.extend(asked);
        met.push(why);
    }
}

fn joints(more: &str) -> String {
    format!(
        r#"{{"arm": {{"kind": "joints", "names": ["a", "b"], "command": "position",
            "safe": "stop"{more}}}, "gripper": {{"kind": "gripper", "command": "position",
            "safe": "hold"}}}}"#
    )
}

/// `role` with `more` keys, as an output of two joints.
fn leaf(role: &str, more: Json) -> Json {
    let mut leaf = json!({"role": role});
    if role == "action/joint_pos" {
        leaf["dim"] = json!(2);
    }
    if role.ends_with("joint_pos") {
        leaf["labels"] = json!(["a", "b"]);
    }
    if role.ends_with("gripper") {
        leaf["dim"] = json!(1);
    }
    let more = more.as_object().unwrap().clone();
    leaf.as_object_mut().unwrap().extend(more);
    leaf
}

#[test]
fn a_robot_s_limits_never_change_what_it_is_told() {
    let model = leaf("action/joint_pos", json!({"unit": 0.5, "range": [-1, 1]}));
    let reads = leaf("proprio/joint_pos", json!({"unit": 1, "range": [-PI, PI]}));
    let allow = [CONVERT_UNITS.to_string()];
    for limits in ["", "[-3, 3]", "[0, 1]", "[-1, 3]", "[0, 6.283185307179586]"] {
        let limited = match limits {
            "" => String::new(),
            of => format!(r#", "limits": {{"pos": {of}}}, "range": {{"pos": {of}}}"#),
        };
        let robot = joints(&limited);
        let (told, _) = run(&robot, &spec(&model, &allow), &[0.0, 0.5]).unwrap();
        assert!(close(&told, &[0.0, 0.25]), "limits {limits}: {told:?}");
        let (read, _) = run(&robot, &spec(&reads, &[]), &[0.5, 1.0]).unwrap();
        assert!(close(&read, &[0.5, 1.0]), "limits {limits}: {read:?}");
    }
}

/// A leaf's role and other keys, the values one side gives, what they mean at the other, and how
/// many refusals come first.
type Given = (&'static str, Json, Vec<f32>, Vec<f64>, usize);

/// What the spec says of each value is what arrives: at once, or once each refusal is followed.
#[test]
fn a_spec_that_is_true_moves_the_robot_as_it_says_or_is_refused_with_lines_that_do() {
    let (joint, reads) = ("action/joint_pos", "proprio/joint_pos");
    let (grip, open) = ("action/gripper", "proprio/gripper");
    let list = |a: f64, b: f64| json!([a, b]);
    let both = [CONVERT_UNITS, FLIP_GRIPPER];
    let rows: Vec<Given> = vec![
        (
            joint,
            json!({"unit": 1, "range": [-PI, PI]}),
            vec![0.5, 1.0],
            vec![0.5, 1.0],
            0,
        ),
        (
            joint,
            json!({"unit": DEG, "range": [0, 180]}),
            vec![90.0, 0.0],
            vec![PI / 2.0, 0.0],
            1,
        ),
        (
            joint,
            json!({"unit": DEG}),
            vec![90.0, 0.0],
            vec![PI / 2.0, 0.0],
            1,
        ),
        (
            joint,
            json!({"unit": 1, "scale": 57.29577951308232}),
            vec![0.02, 0.0],
            vec![0.02, 0.0],
            1,
        ),
        (
            joint,
            json!({"unit": DEG, "scale": DEG}),
            vec![90.0, 90.0],
            vec![PI / 2.0, PI / 2.0],
            0,
        ),
        (
            joint,
            json!({"unit": 1, "axis_scale": list(57.29577951308232, 57.29577951308232)}),
            vec![0.02, 0.0],
            vec![0.02, 0.0],
            1,
        ),
        (
            joint,
            json!({"unit": DEG, "axis_scale": list(DEG, DEG)}),
            vec![90.0, 45.0],
            vec![PI / 2.0, PI / 4.0],
            1,
        ),
        (
            joint,
            json!({"unit": DEG, "axis_scale": list(DEG, -DEG)}),
            vec![90.0, 90.0],
            vec![PI / 2.0, -PI / 2.0],
            1,
        ),
        (
            joint,
            json!({"unit": DEG, "axis_scale": list(DEG, -DEG), "offset": 0.1}),
            vec![90.0, 0.0],
            vec![PI / 2.0 + 0.1, 0.1],
            1,
        ),
        (
            joint,
            json!({"unit": 1, "axis_scale": list(1.0, -1.0)}),
            vec![0.5, 0.5],
            vec![0.5, -0.5],
            0,
        ),
        (
            joint,
            json!({"unit": 1, "axis_scale": list(0.125, 0.25), "axis_offset": list(0.1, 0.8)}),
            vec![1.0, 1.0],
            vec![0.225, 1.05],
            0,
        ),
        (
            joint,
            json!({"unit": 1, "range": [0, 2], "invert": true}),
            vec![0.5, 0.0],
            vec![-0.5, 0.0],
            1,
        ),
        (
            joint,
            json!({"unit": 1, "labels": ["b", "a"]}),
            vec![0.5, 0.0],
            vec![0.0, 0.5],
            0,
        ),
        (
            reads,
            json!({"unit": 1, "range": [-PI, PI]}),
            vec![0.5, 1.0],
            vec![0.5, 1.0],
            0,
        ),
        (
            reads,
            json!({"unit": DEG, "labels": ["b", "a"]}),
            vec![0.0, PI as f32],
            vec![180.0, 0.0],
            1,
        ),
        (
            reads,
            json!({"unit": 1, "axis_scale": list(57.29577951308232, 57.29577951308232)}),
            vec![0.5, 1.0],
            vec![0.5, 1.0],
            1,
        ),
        (
            reads,
            json!({"unit": DEG, "scale": 57.29577951308232}),
            vec![PI as f32, 0.0],
            vec![180.0, 0.0],
            0,
        ),
        (
            reads,
            json!({"unit": 1, "scale": -1, "offset": 0.5}),
            vec![0.5, 1.0],
            vec![0.0, -0.5],
            0,
        ),
        (
            grip,
            json!({"polarity": "open", "range": [-1, 1]}),
            vec![-1.0],
            vec![0.0],
            0,
        ),
        (
            grip,
            json!({"polarity": "close", "range": [-1, 1]}),
            vec![-1.0],
            vec![1.0],
            1,
        ),
        (
            grip,
            json!({"polarity": "open", "range": [-1, 1], "scale": 0.5, "offset": 0.5}),
            vec![-1.0],
            vec![0.0],
            1,
        ),
        (
            grip,
            json!({"polarity": "close", "range": [-1, 1], "scale": -1, "offset": 1}),
            vec![-1.0],
            vec![1.0],
            0,
        ),
        (
            grip,
            json!({"polarity": "close", "range": [-1, 1], "axis_scale": [-1], "axis_offset": [1]}),
            vec![-1.0],
            vec![1.0],
            1,
        ),
        (
            grip,
            json!({"polarity": "close", "range": [-1, 1], "invert": true}),
            vec![-1.0],
            vec![1.0],
            0,
        ),
        (
            grip,
            json!({"polarity": "open", "range": [0, 0.08]}),
            vec![0.08],
            vec![1.0],
            0,
        ),
        (
            grip,
            json!({"polarity": "open", "binary": true, "range": [-1, 1], "threshold": 0}),
            vec![-0.2],
            vec![0.0],
            1,
        ),
        (
            grip,
            json!({"polarity": "close", "binary": true, "range": [-1, 1], "threshold": 0}),
            vec![-0.2],
            vec![1.0],
            1,
        ),
        (
            grip,
            json!({"polarity": "open", "binary": true, "threshold": 0}),
            vec![-0.2],
            vec![0.0],
            0,
        ),
        (
            grip,
            json!({"polarity": "open", "binary": true, "range": [-1, 1]}),
            vec![-0.2],
            vec![0.0],
            0,
        ),
        (
            open,
            json!({"polarity": "open", "range": [-1, 1]}),
            vec![0.25],
            vec![-0.5],
            0,
        ),
        (
            open,
            json!({"polarity": "close", "range": [-1, 1]}),
            vec![0.25],
            vec![0.5],
            1,
        ),
        (
            open,
            json!({"polarity": "open", "range": [-1, 1], "scale": 2, "offset": -1}),
            vec![0.25],
            vec![-0.5],
            1,
        ),
    ];
    for (role, more, values, means, refusals) in rows {
        let leaf = leaf(role, more);
        for allow in [&[][..], &both] {
            let (arrives, met) = followed(&joints(""), &leaf, allow, &values);
            assert!(
                close(&arrives, &means),
                "{leaf}: {values:?} {arrives:?} {met:#?}"
            );
            assert!(met.len() <= refusals, "{leaf} {allow:?}: {met:#?}");
            assert!(
                !allow.is_empty() || met.len() == refusals,
                "{leaf}: {met:#?}"
            );
        }
    }
}

/// A leaf that leaves a key out is refused with a line that runs, and that moves the robot as the
/// spec did without it.
#[test]
fn a_line_that_fills_in_what_is_unsaid_changes_nothing() {
    let rows: Vec<(&str, Json, Vec<f32>, Vec<f64>)> = vec![
        (
            "action/joint_pos",
            json!({}),
            vec![0.5, 0.0],
            vec![0.5, 0.0],
        ),
        (
            "action/joint_pos",
            json!({"scale": 2, "offset": 0.1}),
            vec![0.5, 0.0],
            vec![1.1, 0.1],
        ),
        (
            "action/joint_pos",
            json!({"axis_scale": [DEG, -DEG]}),
            vec![90.0, 90.0],
            vec![PI / 2.0, -PI / 2.0],
        ),
        (
            "proprio/joint_pos",
            json!({"scale": 57.29577951308232}),
            vec![PI as f32, 0.0],
            vec![180.0, 0.0],
        ),
        (
            "action/gripper",
            json!({"scale": -1, "offset": 1}),
            vec![0.2],
            vec![0.8],
        ),
        (
            "action/gripper",
            json!({"scale": 0.5, "offset": 0.5}),
            vec![-1.0],
            vec![0.0],
        ),
        (
            "action/gripper",
            json!({"binary": true, "threshold": 0}),
            vec![-0.2],
            vec![0.0],
        ),
        (
            "proprio/gripper",
            json!({"scale": 2, "offset": -1}),
            vec![0.25],
            vec![-0.5],
        ),
        (
            "proprio/gripper",
            json!({"scale": -1, "offset": 1}),
            vec![0.25],
            vec![0.75],
        ),
    ];
    for (role, more, values, means) in rows {
        let leaf = leaf(role, more);
        let (arrives, met) = followed(&joints(""), &leaf, &[], &values);
        assert!(!met.is_empty(), "{leaf} says it all");
        assert!(close(&arrives, &means), "{leaf}: {arrives:?} {met:#?}");
    }
}

#[test]
fn a_dial_s_range_runs_when_it_is_the_robot_s_and_else_is_written_as_scale_and_offset() {
    let dial = r#"{"dial": {"kind": "value", "command": "set", "safe": "hold",
                            "limits": {"value": [0, 100]}}}"#;
    let turn = |range: Json| json!({"role": "x/value", "dim": 1, "range": range});
    let (same, met) = followed(dial, &turn(json!([0, 100])), &[], &[25.0]);
    assert!(close(&same, &[25.0]) && met.is_empty(), "{same:?} {met:?}");
    let (mapped, met) = followed(dial, &turn(json!([-1, 1])), &[], &[0.5]);
    assert!(close(&mapped, &[75.0]), "{mapped:?}");
    assert!(
        met[0].contains("scale=50.0, offset=50.0") || met[0].contains("offset=50.0, scale=50.0"),
        "{met:?}"
    );
}

#[test]
fn a_scale_list_that_gives_each_joint_its_own_size_is_said_in_the_robot_s_unit() {
    let own = leaf(
        "action/joint_pos",
        json!({"unit": 1, "axis_scale": [7.16, 14.3]}),
    );
    for (units, said) in [
        ("", "7.16 rad of a, 14.3 rad of b"),
        (
            r#", "units": {"pos": "deg"}"#,
            "410.2 deg of a, 819.3 deg of b",
        ),
    ] {
        let (_, lines) = run(&joints(units), &spec(&own, &[]), &[1.0, 1.0]).unwrap();
        let line = lines.iter().find(|line| line.contains(said));
        let line = line.unwrap_or_else(|| panic!("{said}: {lines:#?}"));
        assert!(
            line.contains("scale list [7.16, 14.3]") && line.contains("nothing checks"),
            "{line}"
        );
    }
}

#[test]
fn finger_joints_read_as_a_gripper_have_a_way_through_and_a_polarity_is_not_ignored() {
    let robot = r#"{"left/gripper/fingers": {"kind": "joints", "names": ["l", "r"],
            "fields": ["pos"], "prismatic": true},
        "gripper": {"kind": "gripper", "command": "position", "safe": "hold"}}"#;
    let part = json!({"role": "proprio/gripper", "part": "left/gripper/fingers"});
    let (read, met) = followed(robot, &part, &[], &[0.04, 0.02]);
    assert!(close(&read, &[0.04, 0.02]), "{read:?} {met:#?}");
    let mut closes = part.clone();
    for (key, value) in [
        ("polarity", json!("close")),
        ("unit", json!(1)),
        ("labels", json!(["l", "r"])),
    ] {
        closes[key] = value;
    }
    let why = run(robot, &spec(&closes, &[]), &[0.0, 0.0]).unwrap_err();
    assert!(why.contains("does not say which way it opens"), "{why}");
}
