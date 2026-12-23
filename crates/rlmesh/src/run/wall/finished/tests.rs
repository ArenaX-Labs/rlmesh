use rlmesh_adapters::v1::{Actuator, ConcatPart, ModelSpec, SpaceView};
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
    let said = unproven(&arm, &robot, &contract, Some(&spec), |_, _| true, 8, 10.0);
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
            json!({"unit": 1, "scale": 57.29577951308232, "offset": 5.0}),
            vec![0.02, 0.0],
            vec![0.02 + 5.0 * DEG, 5.0 * DEG],
            1,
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
            json!({"unit": 1, "scale": 0.25, "axis_offset": list(0.1, 0.8)}),
            vec![1.0, 1.0],
            vec![0.35, 1.05],
            0,
        ),
        (
            joint,
            json!({"unit": DEG, "scale": 0.5, "offset": 30.0}),
            vec![90.0, 0.0],
            vec![75.0 * DEG, 30.0 * DEG],
            1,
        ),
        (
            joint,
            json!({"unit": 1, "axis_scale": list(7.16, 0.5)}),
            vec![0.02, 0.02],
            vec![7.16 * 0.02 * DEG, 0.01 * DEG],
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
            vec![PI as f32, 0.0],
            vec![180.0, 0.0],
            0,
        ),
        (
            reads,
            json!({"unit": 1, "scale": 0.05}),
            vec![1.0, 2.0],
            vec![0.05, 0.1],
            0,
        ),
        (
            reads,
            json!({"unit": DEG, "scale": 0.5, "offset": 1.0}),
            vec![PI as f32, 0.0],
            vec![91.0, 1.0],
            1,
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
            grip,
            json!({"polarity": "open", "binary": true, "range": [0, 0.08], "threshold": 0.04}),
            vec![0.01],
            vec![0.0],
            1,
        ),
        (
            grip,
            json!({"polarity": "open", "binary": true, "range": [0, 0.08], "threshold": 0.5}),
            vec![0.05],
            vec![1.0],
            1,
        ),
        (
            grip,
            json!({"polarity": "open", "binary": true, "range": [-1, 1], "threshold": 0.5}),
            vec![0.2],
            vec![0.0],
            1,
        ),
        (
            grip,
            json!({"polarity": "open", "binary": true, "range": [0, 1], "threshold": 0.7}),
            vec![0.6],
            vec![0.0],
            0,
        ),
        (
            grip,
            json!({"polarity": "open", "binary": true, "range": [-1, 1], "scale": 0.5, "offset": 0.5}),
            vec![0.2],
            vec![1.0],
            1,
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

/// What a run says of a leaf on a robot, the lines about the model's own numbers.
fn pictured(robot: &str, leaf: &Json, allow: &[&str]) -> String {
    let allow: Vec<String> = allow.iter().map(|a| (*a).to_string()).collect();
    let width = leaf["dim"].as_u64().unwrap_or(2) as usize;
    let (_, lines) = run(robot, &spec(leaf, &allow), &vec![0.0; width]).unwrap();
    let ours = lines.into_iter().filter(|line| {
        ["from the model", "maps nothing", "rotation is sent"]
            .iter()
            .any(|w| line.contains(w))
    });
    ours.collect::<Vec<_>>().join("\n")
}

#[test]
fn what_the_model_s_own_numbers_come_to_is_said_in_words_to_picture() {
    let joint = "action/joint_pos";
    let robot = joints(r#", "units": {"pos": "deg"}"#);
    let rows = [
        (json!({"unit": 1}), &[][..], ""),
        (
            json!({"unit": 1, "scale": 0.5}),
            &[],
            "arm:arm (joints, position): 1.0 from the model is 0.5 rad (28.6 degrees).",
        ),
        (
            json!({"unit": DEG}),
            &[CONVERT_UNITS],
            "arm:arm (joints, position): 1.0 from the model is 0.01745 rad (1 degrees).",
        ),
        (
            json!({"unit": 1, "axis_scale": [0.25, -0.5], "offset": 0.1}),
            &[],
            "arm:arm (joints, position): 1.0 from the model is 0.35 rad (20.1 degrees) of a, \
             -0.4 rad (-22.9 degrees) of b, and 0 from it is 0.1 rad (5.7 degrees).",
        ),
        (
            json!({"unit": 1, "range": [-1, 1]}),
            &[],
            "arm:arm (joints, position): its range (-1.0, 1.0) maps nothing, because its unit \
             already says what its values are.",
        ),
    ];
    for (more, allow, said) in rows {
        let leaf = leaf(joint, more);
        assert_eq!(pictured(&robot, &leaf, allow), said, "{leaf}");
    }
    let grips = [
        (json!({"range": [0, 1]}), ""),
        (
            json!({"range": [0, 0.08]}),
            "closed at 0 from the model and open at 0.08.",
        ),
        (
            json!({"binary": true, "threshold": 0.04}),
            "opens above 0.04 from the model",
        ),
        (
            json!({"binary": true, "range": [-1, 1]}),
            "opens above 0 from the model",
        ),
    ];
    for (more, said) in grips {
        let mut leaf = leaf("action/gripper", more);
        leaf["polarity"] = json!("open");
        let got = pictured(&robot, &leaf, &[]);
        assert!(
            got.contains(said) && got.is_empty() == said.is_empty(),
            "{leaf}: {got}"
        );
    }
}

#[test]
fn a_position_no_robot_is_told_at_once_and_a_conversion_stated_twice_are_refused() {
    let robot = joints("");
    let refused = |more: Json| {
        let leaf = leaf("action/joint_pos", more);
        run(&robot, &spec(&leaf, &[CONVERT_UNITS.into()]), &[0.0, 0.0]).unwrap_err()
    };
    let far = refused(json!({"unit": 6.4}));
    assert!(
        far.contains("1.0 from the model is 6.4 rad (366.7 degrees)"),
        "{far}"
    );
    let turns = leaf("action/joint_pos", json!({"unit": 2.0 * PI}));
    run(&robot, &spec(&turns, &[CONVERT_UNITS.into()]), &[0.0, 0.0]).expect("a model in turns");
    let copied = refused(json!({"unit": 1, "axis_scale": [57.3, 28.65], "offset": 5.0}));
    assert!(
        copied.contains("unit=0.0174533, offset=5.0, scale=[57.3, 28.65])")
            || copied.contains("unit=0.0174533, scale=[57.3, 28.65], offset=5.0)"),
        "{copied}"
    );
    for more in [
        json!({"unit": DEG, "scale": DEG}),
        json!({"unit": DEG, "axis_scale": [DEG, -DEG]}),
        json!({"unit": 0.25, "scale": 0.25, "offset": 0.1}),
    ] {
        let twice = refused(more);
        assert!(twice.contains("convert twice"), "{twice}");
    }
    let fast = r#"{"arm": {"kind": "joints", "names": ["a", "b"], "command": "velocity",
                           "safe": "stop"}}"#;
    let turning = json!({"role": "action/joint_vel", "dim": 2, "labels": ["a", "b"], "unit": 1,
                         "scale": 20.0});
    let (told, _) = run(fast, &spec(&turning, &[]), &[0.5, 0.0]).expect("no bound on a speed");
    assert!(close(&told, &[10.0, 0.0]), "{told:?}");
}

const ENCODINGS: [&str; 6] = [
    "quat_xyzw",
    "quat_wxyz",
    "axis_angle",
    "rot6d",
    "rot6d_rowmajor",
    "euler_xyz",
];

/// A spec that reads a pose or commands one, its rotation in `own` with `more` keys.
fn turned(own: &str, more: &Json, commands: bool) -> Json {
    let role = if commands {
        "action/eef"
    } else {
        "proprio/eef"
    };
    let place = json!({"role": format!("{role}_pos"), "dim": 3, "unit": 1, "frame": "robot_base",
                       "labels": ["x", "y", "z"]});
    let place = if commands {
        place
    } else {
        without(place, "dim")
    };
    let mut turn = json!({"role": format!("{role}_rot"), "encoding": own, "frame": "robot_base"});
    if commands {
        let width = convert_rotation(&[0.0; 3], "axis_angle", own)
            .unwrap()
            .len();
        turn["dim"] = json!(width);
    }
    if ["axis_angle", "euler_xyz"].contains(&own) {
        turn["unit"] = json!(1);
    }
    let more = more.as_object().unwrap().clone();
    turn.as_object_mut().unwrap().extend(more);
    match commands {
        true => json!({"input": {}, "output": {"components": [place, turn]}}),
        false => json!({"input": {"s": {"type": "state", "components": [turn]}},
                        "output": {"components": [
                            {"role": "action/gripper", "dim": 1, "polarity": "open",
                             "range": [0, 1]}]}}),
    }
}

fn without(mut leaf: Json, key: &str) -> Json {
    leaf.as_object_mut().unwrap().remove(key);
    leaf
}

fn pose(its: &str) -> String {
    format!(
        r#"{{"arm/tcp": {{"kind": "pose", "frame": "robot_base", "child": "tool0",
                         "rotation": "{its}", "command": "absolute", "safe": "hold"}},
            "gripper": {{"kind": "gripper", "command": "position", "safe": "hold"}}}}"#
    )
}

/// How far apart two rotations of an encoding are, as quaternions.
fn apart(a: &[f64], b: &[f64], encoding: &str) -> f64 {
    let quat = |v: &[f64]| convert_rotation(v, encoding, "quat_wxyz").unwrap();
    let (a, b) = (quat(a), quat(b));
    let off = |sign: f64| {
        let each = a.iter().zip(&b).map(|(x, y)| (sign * x - y).abs());
        each.fold(0.0, f64::max)
    };
    off(1.0).min(off(-1.0))
}

#[test]
fn every_rotation_encoding_runs_against_every_other_read_and_commanded() {
    let turn = [0.3, -0.5, 1.1];
    let floats = |v: &[f64]| v.iter().map(|v| *v as f32).collect::<Vec<_>>();
    for own in ENCODINGS {
        for its in ENCODINGS {
            let as_own = convert_rotation(&turn, "axis_angle", own).unwrap();
            let as_its = convert_rotation(&turn, "axis_angle", its).unwrap();
            let sent = floats(&[&[0.4, 0.1, 0.3][..], &as_own].concat());
            let (told, _) = run(&pose(its), &turned(own, &json!({}), true), &sent)
                .unwrap_or_else(|why| panic!("{own} to {its}: {why}"));
            assert!(
                apart(&told[3..], &as_its, its) < 1e-5,
                "{own} to {its}: {told:?}"
            );
            let read = run(
                &pose(its),
                &turned(own, &json!({}), false),
                &floats(&as_its),
            );
            let (read, _) = read.unwrap_or_else(|why| panic!("{its} read as {own}: {why}"));
            assert!(
                apart(&read, &as_own, own) < 1e-5,
                "{its} read as {own}: {read:?}"
            );
        }
    }
}

#[test]
fn a_fixed_turn_one_axis_and_a_scaled_reading_of_a_rotation_run_and_a_scaled_command_does_not() {
    let fixed = json!({"post_rotate": {"encoding": "axis_angle", "value": [0, 0, 1.0]}});
    for (own, its) in [
        ("quat_wxyz", "quat_wxyz"),
        ("rot6d", "quat_xyzw"),
        ("axis_angle", "rot6d"),
    ] {
        let sent = convert_rotation(&[0.0, 0.0, 0.5], "axis_angle", its).unwrap();
        let sent: Vec<f32> = sent.iter().map(|v| *v as f32).collect();
        let (read, _) = run(&pose(its), &turned(own, &fixed, false), &sent).unwrap();
        let means = convert_rotation(&[0.0, 0.0, 1.5], "axis_angle", own).unwrap();
        assert!(apart(&read, &means, own) < 1e-5, "{own}: {read:?}");
    }
    let half = [0.0, 0.0, 0.5_f64.sqrt() as f32, 0.5_f64.sqrt() as f32];
    let degrees = json!({"scale": 57.29577951308232});
    let (read, _) = run(
        &pose("quat_xyzw"),
        &turned("axis_angle", &degrees, false),
        &half,
    )
    .unwrap();
    assert!((read[2] - 90.0).abs() < 1e-3, "{read:?}");
    let yaw = json!({"index": 2});
    let (read, _) = run(&pose("quat_xyzw"), &turned("euler_xyz", &yaw, false), &half).unwrap();
    assert!(close(&read, &[PI / 2.0]), "{read:?}");
    let why = run(
        &pose("quat_xyzw"),
        &turned("axis_angle", &json!({"scale": 0.5}), true),
        &[0.0; 6],
    );
    let why = why.unwrap_err();
    assert!(why.contains("converted only from radians"), "{why}");
}

/// The plan of `spec` on `robot`, with `err` planted in it, and whether the check finds it.
fn found(robot: &str, spec: &Json, err: impl Fn(&mut ResolvedAdapter)) -> bool {
    let arm = ParticipantId::new("arm").unwrap();
    let spec: ModelSpec = serde_json::from_value(spec.clone()).unwrap();
    let (parts, contract) = agree(&arm, &parts(robot), Some(&spec)).unwrap();
    let env = &contract.contract;
    let mut plan = rlmesh_adapters::v1::resolve(
        &crate::lockstep::map::contract_tags(env).unwrap(),
        &SpaceView::from(env.observation_space.as_ref().unwrap()),
        &SpaceView::from(env.action_space.as_ref().unwrap()),
        &spec,
        true,
    )
    .unwrap();
    assert!(
        !super::super::agree::astray(&spec, &contract, &parts, &plan),
        "true as it is"
    );
    err(&mut plan);
    super::super::agree::astray(&spec, &contract, &parts, &plan)
}

#[test]
fn a_mistake_planted_anywhere_in_the_finished_conversion_is_found() {
    let joint = spec(
        &leaf("action/joint_pos", json!({"unit": 1, "scale": 0.5})),
        &[],
    );
    let grip = |more: Json| {
        let mut leaf = leaf("action/gripper", more);
        leaf["polarity"] = json!("open");
        spec(&leaf, &[])
    };
    let ranged = grip(json!({"range": [0, 0.08]}));
    let split = grip(json!({"binary": true, "threshold": 0.04}));
    type Plant = fn(&mut ActionSegment);
    let plants: Vec<(&str, String, Json, Plant)> = vec![
        ("size", joints(""), joint.clone(), |s| {
            s.model_scale = Some(0.505)
        }),
        ("sign", joints(""), joint.clone(), |s| s.model_invert = true),
        ("zero", joints(""), joint.clone(), |s| {
            s.model_offset = Some(0.001)
        }),
        ("order", joints(""), joint.clone(), |s| {
            s.scatter = Some(vec![1, 0])
        }),
        ("one element", joints(""), joint.clone(), |s| {
            s.axis_scale = Some(vec![1.0, 1.001]);
        }),
        ("a clamp", joints(""), joint, |s| s.clip = Some((-3.0, 3.0))),
        ("the way it opens", joints(""), ranged.clone(), |s| {
            s.model_invert = true
        }),
        ("an end", joints(""), ranged, |s| {
            s.src_range = Some((0.0, 0.081))
        }),
        ("the split", joints(""), split.clone(), |s| {
            s.model_threshold = Some(0.045)
        }),
        ("the split's way", joints(""), split, |s| {
            s.binary_levels = (1.0, 0.0)
        }),
        (
            "the encoding",
            pose("axis_angle"),
            turned("axis_angle", &json!({}), true),
            |s| {
                s.src_encoding = s
                    .src_encoding
                    .and(rlmesh_session::spec::Rotation::from_name("euler_xyz"));
            },
        ),
        (
            "a quaternion's order",
            pose("quat_xyzw"),
            turned("quat_wxyz", &json!({}), true),
            |s| {
                s.src_encoding = s.dst_encoding;
            },
        ),
    ];
    for (what, robot, spec, plant) in plants {
        let planted = found(&robot, &spec, |plan| {
            plan.action_plan.segments.iter_mut().for_each(plant);
        });
        assert!(planted, "{what} is not found");
    }
}

#[test]
fn a_base_and_a_wrench_have_an_order_a_spec_can_name_and_is_told() {
    let robot = r#"{"base/twist": {"kind": "velocity", "frame": "robot_base",
                                   "command": "velocity", "safe": "stop"},
                    "wrist/ft": {"kind": "wrench", "frame": "tool", "command": "wrench",
                                 "safe": "stop"}}"#;
    let drive = |labels: Json| {
        json!({"input": {}, "output": {"components": [
            {"role": "x/velocity", "dim": 3, "unit": 1, "frame": "robot_base", "labels": labels}]}})
    };
    let sent = [0.9, 0.1, 0.0];
    let (told, said) = run(robot, &drive(json!(["wz", "vx", "vy"])), &sent).unwrap();
    assert!(close(&told, &[0.1, 0.0, 0.9]), "{told:?}");
    assert!(
        !said.iter().any(|line| line.contains("in that order")),
        "{said:#?}"
    );
    let (told, said) = run(robot, &drive(Json::Null), &sent).unwrap();
    assert!(close(&told, &[0.9, 0.1, 0.0]), "{told:?}");
    assert!(
        said.iter()
            .any(|line| line.contains("its numbers are vx, vy, wz, in that order")),
        "{said:#?}"
    );
    let why = run(robot, &drive(json!(["yaw", "vx", "vy"])), &sent).unwrap_err();
    assert!(
        why.contains("\"yaw\", and the part's values are vx, vy, wz"),
        "{why}"
    );
    let wrench = json!({"input": {}, "output": {"components": [
        {"role": "x/wrench", "dim": 6, "unit": 1, "frame": "tool",
         "labels": ["tx", "ty", "tz", "fx", "fy", "fz"]}]}});
    let (told, _) = run(robot, &wrench, &[0.1, 0.2, 0.3, 10.0, 20.0, 30.0]).unwrap();
    assert!(close(&told, &[10.0, 20.0, 30.0, 0.1, 0.2, 0.3]), "{told:?}");
}

#[test]
fn what_a_spec_states_and_the_part_does_not_is_refused_and_not_dropped() {
    let robot = r#"{"right_arm": {"kind": "joints", "names": ["a"], "command": "position",
                                  "safe": "stop"},
                    "dial": {"kind": "value", "unit": "deg", "command": "set", "safe": "hold"},
                    "fan": {"kind": "acme/fan", "fields": {"v": ["float32", [2]]},
                            "command": "go", "safe": "stop"}}"#;
    let arm = json!({"role": "action/joint_pos", "dim": 1, "unit": 1, "labels": ["a"]});
    let dial = json!({"role": "x/value", "dim": 1});
    let fan = json!({"role": "x/acme_fan", "dim": 2});
    for (leaf, key, value, said) in [
        (&arm, "part", json!("left_arm"), "it is taken by right_arm"),
        (&arm, "frame", json!("tool"), "the joints part states none"),
        (&dial, "unit", json!(1), "the part gives deg (0.01745)"),
        (&dial, "labels", json!(["knob"]), "leave them out"),
        (&fan, "unit", json!(0.01), "the acme/fan part has none"),
        (&fan, "labels", json!(["b", "a"]), "leave them out"),
    ] {
        let spec = |leaf: &Json| json!({"input": {}, "output": {"components": [leaf]}});
        let width = leaf["dim"].as_u64().unwrap() as usize;
        run(robot, &spec(leaf), &vec![0.0; width]).unwrap_or_else(|why| panic!("{leaf}: {why}"));
        let mut stated = leaf.clone();
        stated[key] = value;
        let why = run(robot, &spec(&stated), &vec![0.0; width]).unwrap_err();
        assert!(why.contains(said), "{stated}: {why}");
    }
    let mut same = dial;
    same["unit"] = json!(DEG);
    let spec = json!({"input": {}, "output": {"components": [same]}});
    let (told, _) = run(robot, &spec, &[30.0]).unwrap();
    assert!(close(&told, &[30.0]), "{told:?}");
}

/// What proves a field on a robot.
enum Proof {
    /// Refused by name when the robot does not mean the same, or states no such thing.
    Refused(&'static str),
    /// Said before the lease, in words that hold these.
    Said(&'static str),
    /// Put through the finished conversion, and obeyed.
    Tried(&'static [f64]),
    /// It describes an env or the shape of the model's own input: a robot has nothing to compare.
    Own,
}

macro_rules! fields {
    ($of:ident { $($field:ident),* $(,)? }) => {{
        let $of { $($field: _),* } = $of::default();
        [$(concat!(stringify!($of), ".", stringify!($field))),*].to_vec()
    }};
}

#[test]
fn every_field_a_spec_can_state_is_refused_said_or_obeyed_when_it_is_another() {
    use Proof::{Own, Refused, Said, Tried};
    let robot = r#"{"right_arm": {"kind": "joints", "names": ["a", "b"], "fields": ["pos"],
                                  "command": "position", "safe": "stop"},
                    "gripper": {"kind": "gripper", "command": "position", "safe": "hold"},
                    "tcp": {"kind": "pose", "frame": "robot_base", "child": "tool0",
                            "rotation": "quat_xyzw"}}"#;
    let arm = json!({"role": "action/joint_pos", "dim": 2, "labels": ["a", "b"], "unit": 1});
    let grip = json!({"role": "action/gripper", "dim": 1, "polarity": "open", "binary": true,
                      "range": [0, 1]});
    let reads = json!({"role": "proprio/joint_pos", "labels": ["a", "b"], "unit": 1});
    let opens = json!({"role": "proprio/gripper", "polarity": "open", "range": [0, 1]});
    let turn = json!({"role": "proprio/eef_rot", "encoding": "euler_xyz", "unit": 1,
                      "frame": "robot_base"});
    let table: Vec<(&str, &Json, Json, Proof)> = vec![
        (
            "Actuator.role",
            &arm,
            json!("action/joint_vel"),
            Refused("action/joint_vel"),
        ),
        ("Actuator.dim", &grip, json!(2), Refused("dim")),
        (
            "Actuator.encoding",
            &arm,
            json!("axis_angle"),
            Refused("encoding"),
        ),
        ("Actuator.range", &arm, json!([-1, 1]), Said("maps nothing")),
        (
            "Actuator.range",
            &grip,
            json!([-1, 1]),
            Said("opens above 0 "),
        ),
        (
            "Actuator.binary",
            &arm,
            json!(true),
            Refused("only a gripper"),
        ),
        ("Actuator.binary", &grip, json!(false), Tried(&[0.25])),
        (
            "Actuator.scale",
            &arm,
            json!(0.5),
            Said("is 0.5 rad (28.6 degrees)"),
        ),
        ("Actuator.scale", &grip, json!(2), Refused("change nothing")),
        (
            "Actuator.axis_scale",
            &arm,
            json!([1, -1]),
            Said("-1 rad (-57.3 degrees) of b"),
        ),
        (
            "Actuator.offset",
            &arm,
            json!(0.5),
            Said("0 from it is 0.5 rad"),
        ),
        (
            "Actuator.axis_offset",
            &arm,
            json!([0, 0.5]),
            Said("0.5 rad (28.6 degrees) of b"),
        ),
        ("Actuator.invert", &arm, json!(true), Said("is -1 rad")),
        ("Actuator.threshold", &arm, json!(0.5), Refused("threshold")),
        (
            "Actuator.threshold",
            &grip,
            json!(0.2),
            Said("opens above 0.2 "),
        ),
        ("Actuator.clip", &arm, json!(true), Refused("clip")),
        ("Actuator.fill", &arm, json!(3), Own),
        ("Actuator.optional", &arm, json!(true), Own),
        (
            "Actuator.frame",
            &arm,
            json!("tool"),
            Refused("states none"),
        ),
        (
            "Actuator.reference",
            &arm,
            json!("target"),
            Refused("states none"),
        ),
        (
            "Actuator.part",
            &arm,
            json!("left_arm"),
            Refused("it is taken by right_arm"),
        ),
        (
            "Actuator.labels",
            &arm,
            json!(["b", "a"]),
            Tried(&[0.5, 0.25]),
        ),
        (
            "Actuator.labels",
            &arm,
            json!(["a", "c"]),
            Refused("labels"),
        ),
        (
            "Actuator.labels",
            &grip,
            json!(["width"]),
            Refused("order nothing"),
        ),
        (
            "Actuator.polarity",
            &arm,
            json!("open"),
            Refused("which way it opens"),
        ),
        (
            "Actuator.polarity",
            &grip,
            json!("close"),
            Refused(FLIP_GRIPPER),
        ),
        ("Actuator.unit", &arm, json!(DEG), Refused(CONVERT_UNITS)),
        ("Actuator.unit", &grip, json!(0.08), Refused("leave it out")),
        (
            "ConcatPart.role",
            &reads,
            json!("proprio/joint_vel"),
            Refused("proprio/joint_vel"),
        ),
        (
            "ConcatPart.source",
            &reads,
            json!("action"),
            Refused("source"),
        ),
        (
            "ConcatPart.encoding",
            &reads,
            json!("axis_angle"),
            Refused("encoding"),
        ),
        ("ConcatPart.dim", &turn, json!(2), Refused("select_state")),
        ("ConcatPart.index", &turn, json!(2), Tried(&[PI / 2.0])),
        ("ConcatPart.range", &reads, json!([-1, 1]), Own),
        ("ConcatPart.range", &opens, json!([-1, 1]), Tried(&[-0.5])),
        ("ConcatPart.optional", &reads, json!(true), Own),
        ("ConcatPart.fill", &reads, json!(3), Own),
        (
            "ConcatPart.post_rotate",
            &turn,
            json!({"encoding": "axis_angle", "value": [0, 0, 1.0]}),
            Tried(&[0.0, 0.0, PI / 2.0 + 1.0]),
        ),
        ("ConcatPart.scale", &reads, json!(2), Tried(&[0.5, 1.0])),
        (
            "ConcatPart.axis_scale",
            &reads,
            json!([1, 2]),
            Tried(&[0.25, 1.0]),
        ),
        ("ConcatPart.offset", &reads, json!(1), Tried(&[1.25, 1.5])),
        (
            "ConcatPart.axis_offset",
            &reads,
            json!([0, 1]),
            Tried(&[0.25, 1.5]),
        ),
        (
            "ConcatPart.frame",
            &turn,
            json!("tool"),
            Refused("nothing converts"),
        ),
        ("ConcatPart.provenance", &reads, json!("privileged"), Own),
        (
            "ConcatPart.part",
            &reads,
            json!("left_arm"),
            Refused("left_arm"),
        ),
        (
            "ConcatPart.labels",
            &reads,
            json!(["b", "a"]),
            Tried(&[0.5, 0.25]),
        ),
        (
            "ConcatPart.polarity",
            &opens,
            json!("close"),
            Refused(FLIP_GRIPPER),
        ),
        (
            "ConcatPart.unit",
            &reads,
            json!(DEG),
            Refused(CONVERT_UNITS),
        ),
    ];
    let every = [
        fields!(Actuator {
            role,
            dim,
            encoding,
            range,
            binary,
            scale,
            offset,
            axis_scale,
            axis_offset,
            invert,
            threshold,
            clip,
            fill,
            optional,
            frame,
            reference,
            part,
            labels,
            polarity,
            unit,
            drops_nonfinite,
            unknown,
        }),
        fields!(ConcatPart {
            role,
            source,
            encoding,
            dim,
            index,
            range,
            optional,
            fill,
            post_rotate,
            scale,
            offset,
            axis_scale,
            axis_offset,
            frame,
            provenance,
            part,
            labels,
            polarity,
            unit,
            unknown,
        }),
    ];
    for field in every.concat() {
        let envs = field.ends_with("unknown") || field.ends_with("drops_nonfinite");
        assert!(
            envs || table.iter().any(|(name, ..)| *name == field),
            "{field} has no proof"
        );
    }
    let half = 0.5_f32.sqrt();
    for (field, leaf, value, proof) in table {
        let values: &[f32] = match leaf["role"].as_str().unwrap() {
            "action/gripper" | "proprio/gripper" => &[0.25],
            "proprio/eef_rot" => &[0.0, 0.0, half, half],
            _ => &[0.25, 0.5],
        };
        let (_, before) = run(robot, &spec(leaf, &[]), values)
            .unwrap_or_else(|why| panic!("{field}: {leaf} is true: {why}"));
        let mut other = leaf.clone();
        other[field.split('.').nth(1).unwrap()] = value;
        if field.ends_with("fill") {
            other["optional"] = json!(true);
        }
        let ran = run(robot, &spec(&other, &[]), values);
        match (proof, ran) {
            (Refused(with), Err(why)) => assert!(why.contains(with), "{field}: {why}"),
            (Said(words), Ok((_, said))) => {
                let new = said.iter().filter(|line| !before.contains(line));
                let new: Vec<&String> = new.collect();
                assert!(
                    new.iter().any(|line| line.contains(words)),
                    "{field}: {new:#?}"
                );
            }
            (Tried(means), Ok((arrives, _))) => {
                assert!(close(&arrives, means), "{field}: {arrives:?}");
            }
            (Own, Ok(_)) => {}
            (_, ran) => panic!("{field}: {ran:?}"),
        }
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
