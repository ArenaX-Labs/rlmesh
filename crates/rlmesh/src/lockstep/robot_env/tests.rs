use super::*;
use rlmesh_session::wire::ParticipantId;

fn parts(robot_json: &str) -> Vec<PartSpec> {
    let map = crate::lockstep::session::lockstep_robot_map(robot_json).unwrap();
    rlmesh_session::spec::normalise(
        &ParticipantId::new("sim").unwrap(),
        rlmesh_session::wire::version::SPEC_VERSION,
        &map,
    )
    .unwrap()
}

fn contract(robot_json: &str) -> Result<RobotContract, GymError> {
    RobotContract::from_parts("sim", &parts(robot_json), None, None)
}

#[test]
fn a_body_part_is_the_path_without_its_kind_tail() {
    for (path, tail, part) in [
        ("arm", "arm", None),
        ("left/arm/arm", "arm", Some("left_arm")),
        ("servos", "arm", Some("servos")),
        ("farm", "arm", Some("farm")),
        ("left/gripper", "gripper", Some("left")),
        ("scene/cam", "scene/cam", None),
        ("tool/tcp", "", Some("tool_tcp")),
    ] {
        assert_eq!(body_part(path, tail).as_deref(), part, "{path} - {tail}");
    }
}

#[test]
fn a_command_a_float_vector_cannot_carry_is_refused_by_part() {
    let err = contract(
        r#"{"led": {"kind": "switch", "command": "set", "safe": "stop"},
            "arm": {"kind": "joints", "count": 2, "command": "position", "safe": "hold"}}"#,
    )
    .unwrap_err()
    .to_string();
    for named in ["led", "switch", "set", "bool", "float command"] {
        assert!(err.contains(named), "{named}: {err}");
    }
}

#[test]
fn a_float_command_with_no_role_takes_an_escape_role_by_kind() {
    let robot = contract(
        r#"{"arm": {"kind": "joints", "names": ["a", "b"], "command": "torque",
                    "safe": "stop"},
            "dial": {"kind": "value", "command": "set", "safe": "stop"},
            "base/servo": {"kind": "acme/servo", "fields": {"v": ["float64", [3]]},
                           "command": "go", "safe": "stop"}}"#,
    )
    .unwrap();
    assert_eq!(robot.dtype, DType::F64);
    let tags = crate::lockstep::map::contract_tags(&robot.contract).unwrap();
    let roles: Vec<(Option<&str>, u32, Option<&str>)> = tags
        .action
        .components
        .iter()
        .map(|c| (c.role.as_deref(), c.dim, c.part.as_deref()))
        .collect();
    assert_eq!(
        roles,
        [
            (Some(roles::JOINT_TORQUE), 2, None),
            (Some("x/value"), 1, None),
            (Some("x/acme_servo"), 3, None),
        ]
    );
}

#[test]
fn an_action_vector_splits_into_each_parts_typed_fields() {
    let robot = contract(
        r#"{"arm/tcp": {"kind": "pose", "frame": "robot_base", "child": "tool0",
                        "command": "delta", "safe": "stop"},
            "base/servo": {"kind": "acme/servo", "fields": {"v": ["float64", [2]]},
                           "command": "go", "safe": "stop"}}"#,
    )
    .unwrap();
    assert_eq!(robot.dtype, DType::F64);
    let vector: Vec<u8> = (1..=8).flat_map(|i| f64::from(i).to_le_bytes()).collect();
    let floats = |tensor: &Tensor| -> Vec<f64> {
        match tensor.dtype {
            DType::F64 => tensor
                .data
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b))
                .collect(),
            _ => tensor
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f64::from(f32::from_le_bytes(*b)))
                .collect(),
        }
    };
    let actions = robot.actions(&vector).unwrap();
    let [(tcp, Value::Dict(pose)), (servo, Value::Tensor(v))] = actions.as_slice() else {
        panic!("{actions:?}");
    };
    assert_eq!((tcp.as_str(), servo.as_str()), ("arm.tcp", "base.servo"));
    let pose: Vec<(&str, DType, Vec<f64>)> = pose
        .iter()
        .map(|(name, t)| (name.as_str(), t.dtype, floats(t)))
        .collect();
    assert_eq!(
        pose,
        [
            ("pos", DType::F32, vec![1.0, 2.0, 3.0]),
            ("rot", DType::F32, vec![4.0, 5.0, 6.0]),
        ]
    );
    assert_eq!((v.dtype, floats(v)), (DType::F64, vec![7.0, 8.0]));
    let tags = crate::lockstep::map::contract_tags(&robot.contract).unwrap();
    let components: Vec<_> = tags
        .action
        .components
        .iter()
        .map(|c| (c.role.as_deref(), c.dim, c.part.as_deref()))
        .collect();
    assert_eq!(
        components,
        [
            (Some("action/delta_eef_pos"), 3, None),
            (Some("action/delta_eef_rot"), 3, None),
            (Some("x/acme_servo"), 2, None),
        ]
    );
}

#[test]
fn an_action_names_its_body_part_only_to_tell_two_parts_apart() {
    let parts = |robot: &str| -> Vec<Option<String>> {
        let robot = contract(robot).unwrap();
        let tags = crate::lockstep::map::contract_tags(&robot.contract).unwrap();
        tags.action
            .components
            .iter()
            .map(|c| c.part.clone())
            .collect()
    };
    let joints = r#"{"kind": "joints", "count": 2, "command": "position", "safe": "hold"}"#;
    assert_eq!(parts(&format!(r#"{{"servos": {joints}}}"#)), [None]);
    assert_eq!(
        parts(&format!(
            r#"{{"left/arm": {joints}, "right/arm": {joints}}}"#
        )),
        [Some("left".to_string()), Some("right".to_string())]
    );
}

fn tags_of(robot_json: &str) -> EnvTags {
    let parts = parts(robot_json);
    let entries: Vec<String> = parts.iter().map(|p| dotted(p.path.as_str())).collect();
    let observed: Vec<(&str, &PartSpec)> = entries.iter().map(String::as_str).zip(&parts).collect();
    robot_tags(&observed, &[], &[]).expect("tags")
}

fn leaf<'t>(tags: &'t EnvTags, entry: &str, field: Option<&str>) -> Option<&'t ObsLeaf> {
    let ObsNode::Dict(entries) = &tags.observation else {
        panic!("a dict of entries");
    };
    match (entries.get(entry)?, field) {
        (ObsNode::Leaf(leaf), None) => Some(leaf),
        (ObsNode::Dict(fields), Some(field)) => match fields.get(field)? {
            ObsNode::Leaf(leaf) => Some(leaf),
            _ => None,
        },
        _ => None,
    }
}

/// `(role, part, frame, encoding, provenance)` of a leaf.
fn identity(
    leaf: &ObsLeaf,
) -> (
    String,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
) {
    match leaf {
        ObsLeaf::Image(t) => (t.role.clone(), t.part.clone(), None, None, None),
        ObsLeaf::Text(t) => (t.role.clone(), None, None, None, None),
        ObsLeaf::State(t) => (
            t.role.clone(),
            t.part.clone(),
            t.frame.as_ref().map(|f| f.to_string()),
            t.encoding.as_ref().map(|e| e.wire_names().join("|")),
            t.provenance.as_ref().map(|p| p.to_string()),
        ),
        other => panic!("{other:?}"),
    }
}

fn sample(kind: &str, fields: &[&str]) -> Json {
    match kind {
        "camera" => json!({"kind": "camera", "width": 4, "height": 3, "hz": 30}),
        "text" => json!({"kind": "text"}),
        "joints" => json!({"kind": "joints", "names": ["a", "b"],
                           "fields": ["pos", "vel", "effort"], "hz": 100}),
        "gripper" => json!({"kind": "gripper", "hz": 100}),
        "wrench" => json!({"kind": "wrench", "frame": "tool", "hz": 100}),
        "pose" => json!({"kind": "pose", "frame": "robot_base", "child": "tool0",
                         "rotation": "quat_wxyz", "hz": 100}),
        "imu" => {
            let mut imu =
                json!({"kind": "imu", "frame": "robot_base", "fields": fields, "hz": 100});
            if fields.contains(&"orientation") {
                imu["rotation"] = json!("quat_wxyz");
            }
            imu
        }
        "velocity" => {
            json!({"kind": "velocity", "frame": "robot_base", "dof": "spatial", "hz": 100})
        }
        other => panic!("the table has a row for kind {other}: give it a sample here"),
    }
}

fn sample_path(at: At, body: &str) -> String {
    match at {
        At::Any(tail) | At::Tail(tail) => format!("{body}/{tail}"),
        At::Exact(path) => path.to_string(),
    }
}

#[test]
fn every_observed_row_gives_its_role_on_its_body_part() {
    for row in roles::OBSERVED {
        let path = sample_path(row.at, "left/arm");
        let robot = json!({ path.clone(): sample(row.kind, row.fields) }).to_string();
        let part = &parts(&robot)[0];
        let tags = tags_of(&robot);
        let field = match (row.fields, part.fields.len()) {
            ([field], n) if n > 1 => Some(*field),
            _ => None,
        };
        let leaf = leaf(&tags, &dotted(&path), field)
            .unwrap_or_else(|| panic!("{row:?}: no leaf in {tags:?}"));
        let body = match row.at {
            At::Exact(_) => None,
            _ => Some("left_arm".to_string()),
        };
        let frame = row
            .framed
            .then(|| part.frame.clone())
            .filter(|f| FRAMES.contains(&f.as_str()));
        let encoding = match row.rotation {
            roles::Rotation::None => None,
            roles::Rotation::Field => Some("quat_wxyz".to_string()),
            roles::Rotation::Named(name) => Some(name.to_string()),
        };
        assert_eq!(
            identity(leaf),
            (row.role.to_string(), body, frame, encoding, None),
            "{row:?}"
        );
        let kind = match leaf {
            ObsLeaf::Image(_) => roles::Leaf::Image,
            ObsLeaf::Text(_) => roles::Leaf::Text,
            _ => roles::Leaf::State,
        };
        assert_eq!(kind, row.leaf, "{row:?}");
        if let (true, ObsLeaf::State(state)) = (row.labels, leaf) {
            assert_eq!(
                state.labels.as_deref(),
                Some(&["a".to_string(), "b".to_string()][..])
            );
        }
    }
}

#[test]
fn every_commanded_row_gives_its_roles_on_its_body_part() {
    for row in roles::COMMANDED {
        let mut decl = match row.kind {
            "joints" => json!({"kind": "joints", "names": ["a", "b"], "hz": 100}),
            "gripper" => json!({"kind": "gripper", "hz": 100}),
            "pose" => json!({"kind": "pose", "frame": "robot_base", "child": "tool0", "hz": 100}),
            other => panic!("the table has a command row for kind {other}: give it a sample here"),
        };
        decl["command"] = json!(row.mode);
        decl["safe"] = json!("stop");
        let robot = |bodies: &[&str]| {
            let map: serde_json::Map<String, Json> = bodies
                .iter()
                .map(|body| (sample_path(row.at, body), decl.clone()))
                .collect();
            let robot = contract(&Json::Object(map).to_string()).unwrap();
            let tags = crate::lockstep::map::contract_tags(&robot.contract).unwrap();
            tags.action
                .components
                .iter()
                .map(|c| (c.role.clone().unwrap_or_default(), c.part.clone()))
                .collect::<Vec<_>>()
        };
        let alone: Vec<(String, Option<String>)> =
            row.roles.iter().map(|r| (r.to_string(), None)).collect();
        assert_eq!(robot(&["left/arm"]), alone, "{row:?}");
        let both: Vec<(String, Option<String>)> = ["left_arm", "right_arm"]
            .iter()
            .flat_map(|body| {
                row.roles
                    .iter()
                    .map(|r| (r.to_string(), Some(body.to_string())))
            })
            .collect();
        assert_eq!(robot(&["left/arm", "right/arm"]), both, "{row:?}");
    }
}

#[test]
fn a_row_needs_its_place_its_width_and_no_better_source() {
    let tags = tags_of(
        r#"{"base/twist": {"kind": "velocity", "frame": "robot_base", "hz": 50},
            "base/imu": {"kind": "imu", "frame": "robot_base", "hz": 100,
                         "fields": ["orientation", "gravity"], "rotation": "quat_wxyz"},
            "sim/scene/cam": {"kind": "camera", "width": 4, "height": 3, "hz": 30},
            "sim/arm": {"kind": "joints", "count": 2, "hz": 100},
            "left/gripper/fingers": {"kind": "joints", "count": 2, "fields": ["pos", "vel"],
                                     "hz": 100}}"#,
    );
    assert!(
        leaf(&tags, "base.twist", Some("angular")).is_none(),
        "planar: 1 wide"
    );
    let rot = leaf(&tags, "base.imu", Some("orientation")).map(identity);
    assert_eq!(
        rot.map(|r| (r.0, r.3)),
        Some(("proprio/base_rot".into(), Some("quat_wxyz".into())))
    );
    assert!(
        leaf(&tags, "base.imu", Some("gravity")).is_none(),
        "the orientation is published"
    );
    assert!(
        leaf(&tags, "sim.scene.cam", None).is_none(),
        "no privileged camera"
    );
    let joints = leaf(&tags, "sim.arm", Some("pos")).map(identity);
    assert_eq!(
        joints.map(|j| (j.0, j.4)),
        Some(("proprio/joint_pos".into(), Some("privileged".into())))
    );
    let fingers = leaf(&tags, "left.gripper.fingers", Some("pos")).map(identity);
    assert_eq!(
        fingers.map(|f| (f.0, f.1)),
        Some(("proprio/gripper".into(), Some("left".into())))
    );
    assert!(
        leaf(&tags, "left.gripper.fingers", Some("vel")).is_none(),
        "fingers, not an arm"
    );
}

#[test]
fn two_parts_giving_one_role_each_name_their_body_part_or_else_their_path() {
    let part = |tags: &EnvTags, entry: &str, field: &str| {
        leaf(tags, entry, Some(field)).and_then(|leaf| identity(leaf).1)
    };
    let alone = tags_of(
        r#"{"base/imu": {"kind": "imu", "frame": "base", "hz": 100, "fields": ["ang_vel"]}}"#,
    );
    assert_eq!(
        part(&alone, "base.imu", "ang_vel"),
        None,
        "one field: a leaf"
    );
    assert_eq!(
        leaf(&alone, "base.imu", None)
            .and_then(|l| identity(l).1)
            .as_deref(),
        Some("base")
    );
    let one_body = tags_of(
        r#"{"base/imu": {"kind": "imu", "frame": "base", "hz": 100, "fields": ["ang_vel", "lin_acc"]},
            "base/twist": {"kind": "velocity", "frame": "base", "dof": "spatial", "hz": 50}}"#,
    );
    assert_eq!(
        part(&one_body, "base.imu", "ang_vel").as_deref(),
        Some("base/imu")
    );
    assert_eq!(
        part(&one_body, "base.twist", "angular").as_deref(),
        Some("base/twist")
    );
    let joints = r#"{"kind": "joints", "count": 2, "hz": 100}"#;
    let two_arms = tags_of(&format!(
        r#"{{"left/arm/arm": {joints}, "right/arm/arm": {joints}}}"#
    ));
    assert_eq!(
        part(&two_arms, "left.arm.arm", "pos").as_deref(),
        Some("left_arm")
    );
    assert_eq!(
        part(&two_arms, "right.arm.arm", "pos").as_deref(),
        Some("right_arm")
    );
    let one_unnamed = tags_of(&format!(r#"{{"arm": {joints}, "left/arm/arm": {joints}}}"#));
    assert_eq!(part(&one_unnamed, "arm", "pos").as_deref(), Some("arm"));
    assert_eq!(
        part(&one_unnamed, "left.arm.arm", "pos").as_deref(),
        Some("left/arm/arm")
    );
    let apart = tags_of(&format!(r#"{{"arm": {joints}, "sim/arm": {joints}}}"#));
    assert_eq!(
        part(&apart, "arm", "pos"),
        None,
        "provenance tells them apart"
    );
}

#[test]
fn a_wrench_is_one_vector_of_force_then_torque() {
    let robot = contract(
        r#"{"wrist/ft": {"kind": "wrench", "frame": "tool", "hz": 100,
                         "range": {"force": [-50, 50], "torque": [-5, 5]}},
            "arm": {"kind": "joints", "count": 2, "command": "position", "safe": "hold"}}"#,
    )
    .unwrap();
    assert_eq!(
        robot.fused,
        [(
            "wrist.ft".to_string(),
            vec!["force".into(), "torque".into()]
        )]
    );
    let Some(SpaceKind::Dict(entries)) = &robot.contract.observation_space.as_ref().unwrap().spec
    else {
        panic!("a dict");
    };
    let wrench = &entries.spaces[0];
    assert_eq!(wrench.shape, [6]);
    let Some(SpaceKind::Box(BoxSpec {
        bounds: Some(BoxBounds::Elementwise(bounds)),
    })) = &wrench.spec
    else {
        panic!("{wrench:?}");
    };
    assert_eq!(bounds.low, [-50.0, -50.0, -50.0, -5.0, -5.0, -5.0]);
    let tensor = |values: &[f32]| Tensor {
        dtype: DType::F32,
        shape: vec![values.len() as u32],
        data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    };
    let observation = robot
        .observation(vec![
            (
                "wrist.ft".into(),
                Value::Dict(vec![
                    ("force".into(), tensor(&[1.0, 2.0, 3.0])),
                    ("torque".into(), tensor(&[4.0, 5.0, 6.0])),
                ]),
            ),
            (
                "arm".into(),
                Value::Dict(vec![("pos".into(), tensor(&[7.0, 8.0]))]),
            ),
        ])
        .unwrap();
    let SpaceValue::Dict(values) = observation else {
        panic!("a dict");
    };
    let Some(SpaceValue::Box(wrench)) = values.get("wrist.ft") else {
        panic!("{values:?}");
    };
    assert_eq!(wrench.shape(), [6]);
    assert_eq!(
        wrench.to_contiguous_bytes().as_ref(),
        tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).data
    );
    let tags = crate::lockstep::map::contract_tags(&robot.contract).unwrap();
    let leaf = leaf(&tags, "wrist.ft", None).map(identity);
    assert_eq!(
        leaf.map(|l| (l.0, l.2)),
        Some(("proprio/eef_wrench".into(), Some("tool".into())))
    );
}

fn resolve(robot: &RobotContract, spec: Json) -> crate::Result<crate::adapters::Adapter> {
    let tags = crate::lockstep::map::contract_tags(&robot.contract).expect("tags");
    let spec: crate::adapters::ModelSpec = serde_json::from_value(spec).expect("model spec");
    crate::adapters::resolve(
        &tags,
        &crate::spaces::SpaceSpec::from_wire(robot.contract.observation_space.clone().unwrap()),
        &crate::spaces::SpaceSpec::from_wire(robot.contract.action_space.clone().unwrap()),
        &spec,
        crate::adapters::ResolveOptions::default(),
    )
}

#[test]
fn a_model_that_names_no_part_is_refused_two_paths_and_part_picks_one() {
    let robot = contract(
        r#"{"base/imu": {"kind": "imu", "frame": "base", "hz": 100, "fields": ["ang_vel"]},
            "base/twist": {"kind": "velocity", "frame": "base", "dof": "spatial", "hz": 50},
            "dial": {"kind": "value", "command": "set", "safe": "stop"}}"#,
    )
    .unwrap();
    let spec = |part: Option<&str>| {
        let mut gyro = json!({"role": "proprio/base_ang_vel", "dim": 3});
        if let Some(part) = part {
            gyro["part"] = json!(part);
        }
        json!({"input": {"gyro": {"type": "state", "components": [gyro]}},
               "output": {"components": [{"role": "x/value", "dim": 1}]}})
    };
    let refused = resolve(&robot, spec(None))
        .err()
        .expect("refused")
        .to_string();
    for named in ["base/imu", "base/twist", "part="] {
        assert!(refused.contains(named), "{named}: {refused}");
    }
    for part in ["base/imu", "base/twist"] {
        resolve(&robot, spec(Some(part))).unwrap_or_else(|e| panic!("{part}: {e}"));
    }
}

#[test]
fn a_catalog_vla_spec_binds_cameras_pose_and_gripper_parts() {
    let robot = contract(
        r#"{"scene/cam": {"kind": "camera", "width": 8, "height": 6, "hz": 30},
            "wrist/cam": {"kind": "camera", "width": 8, "height": 6, "hz": 30},
            "tcp": {"kind": "pose", "frame": "robot_base", "child": "tool0", "hz": 100,
                    "command": "delta", "safe": "stop"},
            "gripper": {"kind": "gripper", "hz": 100, "command": "position", "safe": "hold"},
            "task": {"kind": "text"}}"#,
    )
    .unwrap();
    resolve(
        &robot,
        json!({
            "input": {
                "primary": {"type": "image", "role": "image/primary", "height": 4, "width": 4,
                            "fit": "stretch"},
                "wrist": {"type": "image", "role": "image/wrist", "height": 4, "width": 4,
                            "fit": "stretch"},
                "instruction": {"type": "text", "role": "text/instruction"},
                "state": {"type": "state", "components": [
                    {"dim": 3, "role": "proprio/eef_pos"},
                    {"encoding": "axis_angle", "role": "proprio/eef_rot"},
                    {"dim": 1, "role": "proprio/gripper"}]}
            },
            "output": {"components": [
                {"dim": 3, "role": "action/delta_eef_pos"},
                {"dim": 3, "encoding": "axis_angle", "role": "action/delta_eef_rot"},
                {"dim": 1, "role": "action/gripper"}]}
        }),
    )
    .unwrap();
}

const UR10E: &str = include_str!("../../../../rlmesh-protocol/tests/fixtures/robots/ur10e.json");

fn drives(robot_json: &str, roles: &[(&str, Option<&str>)]) -> Result<Vec<String>, String> {
    let output =
        |(role, part): &(&str, Option<&str>)| json!({"role": role, "dim": 1, "part": part});
    let components: Vec<Json> = roles.iter().map(output).collect();
    chosen(robot_json, Some(&spec(json!({"components": components}))))
}

fn spec(output: Json) -> ModelSpec {
    serde_json::from_value(json!({"input": {}, "output": output})).unwrap()
}

fn chosen(robot_json: &str, spec: Option<&ModelSpec>) -> Result<Vec<String>, String> {
    RobotContract::from_parts("ur10e", &parts(robot_json), spec, None)
        .map(|c| c.commands.into_iter().map(|c| c.entry).collect())
        .map_err(|e| e.to_string())
}

#[test]
fn a_model_drives_only_the_parts_its_output_roles_name() {
    let joints = ("action/joint_pos", None);
    let (pos, rot) = (
        ("action/delta_eef_pos", None),
        ("action/delta_eef_rot", None),
    );
    let gripper = ("action/gripper", None);
    assert_eq!(drives(UR10E, &[joints]).unwrap(), ["arm"]);
    assert_eq!(
        drives(UR10E, &[joints, gripper]).unwrap(),
        ["arm", "gripper"]
    );
    assert_eq!(drives(UR10E, &[pos, rot]).unwrap(), ["arm.tcp"]);
    assert_eq!(
        drives(UR10E, &[gripper, pos, rot]).unwrap(),
        ["arm.tcp", "gripper"]
    );
}

#[test]
fn a_model_that_cannot_drive_the_robot_is_refused_naming_its_parts_and_modes() {
    let one_group = drives(
        UR10E,
        &[("action/joint_pos", None), ("action/delta_eef_pos", None)],
    )
    .unwrap_err();
    let no_spec = chosen(UR10E, None).unwrap_err();
    for refused in [&one_group, &no_spec] {
        for named in [
            "arm (joints, position)",
            "arm/tcp (pose, delta)",
            "one group",
        ] {
            assert!(refused.contains(named), "{named}: {refused}");
        }
    }
    assert!(no_spec.contains("a model without a spec"), "{no_spec}");
    let absent = drives(UR10E, &[("action/joint_vel", None)]).unwrap_err();
    for named in [
        "action/joint_vel",
        "arm (joints, position)",
        "gripper (gripper, position)",
    ] {
        assert!(absent.contains(named), "{named}: {absent}");
    }
}

#[test]
fn an_absolute_pose_in_a_frame_a_spec_has_no_word_for_is_refused_by_its_frame() {
    let robot = r#"{"arm/tcp": {"kind": "pose", "frame": "base", "child": "tool0",
        "command": "absolute", "safe": "hold"}}"#;
    let refused = drives(robot, &[("action/eef_pos", None)]).unwrap_err();
    for named in ["arm/tcp is in frame \"base\"", "robot_base"] {
        assert!(refused.contains(named), "{named}: {refused}");
    }
    let known = robot.replace("\"base\"", "\"robot_base\"");
    assert_eq!(
        drives(&known, &[("action/eef_pos", None)]).unwrap(),
        ["arm.tcp"]
    );
}

#[test]
fn a_role_two_parts_take_is_refused_until_the_output_names_one() {
    let joints = r#"{"kind": "joints", "count": 2, "command": "position", "safe": "hold"}"#;
    let robot = format!(r#"{{"left/arm/arm": {joints}, "right/arm/arm": {joints}}}"#);
    let role = "action/joint_pos";
    let refused = drives(&robot, &[(role, None)]).unwrap_err();
    for named in [
        "left/arm/arm",
        "right/arm/arm",
        "\"left_arm\"",
        "\"right_arm\"",
    ] {
        assert!(refused.contains(named), "{named}: {refused}");
    }
    assert_eq!(
        drives(&robot, &[(role, Some("right_arm"))]).unwrap(),
        ["right.arm.arm"]
    );
    assert_eq!(
        drives(
            &robot,
            &[(role, Some("right_arm")), (role, Some("left_arm"))]
        )
        .unwrap(),
        ["left.arm.arm", "right.arm.arm"]
    );
    let wrong = drives(&robot, &[(role, Some("head"))]).unwrap_err();
    assert!(
        wrong.contains("\"head\"") && wrong.contains("\"left_arm\""),
        "{wrong}"
    );
    let one = format!(r#"{{"left/arm/arm": {joints}}}"#);
    assert!(drives(&one, &[(role, Some("right_arm"))]).is_err());

    let one = spec(json!({"components": [{"role": role, "dim": 2, "part": "right_arm"}]}));
    let robot = RobotContract::from_parts("ur10e", &parts(&robot), Some(&one), None).unwrap();
    resolve(&robot, serde_json::to_value(&one).unwrap()).unwrap();
}

#[test]
fn a_spec_may_drop_a_role_no_part_takes() {
    let mut spec = spec(json!({"components": [
        {"role": "action/gripper", "dim": 1}, {"dim": 2},
        {"role": "action/joint_vel", "dim": 6, "part": "left_arm"}]}));
    assert!(chosen(UR10E, Some(&spec)).is_err());
    spec.allow = vec!["drop_action".into()];
    assert_eq!(chosen(UR10E, Some(&spec)).unwrap(), ["gripper"]);
}

#[test]
fn a_limit_in_degrees_reaches_the_model_in_radians() {
    let robot = contract(
        r#"{"arm": {"kind": "joints", "names": ["a", "b"], "units": {"pos": "deg"},
                    "range": {"pos": [-90, 90]}, "command": "position", "safe": "stop",
                    "limits": {"pos": [-180, 180]}}}"#,
    )
    .unwrap();
    let tags = crate::lockstep::map::contract_tags(&robot.contract).unwrap();
    let (low, high) = tags.action.components[0].range.unwrap();
    let pi = std::f64::consts::PI;
    assert!(
        (low + pi).abs() < 1e-9 && (high - pi).abs() < 1e-9,
        "{low}, {high}"
    );
    let bounds = |space: &SpaceSpec| match &space.spec {
        Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::Uniform(bounds)),
        })) => bounds.high,
        other => panic!("{other:?}"),
    };
    let contract = &robot.contract;
    assert!((bounds(contract.action_space.as_ref().unwrap()) - pi).abs() < 1e-6);
    let Some(SpaceKind::Dict(entries)) = &contract.observation_space.as_ref().unwrap().spec else {
        panic!("parts by entry");
    };
    let Some(SpaceKind::Dict(fields)) = &entries.spaces[0].spec else {
        panic!("the arm's fields");
    };
    let pos = fields.keys.iter().position(|k| k == "pos").unwrap();
    assert!((bounds(&fields.spaces[pos]) - pi / 2.0).abs() < 1e-6);
}
