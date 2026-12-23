use bytes::Bytes;
use rlmesh::binding::runtime::DriverDefaults;
use rlmesh::lockstep::escape::KeySeg;
use rlmesh::lockstep::map::{self, GymEnvInfo, GymMap};
use rlmesh::lockstep::robot_env;
use rlmesh_adapters::v1::{ObsLeaf, ObsNode};
use rlmesh_spaces::{
    AutoresetMode, BoxBounds, BoxSpec, DType, DictSpec, DiscreteSpec, ElementwiseBounds,
    EnvContract, MetaMap, MetaValue, MultiBinarySpec, MultiDiscreteSpec, SpaceKind, SpaceSpec,
    TextSpec, TupleSpec, TypedElementwiseBounds, UniformBounds,
};

fn boxed(dtype: DType, shape: &[i64]) -> SpaceSpec {
    SpaceSpec {
        shape: shape.to_vec(),
        dtype,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::Uniform(UniformBounds {
                low: -1.0,
                high: 1.0,
            })),
        })),
    }
}

fn dict(items: Vec<(&str, SpaceSpec)>) -> SpaceSpec {
    SpaceSpec {
        shape: Vec::new(),
        dtype: DType::Unspecified,
        spec: Some(SpaceKind::Dict(DictSpec {
            keys: items.iter().map(|(k, _)| (*k).to_string()).collect(),
            spaces: items.into_iter().map(|(_, s)| s).collect(),
        })),
    }
}

fn native(value: &serde_json::Value) -> MetaValue {
    match value {
        serde_json::Value::Null => MetaValue::Null,
        serde_json::Value::Bool(b) => MetaValue::Bool(*b),
        serde_json::Value::Number(n) => match n.as_i64() {
            Some(i) => MetaValue::Int(i),
            None => MetaValue::Float(n.as_f64().unwrap_or(0.0)),
        },
        serde_json::Value::String(s) => MetaValue::String(s.clone()),
        serde_json::Value::Array(items) => MetaValue::List(items.iter().map(native).collect()),
        serde_json::Value::Object(map) => MetaValue::Map(
            map.iter()
                .map(|(k, v)| (k.clone(), native(v)))
                .collect::<MetaMap>(),
        ),
    }
}

fn catalog_contract(num_envs: u32) -> EnvContract {
    let observation = dict(vec![
        ("Image", boxed(DType::Uint8, &[4, 6, 3])),
        ("joint_pos", boxed(DType::Float32, &[7])),
        ("joint_vel", boxed(DType::Float32, &[7])),
        ("ft", boxed(DType::Float32, &[6])),
        ("gripper", boxed(DType::Float64, &[1])),
        ("odd-f32", boxed(DType::Float32, &[3])),
        ("half", boxed(DType::Float16, &[3])),
        ("flags", boxed(DType::Bool, &[2])),
        (
            "mode",
            SpaceSpec {
                shape: Vec::new(),
                dtype: DType::Int64,
                spec: Some(SpaceKind::Discrete(DiscreteSpec { n: 4, start: 0 })),
            },
        ),
        (
            "md",
            SpaceSpec {
                shape: vec![3],
                dtype: DType::Int32,
                spec: Some(SpaceKind::MultiDiscrete(MultiDiscreteSpec {
                    nvec: vec![2, 3, 4],
                    ..Default::default()
                })),
            },
        ),
        (
            "mb",
            SpaceSpec {
                shape: vec![5],
                dtype: DType::Int8,
                spec: Some(SpaceKind::MultiBinary(MultiBinarySpec)),
            },
        ),
        (
            "instruction",
            SpaceSpec {
                shape: Vec::new(),
                dtype: DType::Uint8,
                spec: Some(SpaceKind::Text(TextSpec {
                    min_length: 0,
                    max_length: 64,
                    charset: String::new(),
                })),
            },
        ),
        (
            "pair",
            SpaceSpec {
                shape: Vec::new(),
                dtype: DType::Unspecified,
                spec: Some(SpaceKind::Tuple(TupleSpec {
                    spaces: vec![boxed(DType::Int8, &[3]), boxed(DType::Uint64, &[2])],
                })),
            },
        ),
        (
            "Nested",
            dict(vec![
                ("i16", boxed(DType::Int16, &[5])),
                ("u32", boxed(DType::Uint32, &[1])),
                ("u16", boxed(DType::Uint16, &[3])),
                ("f64", boxed(DType::Float64, &[2, 2])),
            ]),
        ),
    ]);
    let tags = serde_json::json!({
        "observation": {
            "Image": {"type": "image", "role": "image/primary"},
            "joint_pos": {"type": "state", "role": "proprio/joint_pos"},
            "joint_vel": {"type": "state", "role": "proprio/joint_vel"},
            "ft": {"type": "state", "role": "proprio/eef_wrench", "frame": "tool0"},
            "gripper": {"type": "state", "role": "proprio/gripper"},
            "instruction": {"type": "text", "role": "text/instruction"},
        },
        "action": {"components": [{"role": "action/joint_pos", "dim": 4}]},
    });
    let mut metadata = MetaMap::new();
    metadata.insert(
        rlmesh::lockstep::adapters::ENV_METADATA_KEY.to_string(),
        native(&tags),
    );
    EnvContract {
        id: "Catalog-v0".into(),
        action_space: Some(boxed(DType::Float32, &[4])),
        observation_space: Some(observation),
        metadata: Some(metadata),
        render_mode: String::new(),
        num_envs,
        autoreset_mode: AutoresetMode::NextStep,
    }
}

fn info(contract: EnvContract) -> GymEnvInfo {
    GymEnvInfo {
        contract,
        workflow_edition: "2026.10".into(),
        capabilities: Vec::new(),
        driver_defaults: Some(published()),
    }
}

fn published() -> DriverDefaults {
    let mut defaults = DriverDefaults::unpublished();
    defaults.default_max_episode_steps = 3;
    defaults.trial_index_option_key = "slot".into();
    defaults.driver_resets = Some(false);
    defaults.success_info_keys = vec!["won".into()];
    defaults
}

fn leaf_bytes(leaf: &map::Leaf, lanes: usize, salt: u8) -> Bytes {
    match leaf.lane_bytes {
        None => {
            let bodies: Vec<String> = (0..lanes)
                .map(|i| format!("lane {i} salt {salt}"))
                .collect();
            let mut out = Vec::new();
            out.extend_from_slice(&(lanes as u64).to_le_bytes());
            for b in &bodies {
                out.extend_from_slice(&(b.len() as u64).to_le_bytes());
            }
            for b in &bodies {
                out.extend_from_slice(b.as_bytes());
            }
            Bytes::from(out)
        }
        Some(lb) => {
            let bool_like = matches!(leaf.spec.spec, Some(SpaceKind::MultiBinary(_)))
                || leaf.spec.dtype == DType::Bool;
            Bytes::from(
                (0..lb * lanes)
                    .map(|i| {
                        if bool_like {
                            (i as u8 ^ salt) & 1
                        } else {
                            (i as u8).wrapping_mul(31).wrapping_add(salt)
                        }
                    })
                    .collect::<Vec<u8>>(),
            )
        }
    }
}

#[test]
fn a_catalog_env_maps_to_a_robot_and_its_slabs_round_trip_bit_exact() {
    for lanes in [1_usize, 3] {
        let mut gym = GymMap::new(info(catalog_contract(lanes as u32)), 1000.0).expect("map");
        gym.number_channels();
        let paths: Vec<(&str, &str)> = gym
            .parts()
            .map(|p| (p.spec.path.as_str(), p.spec.kind.as_str()))
            .collect();
        assert_eq!(
            paths,
            [
                ("scene/cam", "camera"),
                ("arm", "joints"),
                ("wrist/ft", "wrench"),
                ("gripper", "gripper"),
                ("odd_f32", "gym/box"),
                ("half", "gym/box"),
                ("flags", "gym/box"),
                ("mode", "gym/discrete"),
                ("md", "gym/multi_discrete"),
                ("mb", "gym/multi_binary"),
                ("task", "text"),
                ("pair/item0", "gym/box"),
                ("pair/item1", "gym/box"),
                ("nested/i16", "gym/box"),
                ("nested/u32", "gym/box"),
                ("nested/u16", "gym/box"),
                ("nested/f64", "gym/box"),
                ("action", "gym/box"),
            ]
        );
        let gripper = gym.part("gripper").expect("gripper");
        assert_eq!(
            gripper.spec.fields[0].dtype,
            rlmesh_session::wire::DType::F64
        );
        let arm = gym.part("arm").expect("arm");
        let names: Vec<&str> = arm.spec.fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["pos", "vel"]);
        let wrench = gym.part("wrist/ft").expect("wrench");
        assert_eq!(wrench.spec.frame, "tool0");
        assert!(!wrench.zero_copy, "two fields of one leaf");
        assert!(gym.part("arm").is_some_and(|p| !p.zero_copy));
        assert!(gym.part("nested/f64").is_some_and(|p| p.zero_copy));
        assert!(
            gym.part("odd_f32").is_some_and(|p| !p.zero_copy),
            "12 bytes pad to 16"
        );
        let cam = gym.part("scene/cam").expect("camera");
        assert!(cam.spec.attrs.contains_key("gym_env"));
        assert!(cam.spec.attrs["env_tags"].contains("image/primary"));
        assert_eq!(cam.spec.attrs["gym_key"], "[[\"Image\"]]");
        assert!(gym.part("action").is_some_and(|p| p.spec.command.is_some()));

        let back = GymEnvInfo::from_attr(&cam.spec.attrs["gym_env"]).expect("gym_env");
        let again = GymMap::new(back, 1000.0).expect("map");
        assert_eq!(again.robot_json, gym.robot_json);
        assert_eq!(again.info.contract.metadata, gym.info.contract.metadata);

        for salt in [0_u8, 7, 200] {
            let leaves: Vec<Bytes> = gym
                .observation
                .leaves
                .iter()
                .map(|leaf| leaf_bytes(leaf, lanes, salt))
                .collect();
            let slabs = map::pack(&gym.observation, &leaves, lanes).expect("pack");
            for (part, slab) in gym.observation.parts.iter().zip(&slabs) {
                if let Some(stride) = part.layout.stride() {
                    assert_eq!(slab.len(), stride * lanes, "{}", part.spec.path);
                    assert_eq!(stride % 8, 0);
                }
            }
            let back = map::unpack(&gym.observation, &slabs, lanes).expect("unpack");
            assert_eq!(back, leaves, "bit-exact at {lanes} lanes");
            let action = vec![leaf_bytes(&gym.action.leaves[0], lanes, salt)];
            let slabs = map::pack(&gym.action, &action, lanes).expect("pack action");
            assert_eq!(
                map::unpack(&gym.action, &slabs, lanes).expect("unpack"),
                action
            );
        }
        let leaves: Vec<Bytes> = gym
            .observation
            .leaves
            .iter()
            .map(|leaf| leaf_bytes(leaf, lanes + 1, 0))
            .collect();
        assert!(map::pack(&gym.observation, &leaves, lanes).is_err());
    }
}

#[test]
fn an_untagged_box_env_is_obs_and_action_and_keys_that_escape_alike_keep_apart() {
    let contract = EnvContract {
        id: "Box-v0".into(),
        action_space: Some(boxed(DType::Float32, &[6])),
        observation_space: Some(boxed(DType::Float32, &[18])),
        metadata: None,
        render_mode: String::new(),
        num_envs: 1,
        autoreset_mode: AutoresetMode::Disabled,
    };
    let gym = GymMap::new(info(contract.clone()), 1000.0).expect("map");
    let paths: Vec<&str> = gym.parts().map(|p| p.spec.path.as_str()).collect();
    assert_eq!(paths, ["obs", "action"]);
    assert!(gym.parts().all(|p| p.zero_copy));

    let clash = EnvContract {
        observation_space: Some(dict(vec![
            ("Pos", boxed(DType::Float32, &[3])),
            ("pos", boxed(DType::Float32, &[3])),
            ("action", boxed(DType::Float32, &[1])),
        ])),
        ..contract
    };
    let gym = GymMap::new(info(clash), 1000.0).expect("map");
    let paths: Vec<&str> = gym.parts().map(|p| p.spec.path.as_str()).collect();
    assert_eq!(paths.len(), 4);
    assert_eq!((paths[0], paths[3]), ("pos", "action"));
    assert!(
        paths[1].starts_with("pos_") && paths[2].starts_with("action_"),
        "{paths:?}"
    );
}

fn tag_of(leaf: &ObsLeaf) -> (&str, Option<&str>, Option<&[String]>, Option<&str>, bool) {
    match leaf {
        ObsLeaf::Image(t) => (&t.role, t.part.as_deref(), None, None, t.upside_down),
        ObsLeaf::State(t) => (
            &t.role,
            t.part.as_deref(),
            t.labels.as_deref(),
            t.provenance.as_ref().map(|p| p.as_str()),
            false,
        ),
        ObsLeaf::Text(t) => (&t.role, None, None, None, false),
        other => panic!("no core part carries {other:?}"),
    }
}

fn bimanual_contract() -> EnvContract {
    let observation = dict(vec![
        ("side", boxed(DType::Uint8, &[4, 6, 3])),
        ("wrist", boxed(DType::Uint8, &[4, 6, 3])),
        ("q", boxed(DType::Float32, &[2])),
        ("dq", boxed(DType::Float32, &[2])),
        ("tau", boxed(DType::Float32, &[2])),
        ("grip", boxed(DType::Float32, &[1])),
        ("fingers", boxed(DType::Float64, &[2])),
    ]);
    let tags = serde_json::json!({
        "observation": {
            "side": {"type": "image", "role": "image/secondary"},
            "wrist": {"type": "image", "role": "image/wrist", "part": "right_arm",
                      "upside_down": true},
            "q": {"type": "state", "role": "proprio/joint_pos", "part": "left_arm",
                  "labels": ["elbow", "wrist"], "provenance": "privileged"},
            "dq": {"type": "state", "role": "proprio/joint_vel", "part": "left_arm",
                   "labels": ["elbow", "wrist"], "provenance": "privileged"},
            "tau": {"type": "state", "role": "x/joint_torque", "part": "right_arm"},
            "grip": {"type": "state", "role": "proprio/gripper", "part": "left_arm"},
            "fingers": {"type": "state", "role": "proprio/gripper", "part": "right_arm",
                        "provenance": "privileged"},
        },
        "action": {"components": [{"role": "action/joint_pos", "dim": 4}]},
    });
    let mut metadata = MetaMap::new();
    metadata.insert(
        rlmesh::lockstep::adapters::ENV_METADATA_KEY.to_string(),
        native(&tags),
    );
    EnvContract {
        id: "Bimanual-v0".into(),
        observation_space: Some(observation),
        metadata: Some(metadata),
        ..catalog_contract(1)
    }
}

#[test]
fn a_robot_s_parts_give_back_the_tags_its_gym_env_mapped_them_from() {
    for contract in [catalog_contract(1), bimanual_contract()] {
        let tags = map::contract_tags(&contract)
            .expect("readable")
            .expect("tags")
            .0;
        let mut gym = GymMap::new(info(contract), 1000.0).expect("map");
        gym.number_channels();
        let entries: Vec<String> = gym
            .observation
            .parts
            .iter()
            .map(|p| robot_env::dotted(p.spec.path.as_str()))
            .collect();
        let observed: Vec<(&str, &rlmesh_session::wire::PartSpec)> = entries
            .iter()
            .zip(&gym.observation.parts)
            .map(|(entry, part)| (entry.as_str(), &part.spec))
            .collect();
        let robot: Vec<_> = gym
            .observation
            .parts
            .iter()
            .chain(&gym.action.parts)
            .map(|p| p.spec.clone())
            .collect();
        let derived =
            robot_env::RobotContract::from_parts("robot", &robot, None, None).expect("a contract");
        let derived = map::contract_tags(&derived.contract)
            .unwrap()
            .expect("derived tags")
            .0;
        let (ObsNode::Dict(original), ObsNode::Dict(derived)) =
            (&tags.observation, &derived.observation)
        else {
            panic!("dict trees");
        };
        let mut seen = std::collections::BTreeSet::new();
        for ((entry, part), mapped) in observed.iter().zip(&gym.observation.parts) {
            for (field, source) in part.fields.iter().zip(&mapped.sources) {
                let [KeySeg::Key(key)] = gym.observation.leaves[source.leaf].keys.as_slice() else {
                    continue;
                };
                let Some(ObsNode::Leaf(tagged)) = original.get(key) else {
                    continue;
                };
                seen.insert(key);
                let back = match derived.get(*entry) {
                    Some(ObsNode::Leaf(leaf)) => Some(leaf),
                    Some(ObsNode::Dict(fields)) => match fields.get(&field.name) {
                        Some(ObsNode::Leaf(leaf)) => Some(leaf),
                        _ => None,
                    },
                    _ => None,
                };
                let back = back.unwrap_or_else(|| panic!("{key} lost its tag"));
                let (mut back, tagged) = (tag_of(back), tag_of(tagged));
                // A robot names the axes of a wrench or a base, which this env left out.
                if tagged.2.is_none() && !["joints", "hand"].contains(&part.kind.as_str()) {
                    back.2 = None;
                }
                assert_eq!(back, tagged, "{key}");
            }
        }
        let ObsNode::Dict(all) = &tags.observation else {
            unreachable!()
        };
        assert_eq!(
            seen.len(),
            all.len(),
            "every tagged leaf maps to a core part"
        );
    }
}

#[test]
fn gym_env_carries_the_driver_defaults_its_env_publishes_and_refuses_broken_ones() {
    let contract = map::contract_to_json(&catalog_contract(1));
    let attr = |defaults: &str| {
        let text = format!(
            r#"{{"contract":{contract},"workflow_edition":"2099.01","capabilities":[]{defaults}}}"#
        );
        serde_json::json!(text).to_string()
    };
    let absent = GymEnvInfo::from_attr(&attr("")).expect("an unknown edition name parses");
    assert_eq!(absent.workflow_edition, "2099.01");
    assert_eq!(absent.driver_defaults, None);
    assert_eq!(
        absent.driver_defaults(),
        DriverDefaults::unpublished(),
        "an env that publishes nothing gets the values every env used before defaults were published"
    );

    let extended = serde_json::json!({
        "default_max_episode_steps": 3,
        "trial_index_option_key": "slot",
        "driver_resets": false,
        "success_info_keys": ["won"],
        "added_by_a_later_edition": {"any": "value"},
    });
    let read = GymEnvInfo::from_attr(&attr(&format!(r#","driver_defaults":{extended}"#)))
        .expect("an optional field a later edition adds is accepted");
    assert_eq!(read.driver_defaults().default_max_episode_steps, 3);

    for not_an_object in ["null", "[]", "3"] {
        let err = GymEnvInfo::from_attr(&attr(&format!(r#","driver_defaults":{not_an_object}"#)))
            .expect_err("a block that is not an object is refused");
        assert!(err.to_string().contains("must be an object"), "{err}");
    }
    for (broken, field) in [
        (
            r#""default_max_episode_steps":0"#,
            "default_max_episode_steps",
        ),
        (r#""trial_index_option_key":"""#, "trial_index_option_key"),
        (r#""driver_resets":"yes""#, "driver_resets"),
        (r#""success_info_keys":[1]"#, "success_info_keys"),
    ] {
        let mut defaults = serde_json::json!({
            "default_max_episode_steps": 3,
            "trial_index_option_key": "slot",
            "driver_resets": false,
            "success_info_keys": ["won"],
        });
        let (key, value) = broken.split_once(':').expect("pair");
        defaults[key.trim_matches('"')] = serde_json::from_str(value).expect("json");
        let err = GymEnvInfo::from_attr(&attr(&format!(r#","driver_defaults":{defaults}"#)))
            .expect_err("a malformed value is refused");
        assert!(err.to_string().contains(field), "{err}");
    }
}

fn observing(observation_space: SpaceSpec, num_envs: u32) -> Result<GymMap, String> {
    let contract = EnvContract {
        id: "Large-v0".into(),
        action_space: Some(boxed(DType::Float32, &[6])),
        observation_space: Some(observation_space),
        metadata: None,
        render_mode: String::new(),
        num_envs,
        autoreset_mode: AutoresetMode::Disabled,
    };
    GymMap::new(info(contract), 1000.0).map_err(|err| err.to_string())
}

fn wide(leaves: usize, leaf: &SpaceSpec) -> SpaceSpec {
    let names: Vec<String> = (0..leaves).map(|i| format!("k{i}")).collect();
    dict(names.iter().map(|n| (n.as_str(), leaf.clone())).collect())
}

fn nested(levels: usize, name: &str, leaf: &SpaceSpec) -> SpaceSpec {
    (0..levels).fold(leaf.clone(), |space, _| dict(vec![(name, space)]))
}

#[test]
fn an_env_may_hold_what_a_robots_part_may_not() {
    let scalar = boxed(DType::Float32, &[1]);
    for (what, space) in [
        ("stacked frames", boxed(DType::Uint8, &[4, 3, 224, 224, 3])),
        ("99.5 MB", boxed(DType::Float32, &[4, 1080, 1920, 3])),
        ("4096 arrays, with the action's", wide(4095, &scalar)),
        ("a key of 4096 bytes", nested(1, &"k".repeat(4096), &scalar)),
        (
            "32 levels",
            nested(32, "a key no path takes as it is, cut short", &scalar),
        ),
    ] {
        assert_eq!(observing(space, 1).err(), None, "{what}");
    }
    let quarter = boxed(DType::Uint8, &[1 << 28]);
    for (space, lanes, why) in [
        (boxed(DType::Uint8, &[1; 9]), 1, "9 dims (at most 8)"),
        (wide(4096, &scalar), 1, "4097 parts (at most 4096)"),
        (
            wide(4, &quarter),
            1,
            "1073741848 bytes (at most 1073741824)",
        ),
        (
            scalar.clone(),
            (1 << 20) + 1,
            "1048577 lanes (at most 1048576)",
        ),
        (nested(33, "k", &scalar), 1, "must have at most 32 segments"),
        (
            nested(1, &"k".repeat(4097), &scalar),
            1,
            "under keys of more than 4096 bytes",
        ),
    ] {
        let refused = observing(space, lanes).expect_err(why);
        assert!(refused.contains(why), "{refused}");
    }
}

#[test]
fn every_number_an_env_publishes_reaches_its_driver_as_it_was() {
    let int64 = |values: [i64; 2]| {
        rlmesh_spaces::encode_i64_scalars(&values, DType::Int64).expect("integers")
    };
    let full = SpaceSpec {
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::TypedElementwise(TypedElementwiseBounds {
                low: int64([i64::MIN, -(1 << 53) - 1]),
                high: int64([i64::MAX, (1 << 53) + 1]),
            })),
        })),
        ..boxed(DType::Int64, &[2])
    };
    let contract = EnvContract {
        id: "Numbers-v0".into(),
        action_space: Some(SpaceSpec {
            shape: Vec::new(),
            dtype: DType::Int64,
            spec: Some(SpaceKind::Discrete(DiscreteSpec {
                n: 2,
                start: i64::MIN,
            })),
        }),
        observation_space: Some(full),
        metadata: Some(MetaMap::from_iter([
            ("whole".into(), MetaValue::Float(2.0)),
            ("large".into(), MetaValue::Int(i64::MAX)),
            ("small".into(), MetaValue::Float(-0.0)),
        ])),
        render_mode: String::new(),
        num_envs: 1,
        autoreset_mode: AutoresetMode::Disabled,
    };
    let gym = GymMap::new(info(contract), 1000.0).expect("map");
    let sent = &gym.observation.parts[0].spec.attrs["gym_env"];
    let read = GymEnvInfo::from_attr(sent).expect("gym_env");
    assert_eq!(read, gym.info);
}

#[test]
fn an_image_bounded_by_channel_is_described_in_few_bytes_and_one_by_element_is_refused_by_name() {
    let bounded = |bound: &dyn Fn(usize) -> (f64, f64)| {
        let (low, high) = (0..480 * 640 * 3).map(bound).unzip();
        SpaceSpec {
            spec: Some(SpaceKind::Box(BoxSpec {
                bounds: Some(BoxBounds::Elementwise(ElementwiseBounds { low, high })),
            })),
            ..boxed(DType::Float32, &[480, 640, 3])
        }
    };
    let by_channel = bounded(&|i| [(-2.1, 2.6), (-2.0, 2.4), (-1.8, 2.6)][i % 3]);
    let gym = observing(wide(4, &by_channel), 1).expect("four normalised cameras");
    assert!(
        gym.robot_json.len() < 4096,
        "{} bytes",
        gym.robot_json.len()
    );
    let read = GymEnvInfo::from_attr(&gym.observation.parts[0].spec.attrs["gym_env"]);
    let space = read.expect("gym_env").contract.observation_space;
    let Some(SpaceKind::Dict(cameras)) = space.and_then(|space| space.spec) else {
        panic!("not a Dict");
    };
    let Some(SpaceKind::Box(BoxSpec {
        bounds: Some(BoxBounds::Elementwise(whole)),
    })) = &cameras.spaces[3].spec
    else {
        panic!("not bounds by element");
    };
    assert_eq!(whole.low.len(), 480 * 640 * 3);
    assert_eq!(whole.low[..4], [-2.1_f32, -2.0, -1.8, -2.1].map(f64::from));

    let by_element = bounded(&|i| (-1.0 / (i + 3) as f64, 1.0 / (i + 3) as f64));
    let refused = observing(
        dict(vec![("k", boxed(DType::Uint8, &[2])), ("cam", by_element)]),
        1,
    )
    .expect_err("too large");
    for named in [
        "(at most 16777216)",
        "the bounds of observation[\"cam\"] take",
        "bound it by channel, or with one low and one high",
    ] {
        assert!(refused.contains(named), "{refused}");
    }
}

#[test]
fn metadata_nested_deeper_than_a_driver_reads_is_refused_where_it_is_served() {
    let serve = |levels: usize| {
        let mut contract = catalog_contract(1);
        let deep = (0..levels).fold(MetaValue::Int(1), |value, _| MetaValue::List(vec![value]));
        let metadata = contract.metadata.as_mut().expect("metadata");
        metadata.insert("config".into(), deep);
        GymMap::new(info(contract), 1000.0)
    };
    let gym = serve(124).expect("as deep as a driver reads");
    let sent = &gym.observation.parts[0].spec.attrs["gym_env"];
    let read = GymEnvInfo::from_attr(sent).expect("a driver reads it");
    assert_eq!(read.contract.metadata, gym.info.contract.metadata);
    let refused = serve(125).expect_err("one level more").to_string();
    let named = "metadata \"config\" nests 125 levels deep (at most 124)";
    assert!(refused.contains(named), "{refused}");
}

#[test]
fn a_small_description_does_not_become_a_large_one() {
    let read = |keys: Vec<String>, dtype: &str| {
        let camera = serde_json::json!({
            "kind": "box", "shape": [1080, 1920, 3], "dtype": dtype,
            "details": {"low": {"shape": [3], "values": [0, 1, 2]}, "high": 9},
        });
        let spaces: serde_json::Map<String, serde_json::Value> =
            keys.iter().map(|k| (k.clone(), camera.clone())).collect();
        let mut contract = map::contract_to_json(&catalog_contract(1));
        contract["observation_space"]["details"] =
            serde_json::json!({"keys": keys, "spaces": spaces});
        map::contract_from_json(&contract).map_err(|err| err.to_string())
    };
    let cameras = |n: usize| (0..n).map(|i| format!("cam{i}")).collect::<Vec<_>>();
    read(cameras(2), "float32").expect("two cameras");
    let twice = read(vec!["cam0".into(); 2], "float32").expect_err("one key twice");
    assert!(
        twice.contains("the key \"cam0\" is listed twice"),
        "{twice}"
    );
    for (n, dtype, total) in [(3, "float64", "298598400"), (22, "uint8", "273715200")] {
        let refused = read(cameras(n), dtype).expect_err("over");
        for named in [total, "observation[\"cam", "one low and one high"] {
            assert!(refused.contains(named), "{refused}");
        }
    }
}
