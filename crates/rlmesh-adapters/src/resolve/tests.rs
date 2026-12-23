mod unknown_kind {
    use crate::error::ErrorCode;
    use crate::resolve::resolve;
    use crate::space_view::SpaceView;
    use crate::spec::{EnvTags, ModelSpec};

    fn space(json: &str) -> SpaceView {
        serde_json::from_str(json).expect("parse space")
    }

    fn do_resolve(
        env_tags: &str,
        obs_space: &str,
        action_space: &str,
        model_spec: &str,
    ) -> Result<crate::plans::Binding, crate::error::AdapterResolutionError> {
        let tags: EnvTags = serde_json::from_str(env_tags).expect("parse env tags");
        let spec: ModelSpec = serde_json::from_str(model_spec).expect("parse model spec");
        resolve(&tags, &space(obs_space), &space(action_space), &spec, false)
    }

    const ACTION_SPACE: &str = r#"{"kind":"box","shape":[1],"dtype":"float32"}"#;
    const ACTION_OUT: &str = r#"{"components":[{"role":"a","dim":1}]}"#;
    const ACTION_TAGS: &str = r#"{"components":[{"role":"a","dim":1}]}"#;

    #[test]
    fn unreferenced_unknown_obs_kind_resolves_with_advisory() {
        let env_tags = format!(
            r#"{{"observation":{{"cam":{{"type":"image","role":"image/primary"}},
                "mic":{{"type":"audio","role":"audio/mic","sample_rate":16000}}}},
                "action":{ACTION_TAGS}}}"#
        );
        let obs_space = r#"{"kind":"dict","dtype":"unspecified","keys":["cam","mic"],"children":[
            {"kind":"box","shape":[4,4,3],"dtype":"uint8"},
            {"kind":"box","shape":[16],"dtype":"float32"}]}"#;
        let model = format!(
            r#"{{"input":{{"pixels":{{"type":"image","role":"image/primary"}}}},"output":{ACTION_OUT}}}"#
        );
        let adapter = do_resolve(&env_tags, obs_space, ACTION_SPACE, &model).expect("resolves");
        let advisories = adapter.advisories();
        assert!(
            advisories
                .iter()
                .any(|a| a.message.contains("mic") && a.message.contains("audio")),
            "expected an unknown-kind advisory, got: {advisories:?}"
        );
        let described = adapter.describe();
        assert!(
            described.contains("dropped:") && described.contains("mic"),
            "expected a dropped-modality note in describe(), got:\n{described}"
        );
    }

    #[test]
    fn a_referenced_unknown_kind_is_unsupported_kind() {
        let one_sensor = r#"{"kind":"dict","dtype":"unspecified","keys":["sensor"],"children":[
            {"kind":"box","shape":[4],"dtype":"float32"}]}"#;
        let one_note = r#"{"kind":"dict","dtype":"unspecified","keys":["note"],"children":[
            {"kind":"box","shape":[4],"dtype":"float32"}]}"#;
        let cam_and_extra = r#"{"kind":"dict","dtype":"unspecified","keys":["cam","extra"],"children":[
            {"kind":"box","shape":[4,4,3],"dtype":"uint8"},
            {"kind":"box","shape":[4],"dtype":"float32"}]}"#;
        let one_cam = r#"{"kind":"dict","dtype":"unspecified","keys":["cam"],"children":[
            {"kind":"box","shape":[4,4,3],"dtype":"uint8"}]}"#;
        for (case, env_obs, obs_space, model_input, expected) in [
            (
                "required state component",
                r#"{"sensor":{"type":"lidar","role":"weird"}}"#,
                one_sensor,
                r#"{"s":{"type":"state","components":["weird"]}}"#,
                "upgrade the runtime",
            ),
            (
                "optional state component",
                r#"{"sensor":{"type":"lidar","role":"weird"}}"#,
                one_sensor,
                r#"{"s":{"type":"state","components":[{"role":"weird","dim":4,"optional":true}]}}"#,
                "upgrade the runtime",
            ),
            (
                "filled text",
                r#"{"note":{"type":"richtext","role":"instruction"}}"#,
                one_note,
                r#"{"t":{"type":"text","role":"instruction","fill":"hi"}}"#,
                "upgrade the runtime",
            ),
            (
                "image beside a lone camera",
                r#"{"cam":{"type":"image","role":"image/primary"},
                    "extra":{"type":"lidar","role":"image/overhead"}}"#,
                cam_and_extra,
                r#"{"pixels":{"type":"image","role":"image/overhead"}}"#,
                "upgrade the runtime",
            ),
            (
                "model input of unknown kind",
                r#"{"cam":{"type":"image","role":"image/primary"}}"#,
                one_cam,
                r#"{"x":{"type":"audio","role":"image/primary"}}"#,
                "unrecognized kind",
            ),
        ] {
            let env_tags = format!(r#"{{"observation":{env_obs},"action":{ACTION_TAGS}}}"#);
            let model = format!(r#"{{"input":{model_input},"output":{ACTION_OUT}}}"#);
            let err = do_resolve(&env_tags, obs_space, ACTION_SPACE, &model)
                .expect_err(&format!("{case}: unsupported"));
            assert_eq!(err.code, ErrorCode::UnsupportedKind, "{case}");
            assert!(err.message.contains(expected), "{case}: {}", err.message);
        }
    }

    #[test]
    fn bare_unknown_field_on_known_kind_taints_at_resolve() {
        let env_tags = format!(
            r#"{{"observation":{{"cam":{{"type":"image","role":"image/primary","normalize":false}}}},"action":{ACTION_TAGS}}}"#
        );
        let obs_space = r#"{"kind":"dict","dtype":"unspecified","keys":["cam"],"children":[
            {"kind":"box","shape":[4,4,3],"dtype":"uint8"}]}"#;
        let model = format!(
            r#"{{"input":{{"pixels":{{"type":"image","role":"image/primary"}}}},"output":{ACTION_OUT}}}"#
        );
        let err = do_resolve(&env_tags, obs_space, ACTION_SPACE, &model).expect_err("tainted");
        assert_eq!(err.code, ErrorCode::UnsupportedKind);
        assert!(err.message.contains("normalize"), "got: {}", err.message);
    }

    #[test]
    fn image_layout_advisory_surfaces_in_advisories_but_not_describe() {
        let env_tags = format!(
            r#"{{"observation":{{"cam":{{"type":"image","role":"image/primary","layout":"hwc"}}}},"action":{ACTION_TAGS}}}"#
        );
        let obs_space = r#"{"kind":"dict","dtype":"unspecified","keys":["cam"],"children":[
            {"kind":"box","shape":[3,224,224],"dtype":"uint8"}]}"#;
        let model = format!(
            r#"{{"input":{{"pixels":{{"type":"image","role":"image/primary"}}}},"output":{ACTION_OUT}}}"#
        );
        let adapter = do_resolve(&env_tags, obs_space, ACTION_SPACE, &model).expect("resolves");
        let advisories = adapter.advisories();
        assert!(
            advisories
                .iter()
                .any(|a| a.message.contains("layout=hwc") && a.message.contains("looks like chw")),
            "expected the join layout hint in advisories(), got: {advisories:?}"
        );
        let described = adapter.describe();
        assert!(
            !described.contains("looks like chw") && !described.contains("dropped:"),
            "join advisories must stay out of describe(), got:\n{described}"
        );
    }

    #[test]
    fn x_prefixed_field_does_not_taint_at_resolve() {
        let env_tags = format!(
            r#"{{"observation":{{"cam":{{"type":"image","role":"image/primary","x-note":"hi"}}}},"action":{ACTION_TAGS}}}"#
        );
        let obs_space = r#"{"kind":"dict","dtype":"unspecified","keys":["cam"],"children":[
            {"kind":"box","shape":[4,4,3],"dtype":"uint8"}]}"#;
        let model = format!(
            r#"{{"input":{{"pixels":{{"type":"image","role":"image/primary"}}}},"output":{ACTION_OUT}}}"#
        );
        do_resolve(&env_tags, obs_space, ACTION_SPACE, &model).expect("x- field tolerated");
    }

    #[test]
    fn ad_hoc_role_the_env_lacks_draws_one_info_advisory() {
        let env_tags = format!(
            r#"{{"observation":{{"cam":{{"type":"image","role":"image/primary"}}}},"action":{ACTION_TAGS}}}"#
        );
        let obs_space = r#"{"kind":"dict","dtype":"unspecified","keys":["cam"],"children":[
            {"kind":"box","shape":[4,4,3],"dtype":"uint8"}]}"#;
        let model = format!(
            r#"{{"input":{{"s":{{"type":"state","components":[
                {{"role":"proprio/made_up","dim":3,"optional":true}}]}}}},"output":{ACTION_OUT}}}"#
        );
        let adapter = do_resolve(&env_tags, obs_space, ACTION_SPACE, &model).expect("resolves");
        let advisories = adapter.advisories();
        let hits: Vec<&crate::advisory::Advisory> = advisories
            .iter()
            .filter(|a| a.message.contains("ad-hoc role"))
            .collect();
        assert_eq!(hits.len(), 1, "one advisory per role, got: {hits:?}");
        assert!(hits[0].message.contains("proprio/made_up"), "{hits:?}");
        let model = format!(
            r#"{{"input":{{"s":{{"type":"state","components":[
                {{"role":"proprio/eef_pos","dim":3,"optional":true}}]}}}},"output":{ACTION_OUT}}}"#
        );
        let adapter = do_resolve(&env_tags, obs_space, ACTION_SPACE, &model).expect("resolves");
        assert!(
            !adapter
                .advisories()
                .iter()
                .any(|a| a.message.contains("ad-hoc role")),
            "{:?}",
            adapter.advisories()
        );
    }

    #[test]
    fn a_camera_role_rebinds_to_the_only_camera_only_when_allowed_and_unparted() {
        let env_tags = format!(
            r#"{{"observation":{{"cam":{{"type":"image","role":"image/primary"}}}},"action":{ACTION_TAGS}}}"#
        );
        let obs_space = r#"{"kind":"dict","dtype":"unspecified","keys":["cam"],"children":[
            {"kind":"box","shape":[4,4,3],"dtype":"uint8"}]}"#;
        let model = format!(
            r#"{{"input":{{"pixels":{{"type":"image","role":"image/wrist","part":"right_arm"}}}},"output":{ACTION_OUT}}}"#
        );
        let err = do_resolve(&env_tags, obs_space, ACTION_SPACE, &model).expect_err("no rebind");
        assert_eq!(err.code, ErrorCode::MissingRole);
        let model = format!(
            r#"{{"input":{{"pixels":{{"type":"image","role":"image/wrist"}}}},"output":{ACTION_OUT}}}"#
        );
        let err = do_resolve(&env_tags, obs_space, ACTION_SPACE, &model).expect_err("refused");
        assert_eq!(err.code, ErrorCode::MissingRole);
        assert!(err.message.contains("rebind_camera"), "{}", err.message);
        let model = format!(
            r#"{{"input":{{"pixels":{{"type":"image","role":"image/wrist"}}}},"output":{ACTION_OUT},"allow":["rebind_camera"]}}"#
        );
        let adapter = do_resolve(&env_tags, obs_space, ACTION_SPACE, &model).expect("rebinds");
        assert!(
            adapter
                .advisories()
                .iter()
                .any(|a| a.message.contains("only camera") && !a.message.contains("  ")),
            "{:?}",
            adapter.advisories()
        );
    }
}

mod part {
    use crate::advisory::AdvisorySeverity;
    use crate::error::ErrorCode;
    use crate::resolve::resolve;
    use crate::space_view::SpaceView;
    use crate::spec::{EnvTags, ModelSpec};

    fn space(json: &str) -> SpaceView {
        serde_json::from_str(json).expect("parse space")
    }

    fn do_resolve(
        env_tags: &str,
        obs_space: &str,
        action_space: &str,
        model_spec: &str,
    ) -> Result<crate::plans::Binding, crate::error::AdapterResolutionError> {
        let tags: EnvTags = serde_json::from_str(env_tags).expect("parse env tags");
        let spec: ModelSpec = serde_json::from_str(model_spec).expect("parse model spec");
        resolve(&tags, &space(obs_space), &space(action_space), &spec, false)
    }

    const ACTION_SPACE: &str = r#"{"kind":"box","shape":[1],"dtype":"float32"}"#;
    const ACTION_OUT: &str = r#"{"components":[{"role":"action/gripper","dim":1}]}"#;
    const ACTION_TAGS: &str = r#"{"components":[{"role":"action/gripper","dim":1}]}"#;
    const TWO_POS: &str = r#"{"kind":"dict","dtype":"unspecified","keys":["l","r"],"children":[
        {"kind":"box","shape":[3],"dtype":"float32"},
        {"kind":"box","shape":[3],"dtype":"float32"}]}"#;
    const ONE_POS: &str = r#"{"kind":"dict","dtype":"unspecified","keys":["l"],"children":[
        {"kind":"box","shape":[3],"dtype":"float32"}]}"#;

    fn env_two_arms() -> String {
        format!(
            r#"{{"observation":{{
                "l":{{"type":"state","role":"proprio/eef_pos","part":"left_arm"}},
                "r":{{"type":"state","role":"proprio/eef_pos","part":"right_arm"}}}},
                "action":{ACTION_TAGS}}}"#
        )
    }

    fn env_one_arm(part: &str) -> String {
        format!(
            r#"{{"observation":{{"l":{{"type":"state","role":"proprio/eef_pos","part":{part:?}}}}},
                "action":{ACTION_TAGS}}}"#
        )
    }

    fn model_part(part: Option<&str>) -> String {
        let part = part.map_or(String::new(), |part| format!(r#","part":{part:?}"#));
        format!(
            r#"{{"input":{{"s":{{"type":"state","components":[{{"role":"proprio/eef_pos","dim":3{part}}}]}}}},"output":{ACTION_OUT}}}"#
        )
    }

    #[test]
    fn a_binding_names_the_leaves_it_reads_and_none_for_a_custom_input() {
        let adapter = do_resolve(
            &env_two_arms(),
            TWO_POS,
            ACTION_SPACE,
            &model_part(Some("right_arm")),
        )
        .expect("resolves");
        let sources = adapter.sources().expect("no custom input");
        let keys: Vec<String> = sources.iter().map(ToString::to_string).collect();
        assert_eq!(
            keys,
            [crate::path::NodePath::root().push_key("r").to_string()]
        );
        let custom = format!(
            r#"{{"input":{{"raw":{{"type":"custom","transform":"host:raw"}}}},"output":{ACTION_OUT}}}"#
        );
        let tags: EnvTags = serde_json::from_str(&env_two_arms()).expect("parse env tags");
        let spec: ModelSpec = serde_json::from_str(&custom).expect("parse model spec");
        let adapter =
            resolve(&tags, &space(TWO_POS), &space(ACTION_SPACE), &spec, true).expect("resolves");
        assert_eq!(adapter.sources(), None);
    }

    #[test]
    fn a_named_part_binds_only_its_leaf() {
        let adapter = do_resolve(
            &env_two_arms(),
            TWO_POS,
            ACTION_SPACE,
            &model_part(Some("right_arm")),
        )
        .expect("resolves");
        let [crate::plans::ObsPlan::State(plan)] = adapter.obs_plans.as_slice() else {
            panic!("expected one state plan, got {:?}", adapter.obs_plans);
        };
        let [piece] = plan.pieces.as_slice() else {
            panic!("expected one piece, got {:?}", plan.pieces);
        };
        assert_eq!(piece.source.to_string(), "r");
        assert_eq!(piece.part.as_deref(), Some("right_arm"));
        assert_eq!(piece.dim, Some(3));
        assert!(
            adapter.advisories().is_empty(),
            "{:?}",
            adapter.advisories()
        );
    }

    #[test]
    fn no_part_against_several_parts_is_missing_role_naming_them() {
        let err = do_resolve(&env_two_arms(), TWO_POS, ACTION_SPACE, &model_part(None))
            .expect_err("ambiguous");
        assert_eq!(err.code, ErrorCode::MissingRole);
        assert!(
            err.message
                .contains(r#"under parts ["left_arm", "right_arm"]; declare part="#),
            "got: {}",
            err.message
        );
        let optional = format!(
            r#"{{"input":{{"s":{{"type":"state","components":[{{"role":"proprio/eef_pos","dim":3,"optional":true}}]}}}},"output":{ACTION_OUT}}}"#
        );
        let err = do_resolve(&env_two_arms(), TWO_POS, ACTION_SPACE, &optional).expect_err("err");
        assert_eq!(err.code, ErrorCode::MissingRole);
    }

    #[test]
    fn no_part_against_one_part_rebinds_with_an_info() {
        let adapter = do_resolve(
            &env_one_arm("left_arm"),
            ONE_POS,
            ACTION_SPACE,
            &model_part(None),
        )
        .expect("resolves");
        let notes = adapter.advisories();
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert_eq!(notes[0].severity, AdvisorySeverity::Info);
        assert!(
            notes[0]
                .message
                .contains(r#"declares it only under part "left_arm"; bound to that leaf"#),
            "{}",
            notes[0].message
        );
        assert!(
            adapter.describe().contains("l[:3]#left_arm"),
            "got:\n{}",
            adapter.describe()
        );
        assert!(!adapter.describe().contains("dropped:"));
    }

    #[test]
    fn a_named_part_never_rebinds() {
        let err = do_resolve(
            &env_one_arm("left_arm"),
            ONE_POS,
            ACTION_SPACE,
            &model_part(Some("torso")),
        )
        .expect_err("missing");
        assert_eq!(err.code, ErrorCode::MissingRole);
        assert!(
            err.message.contains(r#"(part "torso")"#)
                && err.message.contains(r#"["proprio/eef_pos#left_arm"]"#),
            "got: {}",
            err.message
        );
        let optional = format!(
            r#"{{"input":{{"s":{{"type":"state","components":[{{"role":"proprio/eef_pos","dim":3,"part":"torso","optional":true}}]}}}},"output":{ACTION_OUT}}}"#
        );
        let adapter =
            do_resolve(&env_one_arm("left_arm"), ONE_POS, ACTION_SPACE, &optional).expect("fills");
        assert!(
            adapter.describe().contains("zeros(3)#torso"),
            "got:\n{}",
            adapter.describe()
        );
    }

    #[test]
    fn an_unknown_kind_prefix_parses_and_fails_at_resolve() {
        let model = format!(
            r#"{{"input":{{"s":{{"type":"state","components":[{{"role":"audio/mic","dim":3}}]}}}},"output":{ACTION_OUT}}}"#
        );
        let err =
            do_resolve(&env_one_arm("left_arm"), ONE_POS, ACTION_SPACE, &model).expect_err("err");
        assert_eq!(err.code, ErrorCode::UnsupportedKind);
        assert!(
            err.message.contains(r#"model input "s""#)
                && err.message.contains("kind this core does not define")
                && err.message.contains("upgrade the runtime"),
            "{}",
            err.message
        );
        let env = format!(
            r#"{{"observation":{{"l":{{"type":"state","role":"audio/mic"}}}},"action":{ACTION_TAGS}}}"#
        );
        let err = do_resolve(&env, ONE_POS, ACTION_SPACE, &model_part(None)).expect_err("err");
        assert_eq!(err.code, ErrorCode::InvalidTag);
        let escaped = format!(
            r#"{{"observation":{{"l":{{"type":"state","role":"x/mic"}}}},"action":{ACTION_TAGS}}}"#
        );
        let model = format!(
            r#"{{"input":{{"s":{{"type":"state","components":[{{"role":"x/mic","dim":3}}]}}}},"output":{ACTION_OUT}}}"#
        );
        do_resolve(&escaped, ONE_POS, ACTION_SPACE, &model).expect("x/ escapes");
    }

    #[test]
    fn an_action_role_split_by_part_binds_per_arm() {
        let env = r#"{"observation":{"l":{"type":"state","role":"proprio/eef_pos","part":"left_arm"}},
            "action":{"components":[
                {"role":"action/joint_pos","dim":2,"part":"left_arm"},
                {"role":"action/joint_pos","dim":2,"part":"right_arm"}]}}"#;
        let model = r#"{"input":{"s":{"type":"state","components":[{"role":"proprio/eef_pos","dim":3,"part":"left_arm"}]}},
            "output":{"components":[
                {"role":"action/joint_pos","dim":2,"part":"right_arm"},
                {"role":"action/joint_pos","dim":2,"part":"left_arm"}]}}"#;
        let action_space = r#"{"kind":"box","shape":[4],"dtype":"float32"}"#;
        let adapter = do_resolve(env, ONE_POS, action_space, model).expect("resolves");
        let described = adapter.describe();
        assert!(
            described.contains(r##""action/joint_pos" <- model[2:4]#left_arm"##)
                && described.contains(r##""action/joint_pos" <- model[0:2]#right_arm"##),
            "got:\n{described}"
        );
        let env_bare = r#"{"observation":{"l":{"type":"state","role":"proprio/eef_pos","part":"left_arm"}},
            "action":{"components":[{"role":"action/joint_pos","dim":2}]}}"#;
        let model_one = r#"{"input":{"s":{"type":"state","components":[{"role":"proprio/eef_pos","dim":3,"part":"left_arm"}]}},
            "output":{"components":[{"role":"action/joint_pos","dim":2,"part":"left_arm"}]}}"#;
        let adapter = do_resolve(
            env_bare,
            ONE_POS,
            r#"{"kind":"box","shape":[2],"dtype":"float32"}"#,
            model_one,
        )
        .expect("resolves");
        assert!(
            adapter.advisories().iter().any(|note| note
                .message
                .contains(r#"env action: role "action/joint_pos" declares no part"#)),
            "{:?}",
            adapter.advisories()
        );
        let err = do_resolve(
            env_bare,
            ONE_POS,
            r#"{"kind":"box","shape":[2],"dtype":"float32"}"#,
            model,
        )
        .expect_err("ambiguous");
        assert_eq!(err.code, ErrorCode::MissingRole);
        assert!(err.message.contains("declare part="), "{}", err.message);
    }

    #[test]
    fn a_custom_part_binds_on_exact_agreement_with_no_advisory() {
        for part in ["franka", "x/franka"] {
            let adapter = do_resolve(
                &env_one_arm(part),
                ONE_POS,
                ACTION_SPACE,
                &model_part(Some(part)),
            )
            .expect("resolves on exact agreement");
            assert!(
                adapter.advisories().is_empty(),
                "{:?}",
                adapter.advisories()
            );
            assert!(!adapter.describe().contains("dropped:"));
        }
    }

    #[test]
    fn a_parted_camera_follows_the_same_rules() {
        let env = format!(
            r#"{{"observation":{{"cam":{{"type":"image","role":"image/wrist","part":"left_arm"}}}},"action":{ACTION_TAGS}}}"#
        );
        let obs = r#"{"kind":"dict","dtype":"unspecified","keys":["cam"],"children":[
            {"kind":"box","shape":[4,4,3],"dtype":"uint8"}]}"#;
        let model = format!(
            r#"{{"input":{{"pixels":{{"type":"image","role":"image/wrist"}}}},"output":{ACTION_OUT}}}"#
        );
        let adapter = do_resolve(&env, obs, ACTION_SPACE, &model).expect("rebinds by part");
        assert!(
            adapter
                .describe()
                .contains(r##"<- image "cam"#left_arm ("##),
            "{}",
            adapter.describe()
        );
        assert!(
            adapter
                .advisories()
                .iter()
                .all(|note| note.severity == AdvisorySeverity::Info),
            "{:?}",
            adapter.advisories()
        );
        let model = format!(
            r#"{{"input":{{"pixels":{{"type":"image","role":"image/primary","part":"head"}}}},"output":{ACTION_OUT}}}"#
        );
        let err = do_resolve(&env, obs, ACTION_SPACE, &model).expect_err("no rebind");
        assert_eq!(err.code, ErrorCode::MissingRole);
    }
}

mod labels {
    use std::collections::BTreeMap;

    use crate::apply::{NoCustoms, Value};
    use crate::error::ErrorCode;
    use crate::resolve::resolve;
    use crate::space_view::SpaceView;
    use crate::spec::{EnvTags, ModelSpec};

    const GO2_JOINTS: [&str; 12] = [
        "FR_hip_joint",
        "FR_thigh_joint",
        "FR_calf_joint",
        "FL_hip_joint",
        "FL_thigh_joint",
        "FL_calf_joint",
        "RR_hip_joint",
        "RR_thigh_joint",
        "RR_calf_joint",
        "RL_hip_joint",
        "RL_thigh_joint",
        "RL_calf_joint",
    ];

    const ISAAC: [usize; 12] = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8];

    fn labels(order: &[usize]) -> String {
        let names: Vec<String> = order
            .iter()
            .map(|&i| format!("{:?}", GO2_JOINTS[i]))
            .collect();
        format!("[{}]", names.join(","))
    }

    fn sdk() -> String {
        labels(&(0..12).collect::<Vec<_>>())
    }

    fn space(json: &str) -> SpaceView {
        serde_json::from_str(json).expect("parse space")
    }

    fn go2_env(actuator_extra: &str) -> String {
        let sdk = sdk();
        format!(
            r#"{{"observation":{{
                "joint_pos":{{"type":"state","role":"proprio/joint_pos","labels":{sdk}}},
                "joint_vel":{{"type":"state","role":"proprio/joint_vel","labels":{sdk}}}}},
                "action":{{"components":[{{"role":"action/joint_pos","dim":12,"labels":{sdk}{actuator_extra}}}]}}}}"#
        )
    }

    const GO2_OBS: &str = r#"{"kind":"dict","dtype":"unspecified","keys":["joint_pos","joint_vel"],"children":[
        {"kind":"box","shape":[12],"dtype":"float32"},
        {"kind":"box","shape":[12],"dtype":"float32"}]}"#;
    const GO2_ACT: &str = r#"{"kind":"box","shape":[12],"dtype":"float32"}"#;

    fn go2_model(model_labels: Option<&str>) -> String {
        let labels = model_labels.map_or(String::new(), |labels| format!(r#","labels":{labels}"#));
        let dim = if model_labels.is_some() {
            ""
        } else {
            r#","dim":12"#
        };
        format!(
            r#"{{"input":{{"obs":{{"type":"state","components":[
                {{"role":"proprio/joint_pos"{dim}{labels},"axis_offset":[0.0,-0.8,1.5,0.0,-0.8,1.5,0.0,-0.8,1.5,0.0,-0.8,1.5]}},
                {{"role":"proprio/joint_vel"{dim}{labels},"scale":0.05}}]}}}},
                "output":{{"components":[{{"role":"action/joint_pos","dim":12{labels},
                    "axis_scale":[0.125,0.25,0.25,0.125,0.25,0.25,0.125,0.25,0.25,0.125,0.25,0.25],
                    "axis_offset":[0.0,0.8,-1.5,0.0,0.8,-1.5,0.0,0.8,-1.5,0.0,0.8,-1.5]}}]}}}}"#
        )
    }

    fn do_resolve(
        env: &str,
        model: &str,
    ) -> Result<crate::plans::Binding, crate::error::AdapterResolutionError> {
        let tags: EnvTags = serde_json::from_str(env).expect("parse env tags");
        let spec: ModelSpec = serde_json::from_str(model).expect("parse model spec");
        resolve(&tags, &space(GO2_OBS), &space(GO2_ACT), &spec, false)
    }

    fn tensor(values: &[f32]) -> Value {
        Value::Tensor(crate::apply::value::tensor_from_f32(
            vec![values.len() as i64],
            values,
        ))
    }

    #[test]
    fn an_isaac_order_model_resolves_to_the_permutation_on_both_sides() {
        let adapter =
            do_resolve(&go2_env(""), &go2_model(Some(&labels(&ISAAC)))).expect("resolves");
        let described = adapter.describe();
        assert!(
            described.contains("joint_pos perm[3,4,5,0,1,2,9,10,11,6,7,8] (+[FL_hip_joint:0.0,FL_thigh_joint:-0.8,FL_calf_joint:1.5,")
                && described.contains("joint_vel perm[3,4,5,0,1,2,9,10,11,6,7,8] (*0.05)")
                && described.contains(
                    "\"action/joint_pos\" <- model[0:12] (model *[FL_hip_joint:0.125,FL_thigh_joint:0.25,FL_calf_joint:0.25,"
                )
                && described.ends_with("]) perm[3,4,5,0,1,2,9,10,11,6,7,8]"),
            "got:\n{described}"
        );
        assert!(
            adapter.advisories().is_empty(),
            "{:?}",
            adapter.advisories()
        );
        let mut raw: BTreeMap<String, Value> = BTreeMap::new();
        let sdk_values: Vec<f32> = (0..12).map(|i| i as f32).collect();
        raw.insert("joint_pos".to_owned(), tensor(&sdk_values));
        raw.insert("joint_vel".to_owned(), tensor(&sdk_values));
        let Value::Map(payload) =
            crate::apply::transform_obs(&adapter, &raw, &NoCustoms).expect("apply")
        else {
            panic!("expected a map");
        };
        let Value::Tensor(obs) = &payload["obs"] else {
            panic!("expected a tensor");
        };
        let obs = crate::apply::value::to_f32_vec(obs);
        let expected_pos: Vec<f32> = ISAAC
            .iter()
            .enumerate()
            .map(|(i, &j)| sdk_values[j] + [0.0, -0.8, 1.5][i % 3])
            .collect();
        for (got, want) in obs[..12].iter().zip(&expected_pos) {
            assert!((got - want).abs() < 1e-6, "{obs:?}");
        }
        assert!((obs[12] - 3.0 * 0.05).abs() < 1e-6, "{obs:?}");
        let action = crate::apply::transform_action(&adapter, &tensor(&[1.0; 12])).expect("apply");
        let action = crate::apply::value::to_f32_vec(&action);
        let expected_act: Vec<f32> = (0..12)
            .map(|j| [0.125, 0.25, 0.25][j % 3] + [0.0, 0.8, -1.5][j % 3])
            .collect();
        for (got, want) in action.iter().zip(&expected_act) {
            assert!((got - want).abs() < 1e-6, "{action:?}");
        }
    }

    #[test]
    fn an_sdk_order_model_is_the_identity() {
        let adapter = do_resolve(&go2_env(""), &go2_model(Some(&sdk()))).expect("resolves");
        let [crate::plans::ObsPlan::State(plan)] = adapter.obs_plans.as_slice() else {
            panic!("expected one state plan, got {:?}", adapter.obs_plans);
        };
        let sdk_labels: Vec<String> = GO2_JOINTS.iter().map(|&name| name.to_owned()).collect();
        assert_eq!(plan.pieces.len(), 2);
        for piece in &plan.pieces {
            assert_eq!(piece.gather, None, "{piece:?}");
            assert_eq!(piece.labels.as_ref(), Some(&sdk_labels), "{piece:?}");
        }
        for segment in &adapter.action_plan.segments {
            assert_eq!(segment.scatter, None, "{segment:?}");
        }
        assert!(
            adapter.advisories().is_empty(),
            "{:?}",
            adapter.advisories()
        );
    }

    #[test]
    fn model_only_labels_are_a_mismatch_and_env_only_labels_are_silent() {
        let unlabeled_env = r#"{"observation":{
                "joint_pos":{"type":"state","role":"proprio/joint_pos"},
                "joint_vel":{"type":"state","role":"proprio/joint_vel"}},
                "action":{"components":[{"role":"action/joint_pos","dim":12}]}}"#;
        let err = do_resolve(unlabeled_env, &go2_model(Some(&sdk()))).expect_err("model-only");
        assert_eq!(err.code, ErrorCode::LabelMismatch);
        assert!(
            err.message.contains("the env leaf declares none"),
            "{}",
            err.message
        );
        let adapter = do_resolve(&go2_env(""), &go2_model(None)).expect("env-only labels resolve");
        let described = adapter.describe();
        assert!(
            described.contains("joint_pos[:12] (+[FR_hip_joint:0.0,FR_thigh_joint:-0.8,")
                && described.contains("(model *[FR_hip_joint:0.125,"),
            "got:\n{described}"
        );
        assert!(
            adapter.advisories().is_empty(),
            "{:?}",
            adapter.advisories()
        );
    }

    #[test]
    fn a_subset_of_the_env_labels_is_a_mismatch_on_either_side() {
        let front = labels(&[3, 4, 5, 0, 1, 2]);
        let model = format!(
            r#"{{"input":{{"obs":{{"type":"state","components":[{{"role":"proprio/joint_pos","labels":{front}}}]}}}},
                "output":{{"components":[{{"role":"action/joint_pos","dim":12}}]}}}}"#
        );
        let err = do_resolve(&go2_env(""), &model).expect_err("observation subset");
        assert_eq!(err.code, ErrorCode::LabelMismatch);
        assert!(
            err.message
                .contains(r#"the model input lacks ["RR_hip_joint""#)
                && !err.message.contains("the env leaf lacks"),
            "{}",
            err.message
        );
        let model = format!(
            r#"{{"input":{{"obs":{{"type":"state","components":[{{"role":"proprio/joint_pos","dim":12}}]}}}},
                "output":{{"components":[{{"role":"action/joint_pos","dim":6,"labels":{front}}}]}}}}"#
        );
        let env = go2_env(r#","optional":true,"fill":0.5"#);
        let err = do_resolve(&env, &model).expect_err("action subset, even optional");
        assert_eq!(err.code, ErrorCode::LabelMismatch);
        assert!(
            err.message.contains(r#"the model lacks ["RR_hip_joint""#),
            "{}",
            err.message
        );
    }

    #[test]
    fn a_label_the_env_lacks_is_a_mismatch_even_when_the_part_is_optional() {
        let mut model_labels: Vec<String> = GO2_JOINTS
            .iter()
            .map(|label| format!("{label:?}"))
            .collect();
        model_labels[1] = r#""FR_shin""#.to_owned();
        let model_labels = format!("[{}]", model_labels.join(","));
        for optional in ["", r#","optional":true"#] {
            let model = format!(
                r#"{{"input":{{"obs":{{"type":"state","components":[{{"role":"proprio/joint_pos","labels":{model_labels}{optional}}}]}}}},
                    "output":{{"components":[{{"role":"action/joint_pos","dim":12}}]}}}}"#
            );
            let err = do_resolve(&go2_env(""), &model).expect_err("mismatched label");
            assert_eq!(err.code, ErrorCode::LabelMismatch);
            assert!(
                err.message.contains(r#"the env leaf lacks ["FR_shin"]"#)
                    && err
                        .message
                        .contains(r#"the model input lacks ["FR_thigh_joint"]"#),
                "{}",
                err.message
            );
        }
    }

    #[test]
    fn a_three_cycle_of_custom_labels_permutes_each_direction_the_right_way() {
        let env = r#"{"observation":{"q":{"type":"state","role":"proprio/joint_pos","labels":["tail_a","tail_b","tail_c"]}},
            "action":{"components":[{"role":"action/joint_pos","dim":3,"labels":["tail_a","tail_b","tail_c"]}]}}"#;
        let model = r#"{"input":{"q":{"type":"state","components":[{"role":"proprio/joint_pos","labels":["tail_b","tail_c","tail_a"]}]}},
            "output":{"components":[{"role":"action/joint_pos","dim":3,"labels":["tail_b","tail_c","tail_a"]}]}}"#;
        let tags: EnvTags = serde_json::from_str(env).expect("parse env tags");
        let spec: ModelSpec = serde_json::from_str(model).expect("parse model spec");
        let obs = space(
            r#"{"kind":"dict","dtype":"unspecified","keys":["q"],"children":[{"kind":"box","shape":[3],"dtype":"float32"}]}"#,
        );
        let act = space(r#"{"kind":"box","shape":[3],"dtype":"float32"}"#);
        let adapter = resolve(&tags, &obs, &act, &spec, false).expect("resolves");
        assert!(
            adapter.advisories().is_empty(),
            "{:?}",
            adapter.advisories()
        );
        let described = adapter.describe();
        assert!(
            described.contains("q perm[1,2,0]") && described.ends_with("perm[2,0,1]"),
            "got:\n{described}"
        );
        let mut raw: BTreeMap<String, Value> = BTreeMap::new();
        raw.insert("q".to_owned(), tensor(&[10.0, 20.0, 30.0]));
        let Value::Map(payload) =
            crate::apply::transform_obs(&adapter, &raw, &NoCustoms).expect("apply")
        else {
            panic!("expected a map");
        };
        let Value::Tensor(q) = &payload["q"] else {
            panic!("expected a tensor");
        };
        assert_eq!(crate::apply::value::to_f32_vec(q), vec![20.0, 30.0, 10.0]);
        let action =
            crate::apply::transform_action(&adapter, &tensor(&[20.0, 30.0, 10.0])).expect("apply");
        assert_eq!(
            crate::apply::value::to_f32_vec(&action),
            vec![10.0, 20.0, 30.0]
        );
    }

    #[test]
    fn a_per_axis_vector_must_match_the_resolved_width() {
        let model = r#"{"input":{"obs":{"type":"state","components":[{"role":"proprio/joint_pos","dim":12,"axis_scale":[1.0,2.0]}]}},
            "output":{"components":[{"role":"action/joint_pos","dim":12}]}}"#;
        let err = do_resolve(&go2_env(""), model).expect_err("short vector");
        assert_eq!(err.code, ErrorCode::DimMismatch);
        assert!(
            err.message
                .contains("axis_scale has 2 values but the resolved width is 12"),
            "{}",
            err.message
        );
        let model = r#"{"input":{"obs":{"type":"state","components":[{"role":"proprio/joint_pos","dim":12}]}},
            "output":{"components":[{"role":"action/joint_pos","dim":12}]}}"#;
        let tags: EnvTags = serde_json::from_str(&go2_env("")).unwrap();
        let mut spec: ModelSpec = serde_json::from_str(model).unwrap();
        spec.output.components[0].axis_offset = Some(vec![1.0]);
        let err = resolve(&tags, &space(GO2_OBS), &space(GO2_ACT), &spec, false)
            .expect_err("short vector");
        assert_eq!(err.code, ErrorCode::DimMismatch);
        assert!(
            err.message.contains("the model's axis_offset has 1 values"),
            "{}",
            err.message
        );
    }

    #[test]
    fn unfamiliar_env_labels_resolve_silently() {
        let env = r#"{"observation":{"j":{"type":"state","role":"proprio/joint_pos","labels":["j0","j1"]}},
            "action":{"components":[{"role":"action/joint_pos","dim":12}]}}"#;
        let obs = r#"{"kind":"dict","dtype":"unspecified","keys":["j"],"children":[{"kind":"box","shape":[2],"dtype":"float32"}]}"#;
        let model = r#"{"input":{"obs":{"type":"state","components":[{"role":"proprio/joint_pos","dim":2}]}},
            "output":{"components":[{"role":"action/joint_pos","dim":12}]}}"#;
        let tags: EnvTags = serde_json::from_str(env).unwrap();
        let spec: ModelSpec = serde_json::from_str(model).unwrap();
        let adapter = resolve(&tags, &space(obs), &space(GO2_ACT), &spec, false).expect("resolves");
        assert!(
            adapter.advisories().is_empty(),
            "{:?}",
            adapter.advisories()
        );
    }

    fn go2_body_env(base_quat: &str) -> String {
        let sdk = sdk();
        format!(
            r#"{{"observation":{{
                "ang_vel":{{"type":"state","role":"proprio/base_ang_vel","frame":"robot_base","provenance":"sensed","range":[-20.0,20.0]}},
                {base_quat},
                "command":{{"type":"state","role":"command/base_vel","frame":"robot_base","range":[-3.0,3.0]}},
                "joint_pos":{{"type":"state","role":"proprio/joint_pos","labels":{sdk},"provenance":"sensed"}},
                "joint_vel":{{"type":"state","role":"proprio/joint_vel","labels":{sdk},"provenance":"sensed","range":[-30.0,30.0]}}}},
                "action":{{"components":[{{"role":"action/joint_pos","dim":12,"labels":{sdk}}}]}}}}"#
        )
    }

    const GO2_BODY_QUAT: &str = r#""base_quat":{"type":"state","role":"proprio/base_rot","encoding":"quat_wxyz","frame":"world","provenance":"sensed"}"#;

    fn go2_body_obs(keys: &[&str]) -> String {
        let children: Vec<&str> = keys
            .iter()
            .map(|key| match *key {
                "joint_pos" | "joint_vel" => r#"{"kind":"box","shape":[12],"dtype":"float32"}"#,
                "base_quat" | "base_quat_est" => r#"{"kind":"box","shape":[4],"dtype":"float32"}"#,
                _ => r#"{"kind":"box","shape":[3],"dtype":"float32"}"#,
            })
            .collect();
        let keys: Vec<String> = keys.iter().map(|key| format!("{key:?}")).collect();
        format!(
            r#"{{"kind":"dict","dtype":"unspecified","keys":[{}],"children":[{}]}}"#,
            keys.join(","),
            children.join(",")
        )
    }

    fn go2_body_model(provenance: &str) -> String {
        let sdk = sdk();
        format!(
            r#"{{"input":{{"obs":{{"type":"state","clip":[-100.0,100.0],"components":[
                {{"role":"proprio/base_ang_vel","frame":"robot_base","scale":0.25}},
                {{"role":"proprio/base_rot","encoding":"gravity_xyz","frame":"world"{provenance}}},
                {{"role":"command/base_vel","frame":"robot_base"}},
                {{"role":"proprio/joint_pos","labels":{sdk},"axis_offset":[0.0,-0.8,1.5,0.0,-0.8,1.5,0.0,-0.8,1.5,0.0,-0.8,1.5]}},
                {{"role":"proprio/joint_vel","labels":{sdk},"scale":0.05}}]}}}},
                "output":{{"components":[{{"role":"action/joint_pos","dim":12,"labels":{sdk},
                    "axis_scale":[0.125,0.25,0.25,0.125,0.25,0.25,0.125,0.25,0.25,0.125,0.25,0.25],
                    "axis_offset":[0.0,0.8,-1.5,0.0,0.8,-1.5,0.0,0.8,-1.5,0.0,0.8,-1.5]}}]}}}}"#
        )
    }

    #[test]
    fn the_go2_body_resolves_to_a_33_wide_clamped_observation_reading_gravity() {
        let tags: EnvTags = serde_json::from_str(&go2_body_env(GO2_BODY_QUAT)).unwrap();
        let spec: ModelSpec = serde_json::from_str(&go2_body_model("")).unwrap();
        let obs = go2_body_obs(&["ang_vel", "base_quat", "command", "joint_pos", "joint_vel"]);
        let adapter =
            resolve(&tags, &space(&obs), &space(GO2_ACT), &spec, false).expect("resolves");
        let described = adapter.describe();
        assert!(
            described.contains(
                "concat(ang_vel (*0.25)@robot_base#sensed, base_quat (quat_wxyz->gravity_xyz)@world#sensed, command@robot_base, joint_pos[:12] (+[FR_hip_joint:0.0,"
            ) && described.contains("#sensed, joint_vel[:12] (*0.05)#sensed) clip[-100.0,100.0]\n"),
            "got:\n{described}"
        );
        assert!(
            adapter.advisories().is_empty(),
            "{:?}",
            adapter.advisories()
        );
        let crate::plans::ObsPlan::State(plan) = &adapter.obs_plans[0] else {
            panic!("expected a state plan");
        };
        assert_eq!(plan.native_width, Some(33));
        let mut raw: BTreeMap<String, Value> = BTreeMap::new();
        raw.insert("ang_vel".to_owned(), tensor(&[4.0, 0.0, 0.0]));
        raw.insert("base_quat".to_owned(), tensor(&[1.0, 0.0, 0.0, 0.0]));
        raw.insert("command".to_owned(), tensor(&[0.5, 0.0, 0.0]));
        let mut joints = vec![0.0; 12];
        joints[0] = 1.0e6;
        raw.insert("joint_pos".to_owned(), tensor(&joints));
        raw.insert("joint_vel".to_owned(), tensor(&[0.0; 12]));
        let Value::Map(payload) =
            crate::apply::transform_obs(&adapter, &raw, &NoCustoms).expect("apply")
        else {
            panic!("expected a map");
        };
        let Value::Tensor(obs) = &payload["obs"] else {
            panic!("expected a tensor");
        };
        let obs = crate::apply::value::to_f32_vec(obs);
        assert_eq!(obs.len(), 33);
        assert_eq!(&obs[..3], &[1.0, 0.0, 0.0]);
        assert_eq!(&obs[3..6], &[0.0, 0.0, -1.0]);
        assert_eq!(&obs[6..9], &[0.5, 0.0, 0.0]);
        assert_eq!(obs[9], 100.0);
        assert!((obs[10] + 0.8).abs() < 1e-6, "{obs:?}");
    }

    fn go2_full_model(previous: &str) -> String {
        go2_body_model("").replacen(
            r#""scale":0.05}]}"#,
            &format!(r#""scale":0.05}},{previous}]}}"#),
            1,
        )
    }

    const PREVIOUS: &str = r#"{"role":"action/joint_pos","source":"action"}"#;

    fn go2_full_resolve(
        env: &str,
        previous: &str,
    ) -> Result<crate::plans::Binding, crate::error::AdapterResolutionError> {
        let tags: EnvTags = serde_json::from_str(env).unwrap();
        let spec: ModelSpec = serde_json::from_str(&go2_full_model(previous)).unwrap();
        let obs = go2_body_obs(&["ang_vel", "base_quat", "command", "joint_pos", "joint_vel"]);
        resolve(&tags, &space(&obs), &space(GO2_ACT), &spec, false)
    }

    fn go2_body_raw() -> BTreeMap<String, Value> {
        let mut raw: BTreeMap<String, Value> = BTreeMap::new();
        raw.insert("ang_vel".to_owned(), tensor(&[4.0, 0.0, 0.0]));
        raw.insert("base_quat".to_owned(), tensor(&[1.0, 0.0, 0.0, 0.0]));
        raw.insert("command".to_owned(), tensor(&[0.5, 0.0, 0.0]));
        raw.insert("joint_pos".to_owned(), tensor(&[0.0; 12]));
        raw.insert("joint_vel".to_owned(), tensor(&[0.0; 12]));
        raw
    }

    fn assembled(
        adapter: &crate::plans::Binding,
        buffers: &mut crate::stateful::FrameBuffers,
        step: i64,
    ) -> Vec<f32> {
        let payload = crate::stateful::assemble_obs(
            adapter,
            &go2_body_raw(),
            "ep",
            step,
            buffers,
            &NoCustoms,
            &crate::stateful::NoEncodings,
        )
        .expect("assemble");
        let Value::Map(payload) = payload else {
            panic!("expected a map");
        };
        let Value::Tensor(obs) = &payload["obs"] else {
            panic!("expected a tensor");
        };
        crate::apply::value::to_f32_vec(obs)
    }

    #[test]
    fn the_previous_action_completes_the_go2_observation_at_45_wide() {
        let adapter = go2_full_resolve(&go2_body_env(GO2_BODY_QUAT), PREVIOUS).expect("resolves");
        let described = adapter.describe();
        assert!(
            described.contains(
                "joint_vel[:12] (*0.05)#sensed, previous action/joint_pos (fill 0.0)) clip[-100.0,100.0]\n"
            ),
            "got:\n{described}"
        );
        assert!(
            adapter.advisories().is_empty(),
            "{:?}",
            adapter.advisories()
        );
        assert_eq!(adapter.history_keys(), vec!["obs".to_owned()]);
        assert!(adapter.reads_previous_action() && adapter.holds_history());
        assert!(adapter.history_windows().is_empty());
        let crate::plans::ObsPlan::State(plan) = &adapter.obs_plans[0] else {
            panic!("expected a state plan");
        };
        assert_eq!(plan.native_width, Some(45));
        let Value::Map(payload) =
            crate::apply::transform_obs(&adapter, &go2_body_raw(), &NoCustoms).expect("apply")
        else {
            panic!("expected a map");
        };
        let Value::Tensor(obs) = &payload["obs"] else {
            panic!("expected a tensor");
        };
        assert_eq!(&crate::apply::value::to_f32_vec(obs)[33..], &[0.0; 12]);
        let mut buffers = crate::stateful::FrameBuffers::new();
        assert_eq!(&assembled(&adapter, &mut buffers, 0)[33..], &[0.0; 12]);
        let raw: Vec<f32> = (0..12).map(|i| 0.1 * i as f32).collect();
        crate::stateful::record_action(&adapter, &tensor(&raw), &mut buffers, "ep", 0)
            .expect("record");
        let obs = assembled(&adapter, &mut buffers, 1);
        assert_eq!(obs.len(), 45);
        assert_eq!(&obs[33..], raw.as_slice());
    }

    #[test]
    fn a_previous_action_part_permutes_the_actuator_axes_by_label() {
        let isaac = labels(&ISAAC);
        let previous = format!(
            r#"{{"role":"action/joint_pos","source":"action","labels":{isaac},"fill":0.5}}"#
        );
        let adapter = go2_full_resolve(&go2_body_env(GO2_BODY_QUAT), &previous).expect("resolves");
        assert!(
            adapter.describe().contains(
                "previous action/joint_pos perm[3,4,5,0,1,2,9,10,11,6,7,8] (fill 0.5)) clip"
            ),
            "got:\n{}",
            adapter.describe()
        );
        let mut buffers = crate::stateful::FrameBuffers::new();
        assert_eq!(&assembled(&adapter, &mut buffers, 0)[33..], &[0.5; 12]);
        let raw: Vec<f32> = (0..12).map(|i| i as f32).collect();
        crate::stateful::record_action(&adapter, &tensor(&raw), &mut buffers, "ep", 0)
            .expect("record");
        let expected: Vec<f32> = ISAAC.iter().map(|&i| i as f32).collect();
        assert_eq!(
            &assembled(&adapter, &mut buffers, 1)[33..],
            expected.as_slice()
        );
        let err = go2_full_resolve(
            &go2_body_env(GO2_BODY_QUAT),
            r#"{"role":"action/joint_pos","source":"action","labels":["FR_hip_joint","FR_shin"]}"#,
        )
        .expect_err("missing label");
        assert_eq!(err.code, ErrorCode::LabelMismatch);
        assert!(
            err.message.contains(r#"the actuator lacks ["FR_shin"]"#),
            "{}",
            err.message
        );
    }

    #[test]
    fn a_previous_action_part_binds_only_the_models_own_actuator() {
        let env = go2_body_env(GO2_BODY_QUAT);
        let err = go2_full_resolve(&env, r#"{"role":"action/gripper","source":"action"}"#)
            .expect_err("no actuator");
        assert_eq!(err.code, ErrorCode::MissingRole);
        assert!(
            err.message.contains(
                r#"reads the previous action for role "action/gripper" but no actuator emits it"#
            ),
            "{}",
            err.message
        );
        let err = go2_full_resolve(
            &env,
            r#"{"role":"action/joint_pos","source":"action","dim":6}"#,
        )
        .expect_err("dim");
        assert_eq!(err.code, ErrorCode::DimMismatch);
        assert!(
            err.message
                .contains("declares dim 6 but the actuator emits 12"),
            "{}",
            err.message
        );
        let env = env.replacen(
            r#""role":"command/base_vel""#,
            r#""role":"action/base_vel""#,
            1,
        );
        let err = go2_full_resolve(&env, PREVIOUS).expect_err("action role on an observation");
        assert_eq!(err.code, ErrorCode::ActionRoleOnObservation);
        assert!(
            err.message.contains(
                r#"observation "command" declares role "action/base_vel", an action kind"#
            ),
            "{}",
            err.message
        );
    }

    #[test]
    fn a_sim_publishing_base_rot_twice_needs_the_model_to_pin_a_provenance() {
        let two = format!(
            r#"{GO2_BODY_QUAT}, "base_quat_est":{{"type":"state","role":"proprio/base_rot","encoding":"quat_wxyz","frame":"world","provenance":"estimated"}}"#
        );
        let truth = GO2_BODY_QUAT.replace("sensed", "privileged");
        let two = two.replacen(GO2_BODY_QUAT, &truth, 1);
        let tags: EnvTags = serde_json::from_str(&go2_body_env(&two)).unwrap();
        let obs = go2_body_obs(&[
            "ang_vel",
            "base_quat",
            "base_quat_est",
            "command",
            "joint_pos",
            "joint_vel",
        ]);
        let spec: ModelSpec = serde_json::from_str(&go2_body_model("")).unwrap();
        let err =
            resolve(&tags, &space(&obs), &space(GO2_ACT), &spec, false).expect_err("ambiguous");
        assert_eq!(err.code, ErrorCode::Ambiguous);
        assert!(
            err.message
                .contains(r#"under provenances ["estimated", "privileged"]"#),
            "{}",
            err.message
        );
        let spec: ModelSpec =
            serde_json::from_str(&go2_body_model(r#","provenance":"estimated""#)).unwrap();
        let adapter = resolve(&tags, &space(&obs), &space(GO2_ACT), &spec, false).expect("pinned");
        assert!(
            adapter
                .describe()
                .contains("base_quat_est (quat_wxyz->gravity_xyz)@world#estimated"),
            "{}",
            adapter.describe()
        );
        assert!(
            adapter.advisories().is_empty(),
            "{:?}",
            adapter.advisories()
        );
        let spec: ModelSpec =
            serde_json::from_str(&go2_body_model(r#","provenance":"sensed""#)).unwrap();
        let err = resolve(&tags, &space(&obs), &space(GO2_ACT), &spec, false).expect_err("neither");
        assert_eq!(err.code, ErrorCode::ProvenanceMismatch);
        assert!(
            err.message.contains(r#"accepts provenance ["sensed"] but the env declares it under ["estimated", "privileged"]"#),
            "{}",
            err.message
        );
    }
}

mod provenance {
    use crate::advisory::AdvisorySeverity;
    use crate::error::ErrorCode;
    use crate::resolve::resolve;
    use crate::space_view::SpaceView;
    use crate::spec::{EnvTags, ModelSpec};

    const OBS: &str = r#"{"kind":"dict","dtype":"unspecified","keys":["rot"],"children":[
        {"kind":"box","shape":[4],"dtype":"float32"}]}"#;
    const ACT: &str = r#"{"kind":"box","shape":[1],"dtype":"float32"}"#;

    fn env(provenance: &str) -> String {
        format!(
            r#"{{"observation":{{"rot":{{"type":"state","role":"proprio/base_rot","encoding":"quat_wxyz"{provenance}}}}},
                "action":{{"components":[{{"role":"action/gripper","dim":1}}]}}}}"#
        )
    }

    fn model(provenance: &str) -> String {
        format!(
            r#"{{"input":{{"s":{{"type":"state","components":[{{"role":"proprio/base_rot","encoding":"quat_wxyz"{provenance}}}]}}}},
                "output":{{"components":[{{"role":"action/gripper","dim":1}}]}}}}"#
        )
    }

    fn do_resolve(
        env: &str,
        model: &str,
    ) -> Result<crate::plans::Binding, crate::error::AdapterResolutionError> {
        let tags: EnvTags = serde_json::from_str(env).expect("parse env tags");
        let spec: ModelSpec = serde_json::from_str(model).expect("parse model spec");
        let obs: SpaceView = serde_json::from_str(OBS).unwrap();
        let act: SpaceView = serde_json::from_str(ACT).unwrap();
        resolve(&tags, &obs, &act, &spec, false)
    }

    fn provenance_of(adapter: &crate::plans::Binding) -> Option<String> {
        let [crate::plans::ObsPlan::State(plan)] = adapter.obs_plans.as_slice() else {
            panic!("expected one state plan, got {:?}", adapter.obs_plans);
        };
        let [piece] = plan.pieces.as_slice() else {
            panic!("expected one piece, got {:?}", plan.pieces);
        };
        piece
            .provenance
            .as_ref()
            .map(|value| value.as_str().to_owned())
    }

    #[test]
    fn agreement_and_env_only_are_silent_and_record_the_value() {
        for model_side in [
            "",
            r#","provenance":"sensed""#,
            r#","provenance":["estimated","sensed"]"#,
        ] {
            let adapter = do_resolve(&env(r#","provenance":"sensed""#), &model(model_side))
                .expect("resolves");
            assert_eq!(
                provenance_of(&adapter).as_deref(),
                Some("sensed"),
                "{model_side}"
            );
            assert!(
                adapter.advisories().is_empty(),
                "{:?}",
                adapter.advisories()
            );
        }
        let adapter = do_resolve(&env(""), &model("")).expect("resolves");
        assert_eq!(provenance_of(&adapter), None);
    }

    #[test]
    fn a_model_only_declaration_is_a_caution() {
        let adapter = do_resolve(&env(""), &model(r#","provenance":["sensed","estimated"]"#))
            .expect("resolves");
        let notes = adapter.advisories();
        assert!(
            notes
                .iter()
                .any(|note| note.severity == AdvisorySeverity::Caution
                    && note.message.contains(
                        r#"declares provenance "sensed|estimated" but the env declares none"#
                    )),
            "{notes:?}"
        );
        assert!(
            adapter.describe().contains("rot#sensed|estimated"),
            "{}",
            adapter.describe()
        );
        assert!(!adapter.describe().contains("dropped:"));
    }

    #[test]
    fn a_disagreement_or_an_unknown_value_is_a_provenance_mismatch() {
        let err = do_resolve(
            &env(r#","provenance":"privileged""#),
            &model(r#","provenance":"sensed""#),
        )
        .expect_err("mismatch");
        assert_eq!(err.code, ErrorCode::ProvenanceMismatch);
        assert!(
            err.message
                .contains(r#"expects provenance ["sensed"] but the env declares "privileged""#),
            "{}",
            err.message
        );
        let err = do_resolve(&env(r#","provenance":"guessed""#), &model("")).expect_err("unknown");
        assert_eq!(err.code, ErrorCode::ProvenanceMismatch);
        assert!(
            err.message.contains("unrecognized provenance \"guessed\""),
            "{}",
            err.message
        );
        let err = do_resolve(
            &env(r#","provenance":"sensed""#),
            &model(r#","provenance":"guessed""#),
        )
        .expect_err("unknown");
        assert_eq!(err.code, ErrorCode::ProvenanceMismatch);
        assert!(
            err.message
                .contains(r#"unrecognized provenance ["guessed"]"#),
            "{}",
            err.message
        );
    }
}

mod projection {
    use crate::error::ErrorCode;
    use crate::resolve::resolve;
    use crate::space_view::SpaceView;
    use crate::spec::{EnvTags, ModelSpec};

    fn resolve_with(
        allow: &str,
    ) -> Result<crate::plans::Binding, crate::error::AdapterResolutionError> {
        let tags: EnvTags = serde_json::from_str(
            r#"{"observation": {"t": {"type": "text", "role": "text/instruction"}},
                "action": {"components": [
                    {"role": "action/delta_eef_pos", "dim": 3},
                    {"role": "action/gripper", "dim": 1}]}}"#,
        )
        .expect("tags");
        let spec: ModelSpec = serde_json::from_str(&format!(
            r#"{{"input": {{"type": "text", "role": "text/instruction"}},
                "output": {{"components": [
                    {{"role": "action/delta_eef_pos", "dim": 3}},
                    {{"role": "action/delta_eef_rot", "dim": 3, "encoding": "axis_angle"}},
                    {{"role": "action/gripper", "dim": 1}}]}}{allow}}}"#
        ))
        .expect("spec");
        let obs: SpaceView = serde_json::from_str(
            r#"{"kind": "dict", "dtype": "unspecified", "keys": ["t"],
                "children": [{"kind": "text", "dtype": "unspecified"}]}"#,
        )
        .expect("obs");
        let action: SpaceView =
            serde_json::from_str(r#"{"kind": "box", "shape": [4], "dtype": "float32"}"#)
                .expect("action");
        resolve(&tags, &obs, &action, &spec, false)
    }

    #[test]
    fn an_unconsumed_model_output_is_refused_unless_drop_action_is_allowed() {
        let refused = resolve_with("").expect_err("refused");
        assert_eq!(refused.code, ErrorCode::MissingRole);
        assert!(
            refused
                .message
                .contains("\"action/delta_eef_rot\" (3 dims) drives no env actuator")
                && refused.message.contains("\"drop_action\""),
            "{}",
            refused.message
        );
        let adapter = resolve_with(r#", "allow": ["drop_action"]"#).expect("allowed");
        assert_eq!(adapter.projections().len(), 1);
        assert!(
            adapter
                .describe()
                .contains("projections:\n  drop_action: model output \"action/delta_eef_rot\" [3, 6) is discarded"),
            "{}",
            adapter.describe()
        );
        let unknown = resolve_with(r#", "allow": ["drop_rot"]"#).expect_err("unknown");
        assert_eq!(unknown.code, ErrorCode::Unsupported);
    }
}

mod convention {
    use crate::apply::value::{Value, tensor_from_f32, to_f32_vec};
    use crate::error::ErrorCode;
    use crate::resolve::resolve;
    use crate::space_view::SpaceView;
    use crate::spec::{EnvTags, ModelSpec};

    fn resolve_pair(
        env_gripper: &str,
        env_pos: &str,
        env_state: &str,
        model_gripper: &str,
        model_pos: &str,
        model_state: &str,
        allow: &str,
    ) -> Result<crate::plans::Binding, crate::error::AdapterResolutionError> {
        let tags: EnvTags = serde_json::from_str(&format!(
            r#"{{"observation": {{"g": {{"type": "state", "role": "proprio/gripper_pos"{env_state}}}}},
                "action": {{"components": [
                    {{"role": "action/delta_eef_pos", "dim": 3{env_pos}}},
                    {{"role": "action/gripper", "dim": 1, "range": [-1.0, 1.0]{env_gripper}}}]}}}}"#
        ))
        .expect("tags");
        let spec: ModelSpec = serde_json::from_str(&format!(
            r#"{{"input": {{"type": "state", "components": [{{"role": "proprio/gripper_pos"{model_state}}}]}},
                "output": {{"components": [
                    {{"role": "action/delta_eef_pos", "dim": 3{model_pos}}},
                    {{"role": "action/gripper", "dim": 1, "range": [-1.0, 1.0]{model_gripper}}}]}}{allow}}}"#
        ))
        .expect("spec");
        let obs: SpaceView = serde_json::from_str(
            r#"{"kind": "dict", "dtype": "unspecified", "keys": ["g"],
                "children": [{"kind": "box", "shape": [2], "dtype": "float32",
                              "low": [0.0, 0.0], "high": [1.0, 1.0]}]}"#,
        )
        .expect("obs");
        let action: SpaceView =
            serde_json::from_str(r#"{"kind": "box", "shape": [4], "dtype": "float32"}"#)
                .expect("action");
        resolve(&tags, &obs, &action, &spec, false)
    }

    fn act(adapter: &crate::plans::Binding, values: &[f32]) -> Vec<f32> {
        let raw = Value::Tensor(tensor_from_f32(vec![values.len() as i64], values));
        to_f32_vec(&crate::apply::transform_action(adapter, &raw).expect("apply"))
    }

    #[test]
    fn describe_shows_the_model_side_scale_invert_threshold_and_the_env_clip() {
        let adapter = resolve_pair(
            r#", "binary": true, "clip": true"#,
            "",
            "",
            r#", "binary": true, "scale": 2.0, "invert": true, "threshold": 0.1"#,
            r#", "scale": 0.5"#,
            "",
            "",
        )
        .expect("resolves");
        let described = adapter.describe();
        assert!(
            described.contains(r#""action/delta_eef_pos" <- model[0:3] (model *0.5)"#)
                && described.contains("(model *2.0 invert -0.1) (sign) (clip to (-1.0, 1.0))"),
            "got:\n{described}"
        );
    }

    #[test]
    fn describe_shows_a_state_parts_offset_after_its_scale_per_axis() {
        let part = r#", "axis_scale": [2.0, 3.0], "offset": 0.5"#;
        let described = resolve_pair("", "", "", "", "", part, "")
            .expect("resolves")
            .describe();
        assert!(described.contains("(*[2.0,3.0] +0.5)"), "got:\n{described}");
    }

    #[test]
    fn a_reversed_gripper_command_is_refused_unless_flip_gripper_reflects_it() {
        let close = r#", "polarity": "close""#;
        let open = r#", "polarity": "open""#;
        let refused = resolve_pair(close, "", "", open, "", "", "").expect_err("refused");
        assert_eq!(refused.code, ErrorCode::ConventionMismatch);
        assert!(
            refused.message.contains("\"flip_gripper\""),
            "{}",
            refused.message
        );
        let inverted = format!(r#"{open}, "invert": true"#);
        let adapter = resolve_pair(close, "", "", &inverted, "", "", "").expect("agrees");
        assert!(adapter.projections().is_empty());
        let adapter = resolve_pair(
            close,
            "",
            "",
            open,
            "",
            "",
            r#", "allow": ["flip_gripper"]"#,
        )
        .expect("allowed");
        assert_eq!(
            act(&adapter, &[0.0, 0.0, 0.0, 0.75]),
            vec![0.0, 0.0, 0.0, -0.75]
        );
        assert!(resolve_pair(close, "", "", "", "", "", "").is_ok());
        let reversed = format!(r#"{close}, "axis_scale": [-1.0]"#);
        assert!(resolve_pair(&reversed, "", "", open, "", "", "").is_ok());
        let refused = resolve_pair(&reversed, "", "", close, "", "", "").expect_err("refused");
        assert_eq!(refused.code, ErrorCode::ConventionMismatch);
        let part = |polarity: &str| format!(r#"{polarity}, "axis_scale": [-1.0, -2.0]"#);
        assert!(resolve_pair("", "", close, "", "", &part(open), "").is_ok());
        let refused = resolve_pair("", "", close, "", "", &part(close), "").expect_err("refused");
        assert_eq!(refused.code, ErrorCode::ConventionMismatch);
    }

    #[test]
    fn a_delta_in_another_unit_is_refused_unless_convert_units_rescales_it() {
        let refused = resolve_pair("", r#", "unit": 0.05"#, "", "", r#", "unit": 1.0"#, "", "")
            .expect_err("refused");
        assert_eq!(refused.code, ErrorCode::ConventionMismatch);
        assert!(
            refused.message.contains("\"convert_units\""),
            "{}",
            refused.message
        );
        let scaled = |model: &str, allow: &str| {
            resolve_pair("", r#", "unit": 0.05"#, "", "", model, "", allow)
        };
        for own in [r#""scale": 20.0"#, r#""axis_scale": [20.0, 20.0, 20.0]"#] {
            let adapter = scaled(&format!(r#", "unit": 0.05, {own}"#), "").expect("agrees");
            assert!(adapter.projections().is_empty());
            assert_eq!(act(&adapter, &[0.25, 0.0, 0.0, 0.0])[0], 5.0);
            // Twice the conversion: refused, whatever the spec allows.
            for allow in ["", r#", "allow": ["convert_units"]"#] {
                let twice = scaled(&format!(r#", "unit": 1.0, {own}"#), allow).expect_err("twice");
                assert_eq!(twice.code, ErrorCode::ConventionMismatch);
                for said in ["convert twice", "unit=0.05.", "unit=0.05 and scale=400"] {
                    assert!(twice.message.contains(said), "{said}: {}", twice.message);
                }
            }
        }
        // The unit is that of the scaled value: half of 1.0 m is 10 of the env's steps of 5 cm.
        let half = r#", "unit": 1.0, "scale": 0.5, "offset": 0.1"#;
        let adapter = scaled(half, r#", "allow": ["convert_units"]"#).expect("allowed");
        let moved = act(&adapter, &[1.0, 0.0, 0.0, 0.0]);
        assert!(
            (moved[0] - 12.0).abs() < 1e-5 && (moved[1] - 2.0).abs() < 1e-5,
            "{moved:?}"
        );
        let adapter = resolve_pair(
            "",
            r#", "unit": 0.05"#,
            "",
            "",
            r#", "unit": 1.0"#,
            "",
            r#", "allow": ["convert_units"]"#,
        )
        .expect("allowed");
        let moved = act(&adapter, &[0.01, -0.02, 0.0, 0.0]);
        assert!(
            (moved[0] - 0.2).abs() < 1e-6 && (moved[1] + 0.4).abs() < 1e-6,
            "{moved:?}"
        );
    }

    #[test]
    fn a_truncated_or_reversed_gripper_reading_is_refused_unless_allowed() {
        let one = r#", "dim": 1"#;
        let refused = resolve_pair("", "", "", "", "", one, "").expect_err("refused");
        assert_eq!(refused.code, ErrorCode::DimMismatch);
        assert!(
            refused.message.contains("\"select_state\""),
            "{}",
            refused.message
        );
        assert!(resolve_pair("", "", "", "", "", one, r#", "allow": ["select_state"]"#).is_ok());

        let refused = resolve_pair(
            "",
            "",
            r#", "polarity": "close""#,
            "",
            "",
            r#", "polarity": "open""#,
            "",
        )
        .expect_err("refused");
        assert_eq!(refused.code, ErrorCode::ConventionMismatch);
        let adapter = resolve_pair(
            "",
            "",
            r#", "polarity": "close""#,
            "",
            "",
            r#", "polarity": "open""#,
            r#", "allow": ["flip_gripper"]"#,
        )
        .expect("allowed");
        let obs = std::collections::BTreeMap::from([(
            "g".to_owned(),
            Value::Tensor(tensor_from_f32(vec![2], &[0.25, 1.0])),
        )]);
        let Value::Tensor(state) =
            crate::apply::transform_obs(&adapter, &obs, &crate::apply::NoCustoms).expect("apply")
        else {
            panic!("a lone state input is its tensor");
        };
        assert_eq!(
            to_f32_vec(&state),
            vec![0.75, 0.0],
            "{}",
            adapter.describe()
        );
    }
}

mod lowering {
    use crate::error::ErrorCode;
    use crate::resolve::resolve;
    use crate::space_view::SpaceView;
    use crate::spec::{EnvTags, ModelSpec};

    fn resolve_with(image: &str, action: &str) -> crate::error::AdapterResolutionError {
        let tags: EnvTags = serde_json::from_str(
            r#"{"observation": {"cam": {"type": "image", "role": "image/primary"}},
                "action": {"components": [{"dim": 1}]}}"#,
        )
        .expect("tags");
        let spec: ModelSpec = serde_json::from_str(&format!(
            r#"{{"input": {{"type": "image", "role": "image/primary"{image}}},
                "output": {{"components": [{{"dim": 1}}]{action}}}}}"#
        ))
        .expect("spec");
        let obs: SpaceView = serde_json::from_str(
            r#"{"kind": "dict", "dtype": "unspecified", "keys": ["cam"],
                "children": [{"kind": "box", "shape": [8, 8, 3], "dtype": "uint8"}]}"#,
        )
        .expect("obs");
        let act: SpaceView =
            serde_json::from_str(r#"{"kind": "box", "shape": [1], "dtype": "float32"}"#)
                .expect("action");
        resolve(&tags, &obs, &act, &spec, false).expect_err("refused")
    }

    #[test]
    fn a_contradictory_or_unknown_declaration_is_refused() {
        for (image, action, expect) in [
            (r#", "crop": 0.5, "crop_area": 0.25"#, "", "not both"),
            (r#", "crop_mode": "zooom""#, "", "crop_mode"),
            (r#", "channel_order": "rbg""#, "", "channel_order"),
            (r#", "dtype": "flat32""#, "", "unknown dtype"),
            ("", r#", "clip": [-1.0, 1.0]"#, "env-side actuator clamp"),
        ] {
            let error = resolve_with(image, action);
            assert_eq!(error.code, ErrorCode::Unsupported, "{}", error.message);
            assert!(error.message.contains(expect), "{}", error.message);
        }
    }
}

mod describe {
    use std::collections::BTreeMap;

    use crate::advisory::AdvisorySeverity;
    use crate::apply::{NoCustoms, Value};
    use crate::resolve::resolve;
    use crate::space_view::SpaceView;
    use crate::spec::{EnvTags, ModelSpec};
    use rlmesh_spaces::{DType, Tensor};

    fn do_resolve(env: &str, obs: &str, action: &str, model: &str) -> crate::plans::Binding {
        let tags: EnvTags = serde_json::from_str(env).expect("tags");
        let spec: ModelSpec = serde_json::from_str(model).expect("spec");
        let obs: SpaceView = serde_json::from_str(obs).expect("obs");
        let action: SpaceView = serde_json::from_str(action).expect("action");
        resolve(&tags, &obs, &action, &spec, false).expect("resolves")
    }

    fn gripper(env: &str, model: &str, allow: &str) -> crate::plans::Binding {
        do_resolve(
            &format!(
                r#"{{"observation": {{"instruction": {{"type": "text", "role": "text/instruction"}}}},
                    "action": {{"components": [{{"role": "action/gripper", "dim": 1{env}}}]}}}}"#
            ),
            r#"{"kind": "dict", "dtype": "unspecified", "keys": ["instruction"],
                "children": [{"kind": "text", "dtype": "unspecified"}]}"#,
            r#"{"kind": "box", "shape": [1], "dtype": "float32"}"#,
            &format!(
                r#"{{"input": {{"instruction": {{"type": "text", "role": "text/instruction"}}}},
                    "output": {{"components": [{{"role": "action/gripper", "dim": 1{model}}}]}}{allow}}}"#
            ),
        )
    }

    #[test]
    fn a_gripper_segment_shows_what_invert_and_the_snap_apply() {
        let inverted = r#", "range": [0.0, 1.0], "invert": true"#;
        let open = r#", "range": [0.0, 1.0], "polarity": "open""#;
        let flip = r#", "allow": ["flip_gripper"]"#;
        for (case, env, model, allow, shown) in [
            (
                "a model invert onto an asymmetric range reflects within it",
                r#", "range": [0.0, 2.0]"#,
                inverted,
                "",
                &["(model invert within (0.0, 2.0))"][..],
            ),
            (
                "a binary env on an asymmetric range snaps at its middle",
                r#", "range": [0.0, 1.0], "binary": true"#,
                inverted,
                "",
                &["(model invert)", "(snap to 0.0 or 1.0, split at 0.5)"],
            ),
            (
                "a binary env on a symmetric range takes the sign",
                r#", "range": [-1.0, 1.0], "binary": true"#,
                inverted,
                "",
                &["(model invert)", "(sign)"],
            ),
            (
                "a polarity flip onto (0, 1) splits at its middle",
                r#", "range": [0.0, 1.0], "binary": true, "polarity": "close""#,
                open,
                flip,
                &["split at 0.5"],
            ),
            (
                "a polarity flip onto (0, 2) splits at its middle",
                r#", "range": [0.0, 2.0], "binary": true, "polarity": "close""#,
                open,
                flip,
                &["split at 1.0"],
            ),
            (
                "a split outside the range is always closed",
                r#", "range": [0.0, 1.0], "binary": true, "threshold": 0.5"#,
                inverted,
                "",
                &["(always closed: split at -0.5 is outside (0.0, 1.0))"],
            ),
        ] {
            let described = gripper(env, model, allow).describe();
            for text in shown {
                assert!(described.contains(text), "{case}: {text}\n{described}");
            }
        }
    }

    #[test]
    fn an_absent_optional_camera_is_a_blank_frame_with_a_caution() {
        let adapter = do_resolve(
            r#"{"observation": {"cam0": {"type": "image", "role": "image/primary"},
                                "cam1": {"type": "image", "role": "image/wrist"}},
                "action": {"components": [{"role": "action/gripper", "dim": 1}]}}"#,
            r#"{"kind": "dict", "dtype": "unspecified", "keys": ["cam0", "cam1"], "children": [
                {"kind": "box", "shape": [8, 8, 3], "dtype": "uint8"},
                {"kind": "box", "shape": [8, 8, 3], "dtype": "uint8"}]}"#,
            r#"{"kind": "box", "shape": [1], "dtype": "float32"}"#,
            r#"{"input": {"primary": {"type": "image", "role": "image/primary"},
                          "overhead": {"type": "image", "role": "image/overhead", "height": 8,
                                       "width": 8, "channels": 3, "optional": true}},
                "output": {"components": [{"role": "action/gripper", "dim": 1}]}}"#,
        );
        let cautions: Vec<String> = adapter
            .advisories()
            .into_iter()
            .filter(|note| note.severity == AdvisorySeverity::Caution)
            .map(|note| note.message)
            .collect();
        assert_eq!(
            cautions,
            [r#"image "overhead": the env provides no source camera; using a blank (zero) frame"#],
            "{:?}",
            adapter.advisories()
        );
        assert!(
            adapter.describe().contains(r#""overhead" <- zeros(8x8x3)"#),
            "{}",
            adapter.describe()
        );
        let frame = |value: u8| {
            Value::Tensor(Tensor::from_vec(vec![value; 192], vec![8, 8, 3], DType::Uint8).unwrap())
        };
        let obs = BTreeMap::from([("cam0".to_owned(), frame(7)), ("cam1".to_owned(), frame(9))]);
        let Value::Map(payload) = crate::apply::transform_obs(&adapter, &obs, &NoCustoms).unwrap()
        else {
            panic!("a keyed payload is a map");
        };
        let Some(Value::Tensor(blank)) = payload.get("overhead") else {
            panic!("{payload:?}");
        };
        assert_eq!(blank.shape(), &[8, 8, 3]);
        assert!(blank.to_contiguous_bytes().iter().all(|&byte| byte == 0));
    }

    #[test]
    fn only_an_absent_optional_part_is_reported_as_zero_filled() {
        let resolve_with = |part: &str| {
            do_resolve(
                r#"{"observation": {"pos": {"type": "state", "role": "proprio/eef_pos"}},
                    "action": {"components": [{"role": "action/gripper", "dim": 1}]}}"#,
                r#"{"kind": "dict", "dtype": "unspecified", "keys": ["pos"],
                    "children": [{"kind": "box", "shape": [3], "dtype": "float32"}]}"#,
                r#"{"kind": "box", "shape": [1], "dtype": "float32"}"#,
                &format!(
                    r#"{{"input": {{"state": {{"type": "state", "components": ["proprio/eef_pos", {part}]}}}},
                        "output": {{"components": [{{"role": "action/gripper", "dim": 1}}]}}}}"#
                ),
            )
        };
        let zero_filled = |adapter: &crate::plans::Binding| -> Vec<(AdvisorySeverity, String)> {
            adapter
                .advisories()
                .iter()
                .filter(|note| note.message.contains("zero-filled"))
                .map(|note| (note.severity, note.message.clone()))
                .collect()
        };
        let constant = resolve_with(r#"{"dim": 2}"#);
        assert!(
            constant.describe().contains("const(2)=0.0")
                && !constant.describe().contains("zeros(2)"),
            "{}",
            constant.describe()
        );
        assert_eq!(zero_filled(&constant), []);
        let absent = resolve_with(
            r#"{"role": "proprio/eef_pos", "part": "right_arm", "dim": 2, "optional": true}"#,
        );
        assert!(
            absent.describe().contains("zeros(2)#right_arm"),
            "{}",
            absent.describe()
        );
        assert_eq!(
            zero_filled(&absent),
            [(
                AdvisorySeverity::Caution,
                r#"state "state": 1 component(s) zero-filled because the env offers no match for "proprio/eef_pos" (part "right_arm")"#
                    .to_owned()
            )]
        );
    }
}
