use super::*;

mod encoding_selection {
    use super::*;

    fn set(json: &str) -> AcceptSet<RotationEncoding> {
        serde_json::from_str(json).expect("parse accept-set")
    }

    #[test]
    fn matching_single_encoding_does_not_convert() {
        let (env, model) = (set(r#""quat_xyzw""#), set(r#""quat_xyzw""#));
        let (src, dst) =
            select_state_encoding("proprio/rot", Some(&env), Some(&model)).expect("ok");
        assert_eq!(src, Some(Rotation::QuatXyzw));
        assert_eq!(dst, Some(Rotation::QuatXyzw));
    }

    #[test]
    fn differing_single_encodings_convert_native_to_target() {
        let (env, model) = (set(r#""quat_xyzw""#), set(r#""rot6d""#));
        let (src, dst) =
            select_state_encoding("proprio/rot", Some(&env), Some(&model)).expect("ok");
        assert_eq!(src, Some(Rotation::QuatXyzw));
        assert_eq!(dst, Some(Rotation::Rot6d));
    }

    #[test]
    fn prefers_no_conversion_when_model_accepts_the_native() {
        let (env, model) = (set(r#""quat_xyzw""#), set(r#"["rot6d", "quat_xyzw"]"#));
        let (src, dst) =
            select_state_encoding("proprio/rot", Some(&env), Some(&model)).expect("ok");
        assert_eq!(src, Some(Rotation::QuatXyzw));
        assert_eq!(dst, Some(Rotation::QuatXyzw));
    }

    #[test]
    fn falls_back_past_an_unrecognized_preference() {
        let (env, model) = (set(r#""quat_xyzw""#), set(r#"["rot10d", "quat_xyzw"]"#));
        let (src, dst) =
            select_state_encoding("proprio/rot", Some(&env), Some(&model)).expect("ok");
        assert_eq!(src, Some(Rotation::QuatXyzw));
        assert_eq!(dst, Some(Rotation::QuatXyzw));
    }

    #[test]
    fn wholly_unrecognized_declaration_errors_at_resolve() {
        let (env, model) = (set(r#""quat_xyzw""#), set(r#""rot10d""#));
        let error =
            select_state_encoding("proprio/rot", Some(&env), Some(&model)).expect_err("err");
        assert_eq!(error.code, ErrorCode::EncodingMismatch);
        assert!(
            error.message.contains("unrecognized"),
            "got: {}",
            error.message
        );
    }

    #[test]
    fn the_gravity_sink_converts_in_but_never_out() {
        let (env, model) = (set(r#""quat_wxyz""#), set(r#""gravity_xyz""#));
        let (src, dst) =
            select_state_encoding("proprio/base_rot", Some(&env), Some(&model)).expect("ok");
        assert_eq!(src, Some(Rotation::QuatWxyz));
        assert_eq!(dst, Some(Rotation::GravityXyz));
        let (env, model) = (
            set(r#""gravity_xyz""#),
            set(r#"["quat_wxyz", "gravity_xyz"]"#),
        );
        let (src, dst) =
            select_state_encoding("proprio/base_rot", Some(&env), Some(&model)).expect("ok");
        assert_eq!(
            (src, dst),
            (Some(Rotation::GravityXyz), Some(Rotation::GravityXyz))
        );
        let (env, model) = (set(r#""gravity_xyz""#), set(r#""quat_wxyz""#));
        let error =
            select_state_encoding("proprio/base_rot", Some(&env), Some(&model)).expect_err("err");
        assert_eq!(error.code, ErrorCode::EncodingMismatch);
        assert!(
            error.message.contains("a direction, not a rotation"),
            "{}",
            error.message
        );
    }

    #[test]
    fn one_sided_declaration_is_a_mismatch() {
        let model = set(r#""quat_xyzw""#);
        let error = select_state_encoding("proprio/rot", None, Some(&model)).expect_err("err");
        assert_eq!(error.code, ErrorCode::EncodingMismatch);
        assert!(
            error.message.contains("both sides"),
            "got: {}",
            error.message
        );
    }

    #[test]
    fn neither_side_declares_means_no_rotation() {
        let (src, dst) = select_state_encoding("proprio/rot", None, None).expect("ok");
        assert_eq!(src, None);
        assert_eq!(dst, None);
    }
}

mod plan_state {
    use std::collections::BTreeMap;

    use crate::binder::bind::{bind, declare};
    use crate::binder::error::{Error, ErrorCode};
    use crate::binder::path::NodePath;
    use crate::binder::plan::{ObsPlan, StatePiece, StatePlan};
    use crate::spec::{
        AcceptSet, Action, ConcatPart, CustomEncoding, EnvFeature, EnvFeatures, EnvState,
        InputNode, ModelLeaf, ModelSpec, RotationEncoding, RotationLiteral, State, StateEncoding,
        Timing,
    };
    use rlmesh_protocol::spec::projection::Projection;

    const ROLE: &str = "proprio/eef_rot";

    type Width = Result<Option<u32>, ErrorCode>;
    type Outcome = Result<Option<u32>, (ErrorCode, &'static str)>;

    fn piece() -> ConcatPart {
        serde_json::from_value(serde_json::json!(ROLE)).expect("part")
    }

    fn feature(dim: Option<u32>, encoding: Option<RotationEncoding>) -> EnvState {
        EnvState {
            source: NodePath::root().push_key("rot"),
            role: ROLE.into(),
            part: None,
            slice_offset: None,
            dim,
            encoding: encoding.map(AcceptSet::single),
            range: None,
            frame: None,
            provenance: None,
            labels: None,
            polarity: None,
            unit: None,
        }
    }

    fn plan(
        model: ConcatPart,
        env: Option<EnvState>,
        allow: &[Projection],
    ) -> Result<StatePiece, ErrorCode> {
        plan_concat(vec![model], env, allow)
            .map(|mut state| state.pieces.remove(0))
            .map_err(|e| e.code)
    }

    fn plan_concat(
        models: Vec<ConcatPart>,
        env: Option<EnvState>,
        allow: &[Projection],
    ) -> Result<StatePlan, Error> {
        let mut state: State =
            serde_json::from_value(serde_json::json!({"components": [ROLE]})).expect("state");
        state.components = models;
        let spec = ModelSpec {
            input: InputNode::Dict(BTreeMap::from([(
                "state".to_owned(),
                InputNode::Leaf(ModelLeaf::State(state)),
            )])),
            output: Action {
                components: Vec::new(),
                clip: None,
            },
            allow: allow.iter().map(|p| p.name().to_owned()).collect(),
            timing: Timing::default(),
        };
        let env = EnvFeatures {
            observation: env.into_iter().map(EnvFeature::State).collect(),
            action: Action {
                components: Vec::new(),
                clip: None,
            },
            unknown: Vec::new(),
            advisories: Vec::new(),
        };
        let declared = declare(&spec)?;
        let bound = bind(&declared, &env, false)?;
        match bound.obs_plans.into_iter().next() {
            Some(ObsPlan::State(state)) => Ok(state),
            other => panic!("not a state plan: {other:?}"),
        }
    }

    #[test]
    fn a_concat_reports_each_parts_width_and_their_sum() {
        let native: ConcatPart = serde_json::from_value(serde_json::json!(
            {"role": ROLE, "dim": 6, "encoding": "rot6d"}
        ))
        .expect("native part");
        let custom: ConcatPart = serde_json::from_value(serde_json::json!(
            {"role": ROLE, "encoding": {"base": "rot6d", "from_base": "m:f"}}
        ))
        .expect("custom part");
        let state = plan_concat(
            vec![native, custom],
            Some(feature(Some(4), Some(RotationEncoding::QuatXyzw))),
            &[],
        )
        .expect("resolves");
        let widths: Vec<Option<u32>> = state.pieces.iter().map(|piece| piece.width).collect();
        assert_eq!(widths, [Some(6), Some(6)]);
        assert_eq!(state.native_width, Some(12));
    }

    #[test]
    fn an_absent_optional_part_fills_with_its_affine_folded_in() {
        let model = ConcatPart {
            optional: true,
            dim: Some(2),
            fill: 2.0,
            scale: Some(3.0),
            offset: Some(0.5),
            ..piece()
        };
        let filled = plan(model, None, &[]).expect("filled");
        assert_eq!(filled.fill, Some(6.5));
        assert_eq!(filled.absent_role.as_deref(), Some(ROLE));
        assert_eq!(filled.width, Some(2));
        let required = ConcatPart {
            dim: Some(2),
            ..piece()
        };
        assert_eq!(
            plan(required, None, &[]).err(),
            Some(ErrorCode::MissingRole)
        );
    }

    #[test]
    fn an_absent_part_scales_its_fill_per_axis_and_then_adds_its_offset() {
        let model = ConcatPart {
            optional: true,
            fill: 1.0,
            offset: Some(0.5),
            axis_scale: Some(vec![2.0, 3.0]),
            dim: Some(2),
            ..piece()
        };
        let state = plan_concat(vec![model], None, &[]).expect("filled");
        let filled = state.apply(&mut |_| panic!("the env lacks it"), None);
        assert_eq!(filled.expect("applies").to_f64(), [2.5, 3.5]);
    }

    #[test]
    fn encodings_customs_and_post_rotations_bind_per_rule() {
        let quat = Some(RotationEncoding::QuatXyzw);
        let custom = |from_base: bool, dim: Option<u32>, index: Option<u32>| ConcatPart {
            encoding: Some(StateEncoding::Custom(CustomEncoding {
                base: RotationEncoding::QuatXyzw,
                name: "custom".to_owned(),
                from_base: from_base.then(|| "pkg.mod:pack".to_owned()),
                to_base: (!from_base).then(|| "pkg.mod:unpack".to_owned()),
            })),
            dim,
            index,
            ..piece()
        };
        let reads = |encoding: RotationEncoding| ConcatPart {
            encoding: Some(StateEncoding::Native(AcceptSet::single(encoding))),
            ..piece()
        };
        let rotated = |encoding: RotationEncoding| ConcatPart {
            post_rotate: Some(
                serde_json::from_value::<RotationLiteral>(serde_json::json!({
                    "encoding": "quat_xyzw",
                    "value": [0.0, 0.0, 0.0, 1.0],
                }))
                .expect("identity"),
            ),
            ..reads(encoding)
        };
        let gravity = Some(RotationEncoding::GravityXyz);
        let cases: Vec<(&str, ConcatPart, EnvState, Outcome)> = vec![
            (
                "a custom from its base",
                custom(true, None, None),
                feature(Some(4), quat),
                Ok(Some(4)),
            ),
            (
                "a custom restating its base width",
                custom(true, Some(4), None),
                feature(Some(4), quat),
                Ok(Some(4)),
            ),
            (
                "a custom with no from_base",
                custom(false, None, None),
                feature(Some(4), quat),
                Err((ErrorCode::Unsupported, "")),
            ),
            (
                "a custom off its base width",
                custom(true, Some(3), None),
                feature(Some(4), quat),
                Err((
                    ErrorCode::Unsupported,
                    "a custom encoding keeps its base width",
                )),
            ),
            (
                "a custom keeping one element",
                custom(true, None, Some(0)),
                feature(Some(4), quat),
                Err((ErrorCode::Unsupported, "")),
            ),
            (
                "an optional custom",
                ConcatPart {
                    optional: true,
                    ..custom(true, None, None)
                },
                feature(Some(4), quat),
                Err((
                    ErrorCode::Unsupported,
                    "a custom encoding cannot be optional",
                )),
            ),
            (
                "a conversion from a native of its width",
                reads(RotationEncoding::Rot6d),
                feature(Some(4), quat),
                Ok(Some(6)),
            ),
            (
                "a conversion from a native off its width",
                reads(RotationEncoding::Rot6d),
                feature(Some(3), quat),
                Err((ErrorCode::DimMismatch, "")),
            ),
            (
                "no conversion, whatever the env's width",
                reads(RotationEncoding::QuatXyzw),
                feature(Some(3), quat),
                Ok(Some(3)),
            ),
            (
                "a post-rotation of a rotation",
                rotated(RotationEncoding::QuatXyzw),
                feature(Some(4), quat),
                Ok(Some(4)),
            ),
            (
                "a post-rotation of a direction",
                rotated(RotationEncoding::GravityXyz),
                feature(Some(3), gravity),
                Err((ErrorCode::EncodingMismatch, "")),
            ),
        ];
        for (what, model, env, want) in cases {
            let got = plan_concat(vec![model], Some(env), &[]).map(|state| state.pieces[0].width);
            match (got, want) {
                (Err(got), Err((code, says))) => {
                    assert_eq!(got.code, code, "{what}");
                    assert!(got.message.contains(says), "{what}: {}", got.message);
                }
                (got, want) => assert_eq!(
                    got.map_err(|e| e.code),
                    want.map_err(|(code, _)| code),
                    "{what}"
                ),
            }
        }
    }

    #[test]
    fn slices_are_checked_against_the_source_width() {
        let wide = || {
            let mut env = feature(Some(3), None);
            env.labels = Some(vec!["x".into(), "y".into(), "z".into()]);
            env
        };
        let sliced = |dim: Option<u32>, index: Option<u32>| ConcatPart {
            dim,
            index,
            ..piece()
        };
        let select = [Projection::SelectState];
        let cases: Vec<(&str, ConcatPart, &[Projection], Width)> = vec![
            ("the last index", sliced(None, Some(2)), &[], Ok(Some(1))),
            (
                "an index past the end",
                sliced(None, Some(3)),
                &[],
                Err(ErrorCode::SliceOutOfRange),
            ),
            ("every dim", sliced(Some(3), None), &[], Ok(Some(3))),
            (
                "more dims than there are",
                sliced(Some(4), None),
                &select,
                Err(ErrorCode::SliceOutOfRange),
            ),
            (
                "a leading slice, not allowed",
                sliced(Some(2), None),
                &[],
                Err(ErrorCode::DimMismatch),
            ),
            (
                "a leading slice, allowed",
                sliced(Some(2), None),
                &select,
                Ok(Some(2)),
            ),
        ];
        for (what, model, allow, want) in cases {
            let got = plan(model, Some(wide()), allow).map(|piece| piece.width);
            assert_eq!(got, want, "{what}");
        }
        let whole = plan(sliced(None, None), Some(wide()), &[]).expect("whole");
        assert_eq!(whole.labels.map(|l| l.len()), Some(3));
        let leading = plan(sliced(Some(2), None), Some(wide()), &select).expect("leading");
        assert_eq!(leading.labels, None);
    }
}
