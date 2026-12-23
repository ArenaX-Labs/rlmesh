use std::collections::BTreeMap;

use super::{check_image, plan_image};
use crate::binder::bind::{LeafKey, Projections};
use crate::binder::path::NodePath;
use crate::binder::{Error, ErrorCode};
use crate::spec::{AcceptSet, EnvImage, FitMode, Image, ImageLayout, Normalize, StackPad};
use rlmesh_protocol::spec::plan::Fit;
use rlmesh_protocol::spec::projection::Projection;

fn plan(
    model: &Image,
    images: &BTreeMap<LeafKey, &EnvImage>,
) -> Result<crate::binder::plan::ImagePlan, Error> {
    plan_image(
        model,
        &check_image(model, "\"\"")?,
        NodePath::root(),
        images,
        &BTreeMap::new(),
        &mut Vec::new(),
        &mut Projections::allowing(&[Projection::RebindCamera]),
    )
}

fn fits(names: &[&str]) -> AcceptSet<FitMode> {
    serde_json::from_value(serde_json::json!(names)).expect("fit")
}

fn env_image(height: u32, width: u32) -> EnvImage {
    EnvImage {
        source: NodePath::root().push_key("cam"),
        role: "image/primary".to_owned(),
        part: None,
        layout: ImageLayout::Hwc,
        upside_down: false,
        height,
        width,
        channels: 3,
        value_range: None,
    }
}

fn model_image(height: u32, width: u32, allow_upscale: bool) -> Image {
    serde_json::from_value(serde_json::json!({
        "role": "image/primary",
        "height": height,
        "width": width,
        "allow_upscale": allow_upscale,
    }))
    .expect("image")
}

fn images(env: &EnvImage) -> BTreeMap<LeafKey, &EnvImage> {
    BTreeMap::from([((env.role.clone(), env.part.clone(), None), env)])
}

#[test]
fn upscale_needs_the_opt_in_and_downscale_does_not() {
    for (case, camera, target, allow_upscale, refused) in [
        ("upscale without opt-in", 128, 256, false, true),
        ("upscale with opt-in", 128, 256, true, false),
        ("downscale", 256, 128, false, false),
    ] {
        let env = env_image(camera, camera);
        let result = plan(&model_image(target, target, allow_upscale), &images(&env));
        match (refused, result) {
            (false, result) => {
                result.unwrap_or_else(|e| panic!("{case}: {}", e.message));
            }
            (true, Ok(_)) => panic!("{case}: expected a refusal"),
            (true, Err(error)) => {
                assert_eq!(error.code, ErrorCode::Unsupported, "{case}");
                let message = &error.message;
                assert!(
                    message.contains(&format!("the env's {camera}x{camera} camera"))
                        && message.contains("allow_upscale=True")
                        && !message.contains("crop"),
                    "{case}: {message}"
                );
            }
        }
    }
}

#[test]
fn image_errors_read_as_single_spaced_sentences() {
    let mut inert_pad = model_image(8, 8, false);
    inert_pad.stack_pad = StackPad::Black;
    let mut unordered = model_image(8, 8, false);
    unordered.stack = 2;
    unordered.offsets = Some(vec![0, -1]);
    let mut disagreeing = model_image(8, 8, false);
    disagreeing.stack = 3;
    disagreeing.offsets = Some(vec![-1, 0]);
    let mut too_wide = model_image(8, 8, false);
    too_wide.stack = 2;
    too_wide.offsets = Some(vec![-200, 0]);
    let mut every_fit_upscales = model_image(100, 100, false);
    every_fit_upscales.fit = Some(fits(&["crop"]));
    let mut crop_shrinks = model_image(8, 8, false);
    crop_shrinks.crop = Some(0.5);
    for (model, env, expect) in [
        (
            inert_pad,
            env_image(8, 8),
            "set stack > 1 or drop stack_pad",
        ),
        (
            unordered,
            env_image(8, 8),
            "strictly increasing, ending at 0",
        ),
        (disagreeing, env_image(8, 8), "a frame window declares both"),
        (too_wide, env_image(8, 8), "consecutive frames, more than"),
        (
            model_image(256, 256, false),
            env_image(128, 128),
            "larger camera",
        ),
        (every_fit_upscales, env_image(50, 150), "every declared fit"),
        (crop_shrinks, env_image(12, 12), "crop less"),
    ] {
        let error = plan(&model, &images(&env)).expect_err(expect);
        assert!(error.message.contains(expect), "{}", error.message);
        assert!(!error.message.contains("  "), "{:?}", error.message);
    }
}

#[test]
fn a_frame_window_budgets_its_processed_frame_and_takes_its_limits() {
    let env = env_image(8, 8);
    let mut model = model_image(4, 4, false);
    model.dtype = "float32".to_owned();
    assert_eq!(
        plan(&model, &images(&env)).expect("ok").frame_bytes,
        4 * 4 * 3 * 4
    );
    (model.height, model.width) = (None, None);
    assert_eq!(
        plan(&model, &images(&env)).expect("ok").frame_bytes,
        8 * 8 * 3 * 4
    );
    let unknown = env_image(0, 0);
    assert_eq!(plan(&model, &images(&unknown)).expect("ok").frame_bytes, 0);
    let window = |offsets: &[i32]| {
        let mut model = model_image(8, 8, false);
        model.stack = u32::try_from(offsets.len()).expect("small");
        model.offsets = Some(offsets.to_vec());
        plan(&model, &images(&env))
    };
    for ok in [&[0][..], &[-127, 0], &[-2, -1, 0]] {
        window(ok).unwrap_or_else(|e| panic!("{ok:?}: {}", e.message));
    }
    for bad in [&[-1, -1, 0][..], &[-2, -1], &[-128, 0]] {
        assert!(window(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn a_crop_at_the_cameras_own_height_or_width_is_not_an_upscale() {
    let env = env_image(128, 128);
    for (height, width) in [(128, 64), (64, 128)] {
        let mut model = model_image(height, width, false);
        model.fit = Some(fits(&["crop"]));
        plan(&model, &images(&env)).unwrap_or_else(|e| panic!("{height}x{width}: {}", e.message));
    }
    for (height, width) in [(128, 256), (64, 256), (256, 128)] {
        let mut model = model_image(height, width, false);
        model.fit = Some(fits(&["pad"]));
        plan(&model, &images(&env))
            .unwrap_or_else(|e| panic!("pad {height}x{width}: {}", e.message));
    }
    let half = env_image(0, 128);
    plan(&model_image(256, 256, false), &images(&half)).expect("nothing to compare");
    let mut model = model_image(224, 224, false);
    model.render = Some((448, 448));
    assert_eq!(plan(&model, &images(&half)).expect("ok").render, None);
}

#[test]
fn fit_and_aspect() {
    for (case, camera, target, fit, expected) in [
        (
            "matching aspect, no fit",
            (8, 8),
            (4, 4),
            None,
            Ok(Fit::Stretch),
        ),
        (
            "matching aspect, fit pad",
            (256, 256),
            (256, 256),
            Some(&["pad"][..]),
            Ok(Fit::Stretch),
        ),
        (
            "underivable camera, fit pad",
            (0, 0),
            (256, 256),
            Some(&["pad"]),
            Ok(Fit::Pad),
        ),
        (
            "aspect mismatch, no fit",
            (8, 8),
            (3, 4),
            None,
            Err("aspect ratio"),
        ),
        (
            "aspect mismatch, fit crop",
            (8, 8),
            (3, 4),
            Some(&["crop"]),
            Ok(Fit::Crop),
        ),
        (
            "aspect mismatch, only an unrecognized fit",
            (8, 8),
            (3, 4),
            Some(&["squish"]),
            Err("recognize"),
        ),
        (
            "matching aspect, only an unrecognized fit",
            (8, 8),
            (4, 4),
            Some(&["squish"]),
            Err("recognize"),
        ),
    ] {
        let env = env_image(camera.0, camera.1);
        let mut model = model_image(target.0, target.1, false);
        model.fit = fit.map(fits);
        match (plan(&model, &images(&env)), expected) {
            (Ok(plan), Ok(fit)) => assert_eq!(plan.fit, fit, "{case}"),
            (Err(error), Err(phrase)) => {
                assert_eq!(error.code, ErrorCode::Unsupported, "{case}");
                assert!(error.message.contains(phrase), "{case}: {}", error.message);
            }
            (Ok(plan), Err(_)) => panic!("{case}: expected a refusal, got {:?}", plan.fit),
            (Err(error), Ok(_)) => panic!("{case}: {}", error.message),
        }
    }
}

#[test]
fn fit_list_picks_first_usable_per_env() {
    let mut model = model_image(100, 100, false);
    model.fit = Some(fits(&["crop", "pad"]));
    let big = env_image(200, 150);
    assert_eq!(plan(&model, &images(&big)).expect("ok").fit, Fit::Crop);
    let small = env_image(50, 150);
    assert_eq!(plan(&model, &images(&small)).expect("ok").fit, Fit::Pad);
}

#[test]
fn every_fit_upscaling_names_the_model_knob_and_the_env_camera() {
    let mut model = model_image(100, 100, false);
    model.fit = Some(fits(&["crop"]));
    let error = plan(&model, &images(&env_image(50, 150))).expect_err("err");
    assert_eq!(error.code, ErrorCode::Unsupported);
    let message = &error.message;
    assert!(
        message.contains("every declared fit would upscale the env's 50x150 camera"),
        "{message}"
    );
    assert!(
        message.contains("or set allow_upscale on the model's Image input"),
        "{message}"
    );
}

#[test]
fn normalize_refuses_an_integer_dtype_that_some_pixel_level_does_not_fit() {
    let env = env_image(8, 8);
    for (dtype, low, high, fits) in [
        ("uint8", 0.0, 255.0, true),
        ("int64", 0.0, 255.0, true),
        ("int8", -128.0, 127.0, true),
        ("uint8", 0.0, 1.0, false),
        ("uint8", -128.0, 127.0, false),
        ("int8", 0.0, 255.0, false),
        ("int16", 0.0, 100.0, false),
        ("float16", -1.0, 1.0, true),
    ] {
        let mut model = model_image(8, 8, false);
        model.normalize = Normalize::Range(low, high);
        model.dtype = dtype.to_owned();
        let planned = plan(&model, &images(&env));
        assert_eq!(planned.is_ok(), fits, "{dtype} ({low}, {high})");
    }
}

#[test]
fn normalize_maps_a_float_input_into_the_declared_range_and_refuses_an_integer_one() {
    let env = env_image(8, 8);
    for (normalize, expected) in [
        (Normalize::Range(-1.0, 1.0), Some((-1.0, 1.0))),
        (Normalize::Unit, Some((0.0, 1.0))),
        (Normalize::Off, None),
    ] {
        let mut model = model_image(8, 8, false);
        model.normalize = normalize.clone();
        model.dtype = "float32".to_owned();
        assert_eq!(
            plan(&model, &images(&env)).expect("ok").normalize,
            expected,
            "{normalize:?}"
        );
        model.dtype = "uint8".to_owned();
        match plan(&model, &images(&env)) {
            Ok(_) => assert_eq!(expected, None),
            Err(error) => assert!(
                expected.is_some()
                    && error
                        .message
                        .ends_with(r#": normalize needs a float dtype; set dtype="float32""#),
                "{normalize:?}: {}",
                error.message
            ),
        }
    }
}

#[test]
fn declared_channels_must_match_the_camera() {
    for (case, camera_channels, model_channels, refused) in [
        ("mismatch", 1, Some(3), true),
        ("match", 3, Some(3), false),
        ("undeclared", 1, None, false),
    ] {
        let mut env = env_image(8, 8);
        env.channels = camera_channels;
        let mut model = model_image(8, 8, false);
        model.channels = model_channels;
        match plan(&model, &images(&env)) {
            Err(error) if refused => {
                assert_eq!(error.code, ErrorCode::Unsupported, "{case}");
                assert!(
                    error.message.contains("channel"),
                    "{case}: {}",
                    error.message
                );
            }
            Ok(_) if !refused => {}
            Ok(_) => panic!("{case}: expected a refusal"),
            Err(error) => panic!("{case}: {}", error.message),
        }
    }
}

#[test]
fn optional_image_absent_zero_fills() {
    let mut model = model_image(8, 8, false);
    model.optional = true;
    model.channels = Some(3);
    let empty: BTreeMap<LeafKey, &EnvImage> = BTreeMap::new();
    let plan = plan(&model, &empty).expect("ok");
    assert_eq!(plan.zero_fill, Some((8, 8, 3)));
    assert!(plan.source.is_root());
}

#[test]
fn optional_image_with_absent_role_zero_fills_even_with_one_camera() {
    let env = env_image(8, 8);
    let mut model = model_image(8, 8, false);
    model.role = "image/overhead".to_owned();
    model.optional = true;
    model.channels = Some(3);
    let plan = plan(&model, &images(&env)).expect("ok");
    assert_eq!(plan.zero_fill, Some((8, 8, 3)));
    assert!(plan.source.is_root());
}

#[test]
fn optional_image_without_channels_is_an_error() {
    let mut model = model_image(8, 8, false);
    model.optional = true;
    let empty: BTreeMap<LeafKey, &EnvImage> = BTreeMap::new();
    let error = plan(&model, &empty).expect_err("err");
    assert_eq!(error.code, ErrorCode::MissingWidth);
}

#[test]
fn non_optional_absent_image_is_missing_role() {
    let empty: BTreeMap<LeafKey, &EnvImage> = BTreeMap::new();
    let error = plan(&model_image(8, 8, false), &empty).expect_err("err");
    assert_eq!(error.code, ErrorCode::MissingRole);
}

#[test]
fn fill_without_optional_is_a_resolve_error() {
    let env = env_image(8, 8);
    let mut model = model_image(8, 8, false);
    model.fill = Some(128);
    let error = plan(&model, &images(&env)).expect_err("err");
    assert_eq!(error.code, ErrorCode::Unsupported);
    assert!(
        error.message.contains("fill only applies"),
        "got: {}",
        error.message
    );
}

#[test]
fn typo_role_with_one_camera_is_a_resolve_error() {
    let env = env_image(8, 8);
    let mut model = model_image(8, 8, false);
    model.role = "image/priamry".to_owned();
    let error = plan(&model, &images(&env)).expect_err("err");
    assert_eq!(error.code, ErrorCode::MissingRole);
}

#[test]
fn sanctioned_role_with_one_camera_binds_it() {
    let env = env_image(8, 8);
    let mut model = model_image(8, 8, false);
    model.role = "image/wrist".to_owned();
    let plan = plan(&model, &images(&env)).expect("ok");
    assert_eq!(plan.source, env.source);
}

#[test]
fn role_mismatch_with_two_cameras_is_a_resolve_error() {
    let primary = env_image(8, 8);
    let mut wrist = env_image(8, 8);
    wrist.role = "image/wrist".to_owned();
    let mut images = images(&primary);
    images.extend(self::images(&wrist));
    let mut model = model_image(8, 8, false);
    model.role = "image/overhead".to_owned();
    let error = plan(&model, &images).expect_err("err");
    assert_eq!(error.code, ErrorCode::MissingRole);
}

#[test]
fn render_matching_the_bound_camera_resolves() {
    let env = env_image(448, 448);
    let mut model = model_image(224, 224, false);
    model.render = Some((448, 448));
    let plan = plan(&model, &images(&env)).expect("ok");
    assert_eq!(plan.render, Some((448, 448)));
}

#[test]
fn render_disagreeing_with_the_bound_camera_is_a_render_mismatch() {
    let env = env_image(256, 256);
    let mut model = model_image(224, 224, false);
    model.render = Some((448, 448));
    let error = plan(&model, &images(&env)).expect_err("err");
    assert_eq!(error.code, ErrorCode::RenderMismatch);
    assert!(
        error.message.contains("declares render 448x448")
            && error.message.contains("renders 256x256"),
        "got: {}",
        error.message
    );
}

#[test]
fn render_asserts_nothing_when_the_camera_size_is_underivable() {
    let env = env_image(0, 0);
    let mut model = model_image(224, 224, false);
    model.render = Some((448, 448));
    let plan = plan(&model, &images(&env)).expect("ok");
    assert_eq!(plan.render, None);
}

#[test]
fn render_is_checked_against_the_rebound_camera() {
    let env = env_image(256, 256);
    let mut model = model_image(224, 224, false);
    model.role = "image/wrist".to_owned();
    model.render = Some((448, 448));
    let error = plan(&model, &images(&env)).expect_err("err");
    assert_eq!(error.code, ErrorCode::RenderMismatch);
    assert!(
        error.message.contains("\"image/primary\""),
        "got: {}",
        error.message
    );
    let env = env_image(448, 448);
    let plan = plan(&model, &images(&env)).expect("ok");
    assert_eq!(plan.render, Some((448, 448)));
    assert_eq!(plan.source, env.source);
}

#[test]
fn render_on_an_absent_optional_camera_asserts_nothing() {
    let mut model = model_image(224, 224, false);
    model.optional = true;
    model.channels = Some(3);
    model.render = Some((448, 448));
    let empty: BTreeMap<LeafKey, &EnvImage> = BTreeMap::new();
    let plan = plan(&model, &empty).expect("ok");
    assert_eq!(plan.zero_fill, Some((224, 224, 3)));
    assert_eq!(plan.render, None);
}

#[test]
fn crop_area_resolves_to_its_side_fraction() {
    let env = env_image(8, 8);
    let mut model = model_image(8, 8, false);
    model.crop_area = Some(0.9);
    let crop = plan(&model, &images(&env)).expect("ok").crop.expect("crop");
    assert!((crop.fraction - 0.9f64.sqrt()).abs() < 1e-12);
    assert_eq!(crop.area, Some(0.9));
    assert!(!crop.slice);
    assert_eq!(crop.cut, None);
}

#[test]
fn slice_crop_precomputes_the_integer_cut() {
    let env = env_image(480, 480);
    let mut model = model_image(448, 448, true);
    model.crop = Some(2.0 / 3.0);
    model.crop_mode = "slice".to_owned();
    let crop = plan(&model, &images(&env)).expect("ok").crop.expect("crop");
    assert!(crop.slice);
    assert_eq!(crop.cut, Some((320, 320)));
}

#[test]
fn a_crop_that_shrinks_the_source_below_the_target_needs_allow_upscale() {
    let env = env_image(12, 12);
    let mut model = model_image(8, 8, false);
    model.crop = Some(0.5);
    let error = plan(&model, &images(&env)).expect_err("err");
    assert_eq!(error.code, ErrorCode::Unsupported);
    let message = &error.message;
    assert!(
        message.contains("the 6x6 crop box the model's crop=0.5 cuts from the env's 12x12 camera"),
        "{message}"
    );
    assert!(
        message.contains("allow_upscale=True") && message.contains("crop less"),
        "{message}"
    );
    assert!(plan(&model_image(8, 8, false), &images(&env)).is_ok());
}

#[test]
fn an_rgb_only_option_needs_three_channels() {
    let bgr = |model: &mut Image| model.channel_order = "bgr".to_owned();
    let jpeg = |model: &mut Image| model.jpeg_quality = Some(95);
    for (case, declare, message) in [
        (
            "bgr",
            &bgr as &dyn Fn(&mut Image),
            "channel_order \"bgr\" needs a 3-channel image, got 1 channel(s)",
        ),
        (
            "jpeg",
            &jpeg,
            "jpeg_quality needs a 3-channel image, got 1 channel(s)",
        ),
    ] {
        let mut env = env_image(8, 8);
        env.channels = 1;
        let mut model = model_image(8, 8, false);
        declare(&mut model);
        let error = plan(&model, &images(&env)).expect_err(case);
        assert_eq!(error.code, ErrorCode::Unsupported, "{case}");
        assert!(error.message.contains(message), "{case}: {}", error.message);
        assert!(plan(&model, &images(&env_image(8, 8))).is_ok(), "{case}");
    }
    let mut model = model_image(8, 8, false);
    bgr(&mut model);
    assert!(plan(&model, &images(&env_image(8, 8))).expect("ok").swap_rb);
}
