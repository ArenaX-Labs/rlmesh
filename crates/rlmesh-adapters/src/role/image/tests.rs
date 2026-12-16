use std::collections::BTreeMap;

use super::{check, plan_image};
use crate::role::bind::{LeafKey, Projections};
use crate::role::path::NodePath;
use crate::role::{Error, ErrorCode};
use crate::spec::{AcceptSet, EnvImage, FitMode, Image, ImageLayout, Normalize, StackPad};
use rlmesh_protocol::spec::plan::Fit;
use rlmesh_protocol::spec::projection::Projection;

fn plan(
    model: &Image,
    images: &BTreeMap<LeafKey, &EnvImage>,
) -> Result<crate::role::plan::ImagePlan, Error> {
    plan_image(
        model,
        &check(model, "\"\"")?,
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
fn upscale_without_opt_in_is_a_resolve_error() {
    let env = env_image(128, 128);
    let error = plan(&model_image(256, 256, false), &images(&env)).expect_err("err");
    assert_eq!(error.code, ErrorCode::Unsupported);
    let message = &error.message;
    assert!(message.contains("the env's 128x128 camera"), "{message}");
    assert!(message.contains("allow_upscale=True"), "{message}");
    assert!(message.contains(r#""allow_upscale": true"#), "{message}");
    assert!(message.contains("larger camera"), "{message}");
    assert!(!message.contains("crop"), "{message}");
    assert!(!message.contains("  "), "{message:?}");
}

#[test]
fn frame_window_errors_read_as_single_spaced_sentences() {
    let env = env_image(8, 8);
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
    for (model, expect) in [
        (inert_pad, "set stack > 1 or drop stack_pad"),
        (unordered, "strictly increasing, ending at 0"),
        (disagreeing, "a frame window declares both"),
        (too_wide, "consecutive frames, more than"),
    ] {
        let error = plan(&model, &images(&env)).expect_err("err");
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
fn upscale_with_opt_in_resolves() {
    let env = env_image(128, 128);
    assert!(plan(&model_image(256, 256, true), &images(&env)).is_ok());
}

#[test]
fn downscale_needs_no_opt_in() {
    let env = env_image(256, 256);
    assert!(plan(&model_image(128, 128, false), &images(&env)).is_ok());
}

#[test]
fn a_matching_aspect_records_a_plain_scale_whatever_fit_says() {
    let env = env_image(256, 256);
    let mut model = model_image(256, 256, false);
    model.fit = Some(fits(&["pad"]));
    assert_eq!(plan(&model, &images(&env)).expect("ok").fit, Fit::Stretch);
    let unknown = env_image(0, 0);
    assert_eq!(plan(&model, &images(&unknown)).expect("ok").fit, Fit::Pad);
}

#[test]
fn aspect_mismatch_without_fit_is_a_resolve_error() {
    let env = env_image(8, 8);
    let error = plan(&model_image(3, 4, false), &images(&env)).expect_err("err");
    assert_eq!(error.code, ErrorCode::Unsupported);
    assert!(
        error.message.contains("aspect ratio"),
        "got: {}",
        error.message
    );
}

#[test]
fn aspect_mismatch_with_fit_resolves() {
    let env = env_image(8, 8);
    let mut model = model_image(3, 4, false);
    model.fit = Some(fits(&["crop"]));
    let plan = plan(&model, &images(&env)).expect("ok");
    assert_eq!(plan.fit, Fit::Crop);
}

#[test]
fn matching_aspect_needs_no_fit() {
    let env = env_image(8, 8);
    let plan = plan(&model_image(4, 4, false), &images(&env)).expect("ok");
    assert_eq!(plan.fit, Fit::Stretch);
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
    assert!(!message.contains("  "), "{message:?}");
}

#[test]
fn aspect_mismatch_with_only_unrecognized_fit_is_a_resolve_error() {
    let env = env_image(8, 8);
    let mut model = model_image(3, 4, false);
    model.fit = Some(fits(&["squish"]));
    let error = plan(&model, &images(&env)).expect_err("err");
    assert_eq!(error.code, ErrorCode::Unsupported);
    assert!(
        error.message.contains("recognize"),
        "got: {}",
        error.message
    );
}

#[test]
fn matching_aspect_with_only_unrecognized_fit_is_a_resolve_error() {
    let env = env_image(8, 8);
    let mut model = model_image(4, 4, false);
    model.fit = Some(fits(&["squish"]));
    let error = plan(&model, &images(&env)).expect_err("err");
    assert_eq!(error.code, ErrorCode::Unsupported);
    assert!(
        error.message.contains("recognize"),
        "got: {}",
        error.message
    );
}

#[test]
fn normalize_range_overload_maps_into_the_declared_range() {
    let env = env_image(8, 8);
    let mut model = model_image(8, 8, false);
    model.normalize = Normalize::Range(-1.0, 1.0);
    let plan = plan(&model, &images(&env)).expect("ok");
    assert_eq!(plan.normalize, Some((-1.0, 1.0)));
}

#[test]
fn normalize_true_uses_the_unit_interval() {
    let env = env_image(8, 8);
    let mut model = model_image(8, 8, false);
    model.normalize = Normalize::Unit;
    let plan = plan(&model, &images(&env)).expect("ok");
    assert_eq!(plan.normalize, Some((0.0, 1.0)));
}

#[test]
fn normalize_off_skips_normalization() {
    let env = env_image(8, 8);
    let plan = plan(&model_image(8, 8, false), &images(&env)).expect("ok");
    assert_eq!(plan.normalize, None);
}

#[test]
fn channel_mismatch_is_a_resolve_error() {
    let mut env = env_image(8, 8);
    env.channels = 1;
    let mut model = model_image(8, 8, false);
    model.channels = Some(3);
    let error = plan(&model, &images(&env)).expect_err("err");
    assert_eq!(error.code, ErrorCode::Unsupported);
    assert!(error.message.contains("channel"), "got: {}", error.message);
}

#[test]
fn matching_channels_resolve() {
    let env = env_image(8, 8);
    let mut model = model_image(8, 8, false);
    model.channels = Some(3);
    assert!(plan(&model, &images(&env)).is_ok());
}

#[test]
fn undeclared_channels_skip_the_check() {
    let mut env = env_image(8, 8);
    env.channels = 1;
    assert!(plan(&model_image(8, 8, false), &images(&env)).is_ok());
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
fn sanctioned_role_with_one_camera_binds_and_records_the_rebind() {
    let env = env_image(8, 8);
    let mut model = model_image(8, 8, false);
    model.role = "image/wrist".to_owned();
    let plan = plan(&model, &images(&env)).expect("ok");
    assert_eq!(
        plan.role_rebound,
        Some(("image/wrist".to_owned(), "image/primary".to_owned()))
    );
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
    assert!(plan.role_rebound.is_some());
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
    assert!(!message.contains("  "), "{message:?}");
    assert!(plan(&model_image(8, 8, false), &images(&env)).is_ok());
}

#[test]
fn bgr_needs_three_channels() {
    let mut env = env_image(8, 8);
    env.channels = 1;
    let mut model = model_image(8, 8, false);
    model.channel_order = "bgr".to_owned();
    let error = plan(&model, &images(&env)).expect_err("err");
    assert_eq!(error.code, ErrorCode::Unsupported);
    assert!(
        error.message.contains("3-channel"),
        "got: {}",
        error.message
    );

    let rgb = env_image(8, 8);
    assert!(plan(&model, &images(&rgb)).expect("ok").swap_rb);
}
