use super::Image;
use crate::spec::{ImageLayout, ModelLeaf};

#[test]
fn part_is_omitted_when_unset_and_carried_when_set() {
    let image: Image = serde_json::from_str(r#"{"role": "image/wrist"}"#).expect("parse");
    assert_eq!(image.part, None);
    assert!(!serde_json::to_string(&image).unwrap().contains("part"));
    let image: Image =
        serde_json::from_str(r#"{"role": "image/wrist", "part": "left_arm"}"#).expect("parse");
    assert_eq!(image.part.as_deref(), Some("left_arm"));
    assert!(
        serde_json::to_string(&image)
            .unwrap()
            .contains(r#""part":"left_arm""#)
    );
}

fn image(extra: &str) -> ModelLeaf {
    let json = format!(r#"{{"type": "image", "role": "image/primary"{extra}}}"#);
    serde_json::from_str(&json).expect("parse")
}

#[test]
fn stack_defaults_to_one_and_is_omitted_from_wire() {
    let input = image("");
    let ModelLeaf::Image(img) = &input else {
        panic!("expected image")
    };
    assert_eq!(img.stack, 1);
    assert!(!serde_json::to_string(&input).unwrap().contains("stack"));
}

#[test]
fn stack_roundtrips_when_set() {
    let input = image(r#", "stack": 4"#);
    let ModelLeaf::Image(img) = &input else {
        panic!("expected image")
    };
    assert_eq!(img.stack, 4);
    assert!(
        serde_json::to_string(&input)
            .unwrap()
            .contains("\"stack\":4")
    );
}

#[test]
fn stack_bound_enforced() {
    assert!(
        serde_json::from_str::<ModelLeaf>(
            r#"{"type": "image", "role": "image/primary", "stack": 0}"#
        )
        .is_err()
    );
    assert!(
        serde_json::from_str::<ModelLeaf>(
            r#"{"type": "image", "role": "image/primary", "stack": 1000}"#
        )
        .is_err()
    );
}

#[test]
fn fill_defaults_to_none_and_is_omitted_from_wire() {
    let input = image("");
    let ModelLeaf::Image(img) = &input else {
        panic!("expected image")
    };
    assert_eq!(img.fill, None);
    assert!(!serde_json::to_string(&input).unwrap().contains("fill"));
}

#[test]
fn fill_roundtrips_when_set() {
    let input = image(r#", "fill": 128"#);
    let ModelLeaf::Image(img) = &input else {
        panic!("expected image")
    };
    assert_eq!(img.fill, Some(128));
    assert!(
        serde_json::to_string(&input)
            .unwrap()
            .contains("\"fill\":128")
    );
}

#[test]
fn fill_rejects_out_of_range() {
    assert!(
        serde_json::from_str::<ModelLeaf>(
            r#"{"type": "image", "role": "image/primary", "fill": 300}"#
        )
        .is_err()
    );
}

#[test]
fn normalize_overloads_bool_and_range() {
    use crate::spec::model::image::Normalize;

    let off = image("");
    let ModelLeaf::Image(img) = &off else {
        panic!("expected image")
    };
    assert_eq!(img.normalize, Normalize::Off);
    assert_eq!(img.normalize.range(), None);
    assert!(
        serde_json::to_string(&off)
            .unwrap()
            .contains("\"normalize\":false")
    );

    let unit = image(r#", "normalize": true"#);
    let ModelLeaf::Image(img) = &unit else {
        panic!("expected image")
    };
    assert_eq!(img.normalize, Normalize::Unit);
    assert_eq!(img.normalize.range(), Some((0.0, 1.0)));
    assert!(
        serde_json::to_string(&unit)
            .unwrap()
            .contains("\"normalize\":true")
    );

    let signed = image(r#", "normalize": [-1.0, 1.0]"#);
    let ModelLeaf::Image(img) = &signed else {
        panic!("expected image")
    };
    assert_eq!(img.normalize, Normalize::Range(-1.0, 1.0));
    assert_eq!(img.normalize.range(), Some((-1.0, 1.0)));
    assert!(
        serde_json::to_string(&signed)
            .unwrap()
            .contains("\"normalize\":[-1.0,1.0]")
    );

    assert!(
        serde_json::from_str::<ModelLeaf>(
            r#"{"type": "image", "role": "image/primary", "normalize": [1.0, 0.0]}"#
        )
        .is_err()
    );
    assert!(
        serde_json::from_str::<ModelLeaf>(
            r#"{"type": "image", "role": "image/primary", "normalize": [0.5, 0.5]}"#
        )
        .is_ok()
    );
}

#[test]
fn crop_and_channel_order_default_off_and_stay_off_the_wire() {
    let input = image("");
    let ModelLeaf::Image(img) = &input else {
        panic!("expected image")
    };
    assert_eq!((img.crop, img.crop_area), (None, None));
    assert_eq!(
        (img.crop_mode.as_str(), img.channel_order.as_str()),
        ("zoom", "rgb")
    );
    let wire = serde_json::to_string(&input).unwrap();
    assert_eq!(img.jpeg_quality, None);
    for field in [
        "crop",
        "crop_area",
        "crop_mode",
        "channel_order",
        "jpeg_quality",
    ] {
        assert!(!wire.contains(field), "{field} leaked into {wire}");
    }
}

#[test]
fn crop_fields_round_trip_when_set() {
    let input = image(r#", "crop_area": 0.9, "crop_mode": "slice", "channel_order": "bgr""#);
    let ModelLeaf::Image(img) = &input else {
        panic!("expected image")
    };
    assert_eq!(img.crop_area, Some(0.9));
    assert_eq!(img.crop_mode, "slice");
    assert_eq!(img.channel_order, "bgr");
    let wire = serde_json::to_string(&input).unwrap();
    assert!(wire.contains("\"crop_area\":0.9"), "got: {wire}");
    assert!(wire.contains("\"crop_mode\":\"slice\""), "got: {wire}");
    assert!(wire.contains("\"channel_order\":\"bgr\""), "got: {wire}");
}

#[test]
fn crop_fraction_bounds_are_enforced_at_the_wire() {
    for bad in ["0", "-0.5", "1.5"] {
        let json = format!(r#"{{"type": "image", "role": "image/primary", "crop": {bad}}}"#);
        let err = serde_json::from_str::<ModelLeaf>(&json).expect_err("bounds");
        assert!(err.to_string().contains("fraction in (0, 1]"), "got: {err}");
    }
    assert!(
        serde_json::from_str::<ModelLeaf>(
            r#"{"type": "image", "role": "image/primary", "crop_area": 1}"#
        )
        .is_ok()
    );
}

#[test]
fn jpeg_quality_round_trips_and_is_bounded_to_the_ijg_scale() {
    let input = image(r#", "jpeg_quality": 95"#);
    let ModelLeaf::Image(img) = &input else {
        panic!("expected image")
    };
    assert_eq!(img.jpeg_quality, Some(95));
    assert!(
        serde_json::to_string(&input)
            .unwrap()
            .contains("\"jpeg_quality\":95")
    );
    for bad in ["0", "101"] {
        let json =
            format!(r#"{{"type": "image", "role": "image/primary", "jpeg_quality": {bad}}}"#);
        let err = serde_json::from_str::<ModelLeaf>(&json).expect_err("bounds");
        assert!(err.to_string().contains("between 1 and 100"), "got: {err}");
    }
}

#[test]
fn render_defaults_to_none_and_stays_off_the_wire() {
    let input = image("");
    let ModelLeaf::Image(img) = &input else {
        panic!("expected image")
    };
    assert_eq!(img.render, None);
    assert!(!serde_json::to_string(&input).unwrap().contains("render"));
}

#[test]
fn render_accepts_a_square_int_and_a_pair_and_emits_a_pair() {
    for (declared, expected) in [("448", (448, 448)), ("[480, 640]", (480, 640))] {
        let input = image(&format!(r#", "render": {declared}"#));
        let ModelLeaf::Image(img) = &input else {
            panic!("expected image")
        };
        assert_eq!(img.render, Some(expected));
        let wire = serde_json::to_string(&input).unwrap();
        assert!(
            wire.contains(&format!("\"render\":[{},{}]", expected.0, expected.1)),
            "got: {wire}"
        );
    }
}

#[test]
fn render_axis_bounds_are_enforced_at_the_wire() {
    for bad in ["0", "4097", "[0, 448]", "[448, 4097]"] {
        let json = format!(r#"{{"type": "image", "role": "image/primary", "render": {bad}}}"#);
        let err = serde_json::from_str::<ModelLeaf>(&json).expect_err("bounds");
        assert!(err.to_string().contains("between 1 and 4096"), "got: {err}");
    }
    let err = serde_json::from_str::<ModelLeaf>(
        r#"{"type": "image", "role": "image/primary", "render": [448]}"#,
    )
    .expect_err("length");
    assert!(
        err.to_string()
            .contains("an integer or a pair [height, width], got 1"),
        "got: {err}"
    );
    assert!(
        serde_json::from_str::<ModelLeaf>(
            r#"{"type": "image", "role": "image/primary", "render": [1, 4096]}"#
        )
        .is_ok()
    );
}

#[test]
fn offsets_and_stack_pad_default_off_and_stay_off_the_wire() {
    let input = image("");
    let ModelLeaf::Image(img) = &input else {
        panic!("expected image")
    };
    assert_eq!(img.offsets, None);
    assert_eq!(img.stack_pad, super::StackPad::First);
    let wire = serde_json::to_string(&input).unwrap();
    for field in ["offsets", "stack_pad"] {
        assert!(!wire.contains(field), "{field} leaked into {wire}");
    }
}

#[test]
fn offsets_and_stack_pad_round_trip_when_set() {
    let input = image(r#", "stack": 4, "offsets": [-6, -4, -2, 0], "stack_pad": "black""#);
    let ModelLeaf::Image(img) = &input else {
        panic!("expected image")
    };
    assert_eq!(img.offsets.as_deref(), Some(&[-6, -4, -2, 0][..]));
    assert_eq!(img.stack_pad, super::StackPad::Black);
    let wire = serde_json::to_string(&input).unwrap();
    assert!(wire.contains("\"offsets\":[-6,-4,-2,0]"), "got: {wire}");
    assert!(wire.contains("\"stack_pad\":\"black\""), "got: {wire}");
}

#[test]
fn a_wrong_typed_offset_reads_in_domain_language() {
    let err = serde_json::from_str::<ModelLeaf>(
        r#"{"type": "image", "role": "image/primary", "offsets": [-2.5, 0]}"#,
    )
    .expect_err("element type");
    assert!(err.to_string().contains("a whole number"), "got: {err}");
    assert!(
        !err.to_string().contains("i32"),
        "leaks the wire type: {err}"
    );
    assert!(
        serde_json::from_str::<ModelLeaf>(
            r#"{"type": "image", "role": "image/primary", "offsets": [3, 1]}"#
        )
        .is_ok()
    );
}

#[test]
fn tagged_payload_captures_unknown_field_for_round_trip() {
    let input = image(r#", "layuot": "chw""#);
    let ModelLeaf::Image(img) = &input else {
        panic!("expected image")
    };
    assert_eq!(img.layout, ImageLayout::Hwc);
    assert_eq!(img.unknown.get("layuot"), Some(&serde_json::json!("chw")));
    assert!(!img.unknown.contains_key("type"));
    assert!(serde_json::to_string(&input).unwrap().contains("layuot"));
}
