use super::Image;
use crate::spec::{ImageLayout, ModelLeaf};

fn image(extra: &str) -> ModelLeaf {
    let json = format!(r#"{{"type": "image", "role": "image/primary"{extra}}}"#);
    serde_json::from_str(&json).expect("parse")
}

fn image_of(leaf: &ModelLeaf) -> &Image {
    let ModelLeaf::Image(image) = leaf else {
        panic!("expected image")
    };
    image
}

#[test]
fn a_bare_image_takes_the_defaults_and_keeps_them_off_the_wire() {
    let input = image("");
    let img = image_of(&input);
    assert_eq!(img.part, None);
    assert_eq!(img.stack, 1);
    assert_eq!(img.fill, None);
    assert_eq!((img.crop, img.crop_area), (None, None));
    assert_eq!(
        (img.crop_mode.as_str(), img.channel_order.as_str()),
        ("zoom", "rgb")
    );
    assert_eq!(img.jpeg_quality, None);
    assert_eq!(img.render, None);
    assert_eq!(img.offsets, None);
    assert_eq!(img.stack_pad, super::StackPad::First);
    let wire = serde_json::to_string(&input).unwrap();
    for field in [
        "part",
        "stack",
        "fill",
        "crop",
        "crop_area",
        "crop_mode",
        "channel_order",
        "jpeg_quality",
        "render",
        "offsets",
        "stack_pad",
    ] {
        assert!(!wire.contains(field), "{field} leaked into {wire}");
    }
}

#[test]
fn an_optional_field_round_trips_when_set() {
    type Set = fn(&mut Image);
    let rows: [(&str, &str, Set, &[&str]); 5] = [
        (
            "part",
            r#", "part": "left_arm""#,
            |img| img.part = Some("left_arm".to_owned()),
            &[r#""part":"left_arm""#],
        ),
        (
            "stack",
            r#", "stack": 4"#,
            |img| img.stack = 4,
            &["\"stack\":4"],
        ),
        (
            "fill",
            r#", "fill": 128"#,
            |img| img.fill = Some(128),
            &["\"fill\":128"],
        ),
        (
            "crop and channel order",
            r#", "crop_area": 0.9, "crop_mode": "slice", "channel_order": "bgr""#,
            |img| {
                img.crop_area = Some(0.9);
                img.crop_mode = "slice".to_owned();
                img.channel_order = "bgr".to_owned();
            },
            &[
                "\"crop_area\":0.9",
                "\"crop_mode\":\"slice\"",
                "\"channel_order\":\"bgr\"",
            ],
        ),
        (
            "offsets and stack pad",
            r#", "stack": 4, "offsets": [-6, -4, -2, 0], "stack_pad": "black""#,
            |img| {
                img.stack = 4;
                img.offsets = Some(vec![-6, -4, -2, 0]);
                img.stack_pad = super::StackPad::Black;
            },
            &["\"offsets\":[-6,-4,-2,0]", "\"stack_pad\":\"black\""],
        ),
    ];
    let bare = image_of(&image("")).clone();
    for (case, extra, set, wire_fragments) in rows {
        let input = image(extra);
        let mut expected = bare.clone();
        set(&mut expected);
        assert_eq!(image_of(&input), &expected, "{case}");
        let direct: Image =
            serde_json::from_str(&format!(r#"{{"role": "image/primary"{extra}}}"#)).expect(case);
        assert_eq!(direct, expected, "{case}: parsed as a bare Image");
        let wire = serde_json::to_string(&input).unwrap();
        for fragment in wire_fragments {
            assert!(
                wire.contains(fragment),
                "{case}: {fragment} missing from {wire}"
            );
        }
    }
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
    for bad in ["-448", "448.5", "[-1, 448]"] {
        let json = format!(r#"{{"type": "image", "role": "image/primary", "render": {bad}}}"#);
        let err = serde_json::from_str::<ModelLeaf>(&json).expect_err("sign and type");
        assert!(
            err.to_string().contains("non-negative integer"),
            "got: {err}"
        );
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
