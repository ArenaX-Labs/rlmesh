use super::*;

pub(crate) fn pid(id: &str) -> ParticipantId {
    ParticipantId::new(id).expect("id")
}

pub(crate) fn arm() -> PartSpec {
    PartSpec {
        path: PartPath::new("arm").expect("path"),
        kind: "x/joints".into(),
        channel: ChannelId(1),
        applied_channel: Some(ChannelId(2)),
        fields: vec![
            FieldSpec::new("pos", DType::F32, &[6]),
            FieldSpec::new("vel", DType::F32, &[6]),
        ],
        hz: 500.0,
        send: "every".into(),
        frame: String::new(),
        names: (0..6).map(|i| format!("j{i}")).collect(),
        encoding: Encoding::Raw,
        max_age: Some(Duration::from_millis(20)),
        command: Some(CommandSpec {
            mode: "position".into(),
            fields: vec![FieldSpec::new("pos", DType::F32, &[6])],
            limits: vec![FieldLimit {
                field: "pos".into(),
                low: vec![-3.0],
                high: vec![3.0],
                max_norm: None,
            }],
            safe_behavior: "stop".into(),
            hold_max: CommandSpec::DEFAULT_HOLD_MAX,
            max_action_age: CommandSpec::DEFAULT_MAX_ACTION_AGE,
            max_clock_error: Duration::from_millis(30),
            merge: MergePolicy::Replace,
            reference: String::new(),
            group: Some("arm".into()),
            binary: false,
            hold_last: true,
            latch: true,
        }),
        attrs: BTreeMap::from([("doc".to_string(), "the arm".to_string())]),
        priority: ChannelPriority::Realtime,
        owner: pid("ur10e"),
        event: false,
        requires: Vec::new(),
        control_hz: 500.0,
    }
}

pub(crate) fn camera() -> PartSpec {
    PartSpec {
        path: PartPath::new("wrist/cam").expect("path"),
        kind: "camera".into(),
        channel: ChannelId(3),
        applied_channel: None,
        fields: vec![FieldSpec::new("image", DType::U8, &[480, 640, 3])],
        hz: 30.0,
        send: "latest(hz=30, max_mbps=8)".into(),
        frame: "wrist_optical".into(),
        names: Vec::new(),
        encoding: Encoding::Jpeg { quality: 80 },
        max_age: None,
        command: None,
        attrs: BTreeMap::new(),
        priority: ChannelPriority::Bulk,
        owner: pid("ur10e"),
        event: false,
        requires: vec!["x.depth".into()],
        control_hz: 0.0,
    }
}

#[test]
fn fields_pack_at_8_aligned_offsets_with_an_8_aligned_stride() {
    let layout = Layout::of(&[
        FieldSpec::new("a", DType::F32, &[3]),
        FieldSpec::new("flag", DType::Bool, &[]),
        FieldSpec::new("b", DType::F64, &[2]),
    ])
    .expect("layout");
    assert_eq!(layout.field(0), Some(0..12));
    assert_eq!(layout.field(1), Some(16..17));
    assert_eq!(layout.field(2), Some(24..40));
    assert_eq!(layout.stride(), Some(40));
    let one = Layout::of(&[FieldSpec::new("x", DType::F32, &[])]).expect("layout");
    assert_eq!(one.stride(), Some(8));
    let packed = layout.pack(&[&[1; 12], &[1], &[2; 16]]).expect("pack");
    assert_eq!(packed.len(), 40);
    assert_eq!(&packed[12..16], &[0; 4], "zero padding");
    assert!(layout.pack(&[&[1; 12], &[1]]).is_err());
    assert_eq!(Layout::Text.pack(&[b"hi"]), Ok(b"hi".to_vec()));
}

#[test]
fn a_value_that_ends_at_its_last_field_is_padded_to_the_stride_and_no_other() {
    let layout = Layout::of(&[
        FieldSpec::new("at", DType::F32, &[3]),
        FieldSpec::new("on", DType::Bool, &[]),
    ])
    .expect("layout");
    assert_eq!((layout.unpadded(), layout.stride()), (Some(17), Some(24)));
    let value = [7_u8; 17];
    let padded = layout.pad(&value);
    assert_eq!((&padded[..17], &padded[17..]), (&value[..], &[0; 7][..]));
    for other in [0, 12, 16, 18, 24, 25] {
        assert_eq!(layout.pad(&vec![7; other]).len(), other);
    }
    let one = Layout::of(&[FieldSpec::new("q", DType::F64, &[])]).expect("layout");
    assert_eq!(one.pad(&[7; 8])[..], [7; 8]);
    let text = Layout::of(&[FieldSpec::new("t", DType::Utf8, &[])]).expect("layout");
    assert_eq!((text.unpadded(), text.pad(b"go").len()), (None, 2));
}

#[test]
fn layouts_enforce_the_caps_and_the_utf8_rule() {
    let field = |n: &str, d, s: &[u32]| FieldSpec::new(n, d, s);
    assert_eq!(
        Layout::of(&[field("text", DType::Utf8, &[])]),
        Ok(Layout::Text)
    );
    for bad in [
        vec![],
        vec![field("t", DType::Utf8, &[]), field("x", DType::F32, &[])],
        vec![field("t", DType::Utf8, &[2])],
        vec![field("x", DType::F32, &[1, 1, 1, 1, 1])],
        vec![field("x", DType::F32, &[0])],
        vec![field("x", DType::F32, &[1 << 14, 1 << 13])],
        vec![field("x", DType::F32, &[2]), field("x", DType::F32, &[2])],
        (0..17)
            .map(|i| field(&format!("f{i}"), DType::U8, &[]))
            .collect(),
    ] {
        assert!(Layout::of(&bad).is_err(), "{bad:?} accepted");
    }
    assert!(Layout::of(&[field("hd", DType::U8, &[1080, 1920, 3])]).is_ok());
    assert!(
        Layout::of(&[field("big", DType::U8, &[4096, 4096, 3])]).is_err(),
        "over 32 MiB"
    );
    for ok in [
        (0..MAX_FIELDS)
            .map(|i| field(&format!("f{i}"), DType::U8, &[]))
            .collect::<Vec<_>>(),
        vec![field("x", DType::F32, &[1, 1, 1, 1])],
        vec![field("x", DType::U8, &[32 << 20])],
    ] {
        assert!(Layout::of(&ok).is_ok(), "{} fields refused", ok.len());
    }
}

#[test]
fn an_envs_values_may_be_larger_than_a_robots() {
    for fields in [
        [FieldSpec::new("x", DType::F32, &[1, 1, 1, 1, 1, 1, 1, 1])],
        [FieldSpec::new("x", DType::U8, &[1 << 30])],
    ] {
        assert!(Layout::of(&fields).is_err());
        assert!(Layout::within(&fields, &PartLimits::ENV).is_ok());
    }
    for fields in [
        [FieldSpec::new("x", DType::F32, &[1; 9])],
        [FieldSpec::new("x", DType::U8, &[(1 << 30) + 1])],
        [FieldSpec::new("x", DType::F64, &[1 << 28])],
    ] {
        assert!(Layout::within(&fields, &PartLimits::ENV).is_err());
    }
}

#[test]
fn payloads_are_checked_against_the_stream() {
    let arm = arm();
    let stream = arm.stream().expect("stream");
    assert_eq!(stream.qualified(), "ur10e:arm");
    assert!(stream.batchable() && !is_applied_path(&stream.path));
    assert!(stream.check_payload(&[0; 48]).is_ok());
    assert!(stream.check_payload(&[0; 44]).is_err());
    let applied = arm.applied_stream().expect("commandable").expect("layout");
    assert_eq!(
        (
            applied.channel,
            applied.path.as_str(),
            applied.layout.stride()
        ),
        (ChannelId(2), "arm/_applied", Some(24))
    );
    assert!(applied.applied && is_applied_path(&applied.path));
    let camera = camera().stream().expect("stream");
    assert!(!camera.batchable());
    assert!(camera.check_payload(&[0; 60_000]).is_ok());
    assert!(camera.check_payload(&[]).is_err());
    assert!(
        camera.check_payload(&vec![0; 921_600 + 16 * 1024]).is_ok(),
        "an encoded image may run 16 KiB over raw"
    );
    assert!(
        camera
            .check_payload(&vec![0; 921_600 + MAX_ENCODED_OVERHEAD + 1])
            .is_err()
    );
    let flags = StreamSpec {
        fields: vec![FieldSpec::new("on", DType::Bool, &[2])],
        layout: Layout::of(&[FieldSpec::new("on", DType::Bool, &[2])]).expect("layout"),
        ..stream.clone()
    };
    assert!(flags.check_payload(&[1, 0, 0, 0, 0, 0, 0, 0]).is_ok());
    assert!(flags.check_payload(&[2, 0, 0, 0, 0, 0, 0, 0]).is_err());
    let text = StreamSpec {
        fields: vec![FieldSpec::new("text", DType::Utf8, &[])],
        layout: Layout::Text,
        ..stream
    };
    assert!(text.check_payload("put the cup down".as_bytes()).is_ok());
    assert!(text.check_payload(&[b'a'; MAX_TEXT_BYTES]).is_ok());
    assert!(text.check_payload(&[0xff, 0xfe]).is_err());
    assert!(text.check_payload(&[b'a'; MAX_TEXT_BYTES + 1]).is_err());
}

#[test]
fn send_policies_parse() {
    assert_eq!(SendPolicy::parse("every"), Ok(SendPolicy::default()));
    assert_eq!(
        SendPolicy::parse("latest(hz=10, max_mbps=8)"),
        Ok(SendPolicy {
            hz: Some(10.0),
            max_mbps: Some(8.0)
        })
    );
    for bad in [
        "",
        "latest()",
        "latest(hz=0)",
        "latest(hz=10, hz=2)",
        "latest(max_mbps=1, max_mbps=2)",
        "latest(fps=3)",
        "batch(10)",
    ] {
        assert!(SendPolicy::parse(bad).is_err(), "{bad:?} accepted");
    }
    assert_eq!(camera().send_policy().max_mbps, Some(8.0));
}

#[test]
fn the_control_period_follows_control_hz_and_defaults_to_1_ms() {
    assert_eq!(arm().control_period(), Duration::from_millis(2));
    assert_eq!(camera().control_period(), Duration::from_millis(1));
}

#[test]
fn rgb8_dims_names_a_u8_three_channel_image() {
    assert_eq!(camera().fields[0].rgb8_dims(), Some((480, 640)));
    for other in [
        FieldSpec::new("rgba", DType::U8, &[2, 2, 4]),
        FieldSpec::new("rgb", DType::F32, &[2, 2, 3]),
        FieldSpec::new("pos", DType::U8, &[3]),
    ] {
        assert_eq!(other.rgb8_dims(), None, "{}", other.name);
    }
}

#[test]
fn dtypes_use_the_v1_codes_and_utf8_is_32() {
    for dtype in DType::ALL {
        assert_eq!(DType::from_code(dtype.code()), Some(dtype));
        assert_eq!(DType::from_name(dtype.name()), Some(dtype));
    }
    assert_eq!(DType::F32.code(), 11);
    assert_eq!(DType::Utf8.code(), 32);
    assert_eq!(DType::from_code(13), None, "no bfloat16");
    assert_eq!(arm().control_period(), Duration::from_millis(2));
}
