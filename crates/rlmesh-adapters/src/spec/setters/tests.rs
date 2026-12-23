use super::role;
use crate::spec::{
    AcceptSet, Action, ActionEncoding, Actuator, CustomEncoding, Field, FitMode, FrameRef, Image,
    ImageLayout, ImageTag, Normalize, PartSource, Polarity, Provenance, RotationEncoding,
    RotationLiteral, StackPad, State, StateContainer, StateEncoding, StateTag, Text, TextContainer,
    Timing,
};

const ROLE: &str = "proprio/eef_rot";

fn check<T: PartialEq + std::fmt::Debug>(rows: Vec<(&str, T, T)>) {
    for (setter, built, expected) in rows {
        assert_eq!(built, expected, "setter `{setter}`");
    }
}

fn frame() -> Option<FrameRef> {
    Some(FrameRef::from("base"))
}

fn labels() -> Option<Vec<String>> {
    Some(vec!["x".to_owned(), "y".to_owned()])
}

fn custom() -> CustomEncoding {
    CustomEncoding::new(RotationEncoding::Rot6d).from_base("pkg.mod:repack")
}

#[test]
fn each_image_setter_sets_the_field_it_names() {
    let base = || Image::new("image/primary");
    check(vec![
        (
            "part",
            base().part("head"),
            Image {
                part: Some("head".into()),
                ..base()
            },
        ),
        (
            "height",
            base().height(240),
            Image {
                height: Some(240),
                ..base()
            },
        ),
        (
            "width",
            base().width(320),
            Image {
                width: Some(320),
                ..base()
            },
        ),
        (
            "size",
            base().size(224),
            Image {
                height: Some(224),
                width: Some(224),
                ..base()
            },
        ),
        (
            "layout",
            base().layout(ImageLayout::Chw),
            Image {
                layout: ImageLayout::Chw,
                ..base()
            },
        ),
        (
            "channels",
            base().channels(3),
            Image {
                channels: Some(3),
                ..base()
            },
        ),
        (
            "dtype",
            base().dtype("float32"),
            Image {
                dtype: "float32".into(),
                ..base()
            },
        ),
        (
            "normalize",
            base().normalize(Normalize::Range(-1.0, 1.0)),
            Image {
                normalize: Normalize::Range(-1.0, 1.0),
                ..base()
            },
        ),
        (
            "lead_dims",
            base().lead_dims(1),
            Image {
                lead_dims: 1,
                ..base()
            },
        ),
        (
            "upside_down",
            base().upside_down(),
            Image {
                upside_down: true,
                ..base()
            },
        ),
        (
            "resample",
            base().resample("lanczos"),
            Image {
                resample: "lanczos".into(),
                ..base()
            },
        ),
        (
            "allow_upscale",
            base().allow_upscale(),
            Image {
                allow_upscale: true,
                ..base()
            },
        ),
        (
            "fit",
            base().fit(FitMode::Crop),
            Image {
                fit: Some(AcceptSet::single(FitMode::Crop)),
                ..base()
            },
        ),
        (
            "fits",
            base().fits([FitMode::Crop, FitMode::Pad]),
            Image {
                fit: AcceptSet::of([FitMode::Crop, FitMode::Pad]),
                ..base()
            },
        ),
        ("fits", base().fit(FitMode::Crop).fits([]), base()),
        (
            "optional",
            base().optional(),
            Image {
                optional: true,
                ..base()
            },
        ),
        (
            "fill",
            base().fill(128),
            Image {
                fill: Some(128),
                ..base()
            },
        ),
        ("stack", base().stack(4), Image { stack: 4, ..base() }),
        (
            "crop",
            base().crop(0.9),
            Image {
                crop: Some(0.9),
                ..base()
            },
        ),
        (
            "crop_area",
            base().crop_area(0.8),
            Image {
                crop_area: Some(0.8),
                ..base()
            },
        ),
        (
            "crop_mode",
            base().crop_mode("slice"),
            Image {
                crop_mode: "slice".into(),
                ..base()
            },
        ),
        (
            "jpeg_quality",
            base().jpeg_quality(95),
            Image {
                jpeg_quality: Some(95),
                ..base()
            },
        ),
        (
            "channel_order",
            base().channel_order("bgr"),
            Image {
                channel_order: "bgr".into(),
                ..base()
            },
        ),
        (
            "render",
            base().render(480, 640),
            Image {
                render: Some((480, 640)),
                ..base()
            },
        ),
        (
            "offsets",
            base().offsets([-2, 0]),
            Image {
                offsets: Some(vec![-2, 0]),
                ..base()
            },
        ),
        (
            "stride",
            base().stack(4).stride(2),
            Image {
                stack: 4,
                offsets: Some(vec![-6, -4, -2, 0]),
                ..base()
            },
        ),
        (
            "stack_pad",
            base().stack_pad(StackPad::Black),
            Image {
                stack_pad: StackPad::Black,
                ..base()
            },
        ),
    ]);
}

#[test]
fn each_state_part_setter_sets_the_field_it_names() {
    use crate::spec::ConcatPart;
    let base = || role(ROLE);
    let rot6d = || StateEncoding::Native(AcceptSet::single(RotationEncoding::Rot6d));
    let literal = RotationLiteral {
        encoding: RotationEncoding::Rot6d,
        value: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    };
    check(vec![
        ("role()", base(), ConcatPart::new(ROLE)),
        (
            "source",
            base().source(PartSource::Action),
            ConcatPart {
                source: PartSource::Action,
                ..base()
            },
        ),
        (
            "encoding",
            base().encoding(RotationEncoding::Rot6d),
            ConcatPart {
                encoding: Some(rot6d()),
                ..base()
            },
        ),
        (
            "encoding",
            base().encoding(custom()),
            ConcatPart {
                encoding: Some(StateEncoding::Custom(custom())),
                ..base()
            },
        ),
        (
            "encodings",
            base().encodings([RotationEncoding::Rot6d, RotationEncoding::QuatXyzw]),
            ConcatPart {
                encoding: AcceptSet::of([RotationEncoding::Rot6d, RotationEncoding::QuatXyzw])
                    .map(StateEncoding::Native),
                ..base()
            },
        ),
        (
            "dim",
            base().dim(3),
            ConcatPart {
                dim: Some(3),
                ..base()
            },
        ),
        (
            "index",
            base().index(1),
            ConcatPart {
                index: Some(1),
                ..base()
            },
        ),
        (
            "range",
            base().range(-1.0, 1.0),
            ConcatPart {
                range: Some((-1.0, 1.0)),
                ..base()
            },
        ),
        (
            "optional",
            base().optional(),
            ConcatPart {
                optional: true,
                ..base()
            },
        ),
        (
            "fill",
            base().fill(0.5),
            ConcatPart {
                fill: 0.5,
                ..base()
            },
        ),
        (
            "post_rotate",
            base().post_rotate(literal.clone()),
            ConcatPart {
                post_rotate: Some(literal),
                ..base()
            },
        ),
        (
            "scale",
            base().scale(2.0),
            ConcatPart {
                scale: Some(2.0),
                ..base()
            },
        ),
        (
            "offset",
            base().offset(0.1),
            ConcatPart {
                offset: Some(0.1),
                ..base()
            },
        ),
        (
            "axis_scale",
            base().axis_scale([1.0, 2.0]),
            ConcatPart {
                axis_scale: Some(vec![1.0, 2.0]),
                ..base()
            },
        ),
        (
            "axis_offset",
            base().axis_offset([0.1, 0.2]),
            ConcatPart {
                axis_offset: Some(vec![0.1, 0.2]),
                ..base()
            },
        ),
        (
            "frame",
            base().frame("base"),
            ConcatPart {
                frame: frame(),
                ..base()
            },
        ),
        (
            "provenance",
            base().provenance(Provenance::Sensed),
            ConcatPart {
                provenance: Some(AcceptSet::single(Provenance::Sensed)),
                ..base()
            },
        ),
        (
            "provenances",
            base().provenances([Provenance::Sensed, Provenance::Estimated]),
            ConcatPart {
                provenance: AcceptSet::of([Provenance::Sensed, Provenance::Estimated]),
                ..base()
            },
        ),
        (
            "part",
            base().part("left_arm"),
            ConcatPart {
                part: Some("left_arm".into()),
                ..base()
            },
        ),
        (
            "labels",
            base().labels(["x", "y"]),
            ConcatPart {
                labels: labels(),
                ..base()
            },
        ),
        (
            "polarity",
            base().polarity(Polarity::Open),
            ConcatPart {
                polarity: Some(Polarity::Open),
                ..base()
            },
        ),
    ]);
}

#[test]
fn each_state_setter_sets_the_field_it_names() {
    let base = || State::new([role(ROLE)]);
    check(vec![
        (
            "pad_to",
            base().pad_to(8),
            State {
                pad_to: Some(8),
                ..base()
            },
        ),
        (
            "dtype",
            base().dtype("float64"),
            State {
                dtype: "float64".into(),
                ..base()
            },
        ),
        (
            "reshape",
            base().reshape([2, -1]),
            State {
                reshape: Some(vec![2, -1]),
                ..base()
            },
        ),
        (
            "container",
            base().container(StateContainer::List),
            State {
                container: StateContainer::List,
                ..base()
            },
        ),
        (
            "clip",
            base().clip(-1.0, 1.0),
            State {
                clip: Some((-1.0, 1.0)),
                ..base()
            },
        ),
    ]);
}

#[test]
fn each_text_and_timing_setter_sets_the_field_it_names() {
    let base = || Text::new("instruction");
    check(vec![
        (
            "container",
            base().container(TextContainer::List),
            Text {
                container: TextContainer::List,
                ..base()
            },
        ),
        (
            "fill",
            base().fill("pick"),
            Text {
                fill: Some("pick".into()),
                ..base()
            },
        ),
    ]);
    assert_eq!(
        Timing::default().execution(8),
        Timing {
            execution: Some(8),
            tick_hz: None,
        }
    );
}

#[test]
fn each_actuator_and_action_setter_sets_the_field_it_names() {
    let base = || Actuator::new("action/delta_eef_rot", 6);
    check(vec![
        (
            "new",
            base(),
            Actuator {
                role: Some("action/delta_eef_rot".into()),
                dim: 6,
                ..Default::default()
            },
        ),
        (
            "encoding",
            base().encoding(RotationEncoding::Rot6d),
            Actuator {
                encoding: Some(ActionEncoding::Native(RotationEncoding::Rot6d)),
                ..base()
            },
        ),
        (
            "encoding",
            base().encoding(custom()),
            Actuator {
                encoding: Some(ActionEncoding::Custom(custom())),
                ..base()
            },
        ),
        (
            "range",
            base().range(-1.0, 1.0),
            Actuator {
                range: Some((-1.0, 1.0)),
                ..base()
            },
        ),
        (
            "binary",
            base().binary(),
            Actuator {
                binary: true,
                ..base()
            },
        ),
        (
            "scale",
            base().scale(2.0),
            Actuator {
                scale: Some(2.0),
                ..base()
            },
        ),
        (
            "offset",
            base().offset(0.1),
            Actuator {
                offset: Some(0.1),
                ..base()
            },
        ),
        (
            "axis_scale",
            base().axis_scale([1.0, 2.0]),
            Actuator {
                axis_scale: Some(vec![1.0, 2.0]),
                ..base()
            },
        ),
        (
            "axis_offset",
            base().axis_offset([0.1, 0.2]),
            Actuator {
                axis_offset: Some(vec![0.1, 0.2]),
                ..base()
            },
        ),
        (
            "invert",
            base().invert(),
            Actuator {
                invert: true,
                ..base()
            },
        ),
        (
            "threshold",
            base().threshold(0.5),
            Actuator {
                threshold: Some(0.5),
                ..base()
            },
        ),
        (
            "clip",
            base().clip(),
            Actuator {
                clip: true,
                ..base()
            },
        ),
        (
            "fill",
            base().fill(0.5),
            Actuator {
                fill: 0.5,
                ..base()
            },
        ),
        (
            "optional",
            base().optional(),
            Actuator {
                optional: true,
                ..base()
            },
        ),
        (
            "frame",
            base().frame("base"),
            Actuator {
                frame: frame(),
                ..base()
            },
        ),
        (
            "reference",
            base().reference("current"),
            Actuator {
                reference: Some(FrameRef::from("current")),
                ..base()
            },
        ),
        (
            "part",
            base().part("left_arm"),
            Actuator {
                part: Some("left_arm".into()),
                ..base()
            },
        ),
        (
            "labels",
            base().labels(["x", "y"]),
            Actuator {
                labels: labels(),
                ..base()
            },
        ),
        (
            "polarity",
            base().polarity(Polarity::Close),
            Actuator {
                polarity: Some(Polarity::Close),
                ..base()
            },
        ),
        (
            "unit",
            base().unit(0.05),
            Actuator {
                unit: Some(0.05),
                ..base()
            },
        ),
    ]);
    let action = || Action::new([base()]);
    assert_eq!(
        action().clip(-1.0, 1.0),
        Action {
            clip: Some((-1.0, 1.0)),
            ..action()
        }
    );
}

#[test]
fn each_image_tag_setter_sets_the_field_it_names() {
    let base = || ImageTag::new("image/primary");
    check(vec![
        (
            "layout",
            base().layout(ImageLayout::Chw),
            ImageTag {
                layout: ImageLayout::Chw,
                ..base()
            },
        ),
        (
            "upside_down",
            base().upside_down(),
            ImageTag {
                upside_down: true,
                ..base()
            },
        ),
        (
            "part",
            base().part("head"),
            ImageTag {
                part: Some("head".into()),
                ..base()
            },
        ),
    ]);
}

#[test]
fn each_state_tag_setter_sets_the_field_it_names() {
    let base = || StateTag::new(ROLE);
    let quat = || Some(AcceptSet::single(RotationEncoding::QuatXyzw));
    check(vec![
        (
            "encoding",
            base().encoding(RotationEncoding::QuatXyzw),
            StateTag {
                encoding: quat(),
                ..base()
            },
        ),
        (
            "encodings",
            base().encodings([RotationEncoding::QuatXyzw, RotationEncoding::Rot6d]),
            StateTag {
                encoding: AcceptSet::of([RotationEncoding::QuatXyzw, RotationEncoding::Rot6d]),
                ..base()
            },
        ),
        (
            "range",
            base().range(-1.0, 1.0),
            StateTag {
                range: Some((-1.0, 1.0)),
                ..base()
            },
        ),
        (
            "frame",
            base().frame("base"),
            StateTag {
                frame: frame(),
                ..base()
            },
        ),
        (
            "provenance",
            base().provenance(Provenance::Sensed),
            StateTag {
                provenance: Some(FrameRef::from("sensed")),
                ..base()
            },
        ),
        (
            "part",
            base().part("left_arm"),
            StateTag {
                part: Some("left_arm".into()),
                ..base()
            },
        ),
        (
            "labels",
            base().labels(["x", "y"]),
            StateTag {
                labels: labels(),
                ..base()
            },
        ),
        (
            "polarity",
            base().polarity(Polarity::Open),
            StateTag {
                polarity: Some(Polarity::Open),
                ..base()
            },
        ),
    ]);
}

#[test]
fn each_field_setter_sets_the_field_it_names() {
    let base = || Field::new(ROLE, 4);
    let quat = || Some(AcceptSet::single(RotationEncoding::QuatXyzw));
    check(vec![
        (
            "new",
            base(),
            Field {
                role: Some(ROLE.into()),
                dim: 4,
                ..Default::default()
            },
        ),
        (
            "encoding",
            base().encoding(RotationEncoding::QuatXyzw),
            Field {
                encoding: quat(),
                ..base()
            },
        ),
        (
            "encodings",
            base().encodings([RotationEncoding::QuatXyzw, RotationEncoding::Rot6d]),
            Field {
                encoding: AcceptSet::of([RotationEncoding::QuatXyzw, RotationEncoding::Rot6d]),
                ..base()
            },
        ),
        (
            "range",
            base().range(-1.0, 1.0),
            Field {
                range: Some((-1.0, 1.0)),
                ..base()
            },
        ),
        (
            "frame",
            base().frame("base"),
            Field {
                frame: frame(),
                ..base()
            },
        ),
        (
            "provenance",
            base().provenance(Provenance::Sensed),
            Field {
                provenance: Some(FrameRef::from("sensed")),
                ..base()
            },
        ),
        (
            "part",
            base().part("left_arm"),
            Field {
                part: Some("left_arm".into()),
                ..base()
            },
        ),
        (
            "labels",
            base().labels(["x", "y"]),
            Field {
                labels: labels(),
                ..base()
            },
        ),
        (
            "polarity",
            base().polarity(Polarity::Open),
            Field {
                polarity: Some(Polarity::Open),
                ..base()
            },
        ),
    ]);
}

#[test]
fn each_custom_encoding_setter_sets_the_field_it_names() {
    let base = || CustomEncoding::new(RotationEncoding::Rot6d);
    check(vec![
        (
            "name",
            base().name("mine"),
            CustomEncoding {
                name: "mine".into(),
                ..base()
            },
        ),
        (
            "from_base",
            base().from_base("pkg.mod:to"),
            CustomEncoding {
                from_base: Some("pkg.mod:to".into()),
                ..base()
            },
        ),
        (
            "to_base",
            base().to_base("pkg.mod:from"),
            CustomEncoding {
                to_base: Some("pkg.mod:from".into()),
                ..base()
            },
        ),
    ]);
}
