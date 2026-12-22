//! Chained setters on the v1 leaf types: each takes the value by `self`, sets the field it
//! names, and returns it. They never validate; parsing and resolution do.

use super::action::{Action, Actuator};
use super::conventions::Polarity;
use super::custom_encoding::{ActionEncoding, CustomEncoding, StateEncoding};
use super::env_tags::{Field, ImageTag, StateTag};
use super::layouts::{FitMode, ImageLayout};
use super::model::{
    ConcatPart, Image, Normalize, PartSource, StackPad, State, StateContainer, Text, TextContainer,
    Timing,
};
use super::rotations::RotationEncoding;
use super::{AcceptSet, FrameRef, Provenance, RotationLiteral};

/// A state part reading `role`, every other field at its default: [`ConcatPart::new`].
pub fn role(role: impl Into<String>) -> ConcatPart {
    ConcatPart::new(role)
}

macro_rules! setters {
    ($($ty:ty {
        $($(#[$doc:meta])* $name:ident($($arg:ident: $arg_ty:ty),*) => $field:ident = $value:expr;)*
    })*) => {$(
        impl $ty {$(
            $(#[$doc])*
            pub fn $name(mut self, $($arg: $arg_ty),*) -> Self {
                self.$field = $value;
                self
            }
        )*}
    )*};
}

fn strings(values: impl IntoIterator<Item = impl Into<String>>) -> Option<Vec<String>> {
    Some(values.into_iter().map(Into::into).collect())
}

fn listed<T>(values: impl IntoIterator<Item = T>) -> Option<Vec<T>> {
    Some(values.into_iter().collect())
}

fn provenance_ref(provenance: Provenance) -> Option<FrameRef> {
    Some(FrameRef::from(provenance.as_str()))
}

setters! {
    Image {
        /// The body part the wanted camera sits on, when the role repeats across a body.
        part(part: impl Into<String>) => part = Some(part.into());
        /// The target height in pixels.
        height(height: u32) => height = Some(height);
        /// The target width in pixels.
        width(width: u32) => width = Some(width);
        /// The axis layout the model takes.
        layout(layout: ImageLayout) => layout = layout;
        /// The channel count the model expects.
        channels(channels: u32) => channels = Some(channels);
        /// The element type the pixels are cast to.
        dtype(dtype: impl Into<String>) => dtype = dtype.into();
        /// Whether, and into what range, 8-bit pixels are mapped before the cast.
        normalize(normalize: Normalize) => normalize = normalize;
        /// The number of leading batch axes the model expects.
        lead_dims(lead_dims: u32) => lead_dims = lead_dims;
        /// The model was trained on frames rotated 180 degrees.
        upside_down() => upside_down = true;
        /// The resize algorithm the training pipeline used, one of
        /// [`RESAMPLES`](crate::v1::RESAMPLES).
        resample(resample: impl Into<String>) => resample = resample.into();
        /// Permit the resize to upscale.
        allow_upscale() => allow_upscale = true;
        /// The one way an aspect-changing resize is reconciled.
        fit(fit: FitMode) => fit = Some(AcceptSet::single(fit));
        /// The ways an aspect-changing resize may be reconciled, in preference order; an empty
        /// list unsets it.
        fits(fits: impl IntoIterator<Item = FitMode>) => fit = AcceptSet::of(fits);
        /// Zero-fill a frame when the env lacks this camera, instead of failing resolution.
        optional() => optional = true;
        /// The raw 8-bit fill level of an absent optional camera.
        fill(fill: u8) => fill = Some(fill);
        /// The number of consecutive frames stacked on a new leading axis.
        stack(stack: u32) => stack = stack;
        /// The side fraction of the frame a center crop keeps.
        crop(crop: f64) => crop = Some(crop);
        /// The area fraction of the frame a center crop keeps.
        crop_area(crop_area: f64) => crop_area = Some(crop_area);
        /// How the crop box is taken, one of [`CROP_MODES`](crate::v1::CROP_MODES).
        crop_mode(crop_mode: impl Into<String>) => crop_mode = crop_mode.into();
        /// The quality of a JPEG round-trip applied before the crop and resize.
        jpeg_quality(jpeg_quality: u8) => jpeg_quality = Some(jpeg_quality);
        /// The channel order the model was trained on, one of
        /// [`CHANNEL_ORDERS`](crate::v1::CHANNEL_ORDERS).
        channel_order(channel_order: impl Into<String>)
            => channel_order = channel_order.into();
        /// The camera resolution the model was trained against; `render(224, 224)` for a square.
        render(height: u32, width: u32) => render = Some((height, width));
        /// The frame window the stack gathers, as non-positive offsets ending at `0`.
        offsets(offsets: impl IntoIterator<Item = i32>) => offsets = listed(offsets);
        /// What fills the window before an episode has produced enough frames.
        stack_pad(stack_pad: StackPad) => stack_pad = stack_pad;
    }

    ConcatPart {
        /// Where the value comes from: the env's observation or the model's previous action.
        source(source: PartSource) => source = source;
        /// The rotation encoding the model reads: a native one, or a [`CustomEncoding`].
        encoding(encoding: impl Into<StateEncoding>) => encoding = Some(encoding.into());
        /// The native rotation encodings the model accepts, in preference order; an empty list
        /// unsets it.
        encodings(encodings: impl IntoIterator<Item = RotationEncoding>)
            => encoding = AcceptSet::of(encodings).map(StateEncoding::Native);
        /// Truncate the value to its leading `dim` elements.
        dim(dim: u32) => dim = Some(dim);
        /// Select the one element at `index`.
        index(index: u32) => index = Some(index);
        /// The `(low, high)` range the model reads the value in.
        range(low: f64, high: f64) => range = Some((low, high));
        /// Zero-fill this part when the env does not declare the role.
        optional() => optional = true;
        /// The value an absent optional part, or a constant part, carries.
        fill(fill: f64) => fill = fill;
        /// The rotation right-multiplied onto the env's before it is re-encoded.
        post_rotate(post_rotate: RotationLiteral) => post_rotate = Some(post_rotate);
        /// One multiplier for every element.
        scale(scale: f64) => scale = Some(scale);
        /// One addend for every element, applied after `scale`.
        offset(offset: f64) => offset = Some(offset);
        /// One multiplier per element.
        axis_scale(axis_scale: impl IntoIterator<Item = f64>) => axis_scale = listed(axis_scale);
        /// One addend per element, applied after `axis_scale`.
        axis_offset(axis_offset: impl IntoIterator<Item = f64>)
            => axis_offset = listed(axis_offset);
        /// The coordinate frame the model reads this part in.
        frame(frame: impl Into<FrameRef>) => frame = Some(frame.into());
        /// The one source the value must come from.
        provenance(provenance: Provenance)
            => provenance = Some(AcceptSet::single(provenance));
        /// The sources the value may come from, in preference order; an empty list unsets it.
        provenances(provenances: impl IntoIterator<Item = Provenance>)
            => provenance = AcceptSet::of(provenances);
        /// The body part this part belongs to, when the role repeats across a body.
        part(part: impl Into<String>) => part = Some(part.into());
        /// The axis names of this part, in the model's order.
        labels(labels: impl IntoIterator<Item = impl Into<String>>) => labels = strings(labels);
        /// Which way a gripper moves as this value rises.
        polarity(polarity: Polarity) => polarity = Some(polarity);
        /// The SI size of one unit of these values.
        unit(unit: f64) => unit = Some(unit);
    }

    State {
        /// Zero-pad the concatenated vector to `pad_to` elements.
        pad_to(pad_to: u32) => pad_to = Some(pad_to);
        /// The element type of the vector.
        dtype(dtype: impl Into<String>) => dtype = dtype.into();
        /// Reshape the vector to these dims.
        reshape(reshape: impl IntoIterator<Item = i64>) => reshape = listed(reshape);
        /// The container the value is delivered in.
        container(container: StateContainer) => container = container;
        /// Clip the vector to `(low, high)`.
        clip(low: f64, high: f64) => clip = Some((low, high));
    }

    Text {
        /// The container the value is delivered in.
        container(container: TextContainer) => container = container;
        /// The value used when the observation omits the feature.
        fill(fill: impl Into<String>) => fill = Some(fill.into());
    }

    Timing {
        /// The number of actions of each chunk executed before re-planning.
        execution(execution: u32) => execution = Some(execution);
        /// The rate the model was trained to act at.
        tick_hz(tick_hz: f64) => tick_hz = Some(tick_hz);
    }

    Actuator {
        /// The rotation encoding of the component: a native one, or a [`CustomEncoding`].
        encoding(encoding: impl Into<ActionEncoding>) => encoding = Some(encoding.into());
        /// The `(low, high)` range of the component values.
        range(low: f64, high: f64) => range = Some((low, high));
        /// The component is a binary decision.
        binary() => binary = true;
        /// One multiplier for every axis.
        scale(scale: f64) => scale = Some(scale);
        /// One addend for every axis, applied after `scale`.
        offset(offset: f64) => offset = Some(offset);
        /// One multiplier per axis, in this side's label order.
        axis_scale(axis_scale: impl IntoIterator<Item = f64>) => axis_scale = listed(axis_scale);
        /// One addend per axis, applied after `axis_scale`.
        axis_offset(axis_offset: impl IntoIterator<Item = f64>)
            => axis_offset = listed(axis_offset);
        /// Reverse the command.
        invert() => invert = true;
        /// The value a binary command switches at.
        threshold(threshold: f64) => threshold = Some(threshold);
        /// Clamp the mapped value to the actuator's `range`.
        clip() => clip = true;
        /// The constant an opaque or absent optional actuator emits.
        fill(fill: f64) => fill = fill;
        /// Fill the actuator with `fill` when no model output declares its role.
        optional() => optional = true;
        /// The coordinate frame a Cartesian command's axes are expressed in.
        frame(frame: impl Into<FrameRef>) => frame = Some(frame.into());
        /// What a delta command is integrated against.
        reference(reference: impl Into<FrameRef>) => reference = Some(reference.into());
        /// The body part this actuator drives, when the role repeats across a body.
        part(part: impl Into<String>) => part = Some(part.into());
        /// The axis names this actuator drives, in this side's order.
        labels(labels: impl IntoIterator<Item = impl Into<String>>) => labels = strings(labels);
        /// Which way a gripper moves as this command rises.
        polarity(polarity: Polarity) => polarity = Some(polarity);
        /// The SI size of one unit of this command.
        unit(unit: f64) => unit = Some(unit);
    }

    Action {
        /// Clip the whole action vector to `(low, high)`.
        clip(low: f64, high: f64) => clip = Some((low, high));
    }

    ImageTag {
        /// The axis layout the env emits.
        layout(layout: ImageLayout) => layout = layout;
        /// The env emits frames rotated 180 degrees.
        upside_down() => upside_down = true;
        /// The body part this camera sits on, when the role repeats across a body.
        part(part: impl Into<String>) => part = Some(part.into());
    }

    StateTag {
        /// The rotation encoding the env emits.
        encoding(encoding: RotationEncoding)
            => encoding = Some(AcceptSet::single(encoding));
        /// The rotation encodings the entry may be read as, in preference order; an empty list
        /// unsets it.
        encodings(encodings: impl IntoIterator<Item = RotationEncoding>)
            => encoding = AcceptSet::of(encodings);
        /// The `(low, high)` range of the values.
        range(low: f64, high: f64) => range = Some((low, high));
        /// The coordinate frame the values are expressed in.
        frame(frame: impl Into<FrameRef>) => frame = Some(frame.into());
        /// Where the values come from.
        provenance(provenance: Provenance) => provenance = provenance_ref(provenance);
        /// The body part this entry belongs to, when the role repeats across a body.
        part(part: impl Into<String>) => part = Some(part.into());
        /// The axis names of this entry, in the order the env emits them.
        labels(labels: impl IntoIterator<Item = impl Into<String>>) => labels = strings(labels);
        /// Which way a gripper moves as this value rises.
        polarity(polarity: Polarity) => polarity = Some(polarity);
        /// The SI size of one unit of these values.
        unit(unit: f64) => unit = Some(unit);
    }

    Field {
        /// The rotation encoding of this field's slice.
        encoding(encoding: RotationEncoding)
            => encoding = Some(AcceptSet::single(encoding));
        /// The rotation encodings the slice may be read as, in preference order; an empty list
        /// unsets it.
        encodings(encodings: impl IntoIterator<Item = RotationEncoding>)
            => encoding = AcceptSet::of(encodings);
        /// The `(low, high)` range of this field's slice.
        range(low: f64, high: f64) => range = Some((low, high));
        /// The coordinate frame the slice is expressed in.
        frame(frame: impl Into<FrameRef>) => frame = Some(frame.into());
        /// Where the slice's values come from.
        provenance(provenance: Provenance) => provenance = provenance_ref(provenance);
        /// The body part this field belongs to, when the role repeats across a body.
        part(part: impl Into<String>) => part = Some(part.into());
        /// The axis names of this field, `dim` of them.
        labels(labels: impl IntoIterator<Item = impl Into<String>>) => labels = strings(labels);
        /// Which way a gripper moves as this value rises.
        polarity(polarity: Polarity) => polarity = Some(polarity);
        /// The SI size of one unit of these values.
        unit(unit: f64) => unit = Some(unit);
    }

    CustomEncoding {
        /// The display name `describe` shows.
        name(name: impl Into<String>) => name = name.into();
        /// The `module:callable` that repacks `base` into the custom form.
        from_base(from_base: impl Into<String>) => from_base = Some(from_base.into());
        /// The `module:callable` that repacks the custom form into `base`.
        to_base(to_base: impl Into<String>) => to_base = Some(to_base.into());
    }
}

impl Image {
    /// A square target: sets `height` and `width` to `size`, as Python's `size=` does.
    pub fn size(self, size: u32) -> Self {
        self.height(size).width(size)
    }

    /// An evenly spaced window over the `stack` set so far, as Python's `stride=` does:
    /// `stack(4).stride(2)` sets `offsets` to `[-6, -4, -2, 0]`. Call it after `stack`.
    pub fn stride(self, stride: u32) -> Self {
        let stack = i64::from(self.stack);
        let offsets = (0..stack)
            .map(|step| i32::try_from(-(stack - 1 - step) * i64::from(stride)).unwrap_or(i32::MIN));
        self.offsets(offsets)
    }
}

#[cfg(test)]
mod tests;
