//! These never validate: parsing and resolving do.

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
        part(part: impl Into<String>) => part = Some(part.into());
        height(height: u32) => height = Some(height);
        width(width: u32) => width = Some(width);
        layout(layout: ImageLayout) => layout = layout;
        channels(channels: u32) => channels = Some(channels);
        dtype(dtype: impl Into<String>) => dtype = dtype.into();
        normalize(normalize: Normalize) => normalize = normalize;
        lead_dims(lead_dims: u32) => lead_dims = lead_dims;
        upside_down() => upside_down = true;
        resample(resample: impl Into<String>) => resample = resample.into();
        allow_upscale() => allow_upscale = true;
        fit(fit: FitMode) => fit = Some(AcceptSet::single(fit));
        /// In preference order; an empty list unsets it.
        fits(fits: impl IntoIterator<Item = FitMode>) => fit = AcceptSet::of(fits);
        optional() => optional = true;
        fill(fill: u8) => fill = Some(fill);
        stack(stack: u32) => stack = stack;
        crop(crop: f64) => crop = Some(crop);
        crop_area(crop_area: f64) => crop_area = Some(crop_area);
        crop_mode(crop_mode: impl Into<String>) => crop_mode = crop_mode.into();
        jpeg_quality(jpeg_quality: u8) => jpeg_quality = Some(jpeg_quality);
        channel_order(channel_order: impl Into<String>)
            => channel_order = channel_order.into();
        render(height: u32, width: u32) => render = Some((height, width));
        offsets(offsets: impl IntoIterator<Item = i32>) => offsets = listed(offsets);
        stack_pad(stack_pad: StackPad) => stack_pad = stack_pad;
    }

    ConcatPart {
        source(source: PartSource) => source = source;
        encoding(encoding: impl Into<StateEncoding>) => encoding = Some(encoding.into());
        /// In preference order; an empty list unsets it.
        encodings(encodings: impl IntoIterator<Item = RotationEncoding>)
            => encoding = AcceptSet::of(encodings).map(StateEncoding::Native);
        dim(dim: u32) => dim = Some(dim);
        index(index: u32) => index = Some(index);
        range(low: f64, high: f64) => range = Some((low, high));
        optional() => optional = true;
        fill(fill: f64) => fill = fill;
        post_rotate(post_rotate: RotationLiteral) => post_rotate = Some(post_rotate);
        scale(scale: f64) => scale = Some(scale);
        offset(offset: f64) => offset = Some(offset);
        axis_scale(axis_scale: impl IntoIterator<Item = f64>) => axis_scale = listed(axis_scale);
        axis_offset(axis_offset: impl IntoIterator<Item = f64>)
            => axis_offset = listed(axis_offset);
        frame(frame: impl Into<FrameRef>) => frame = Some(frame.into());
        provenance(provenance: Provenance)
            => provenance = Some(AcceptSet::single(provenance));
        /// In preference order; an empty list unsets it.
        provenances(provenances: impl IntoIterator<Item = Provenance>)
            => provenance = AcceptSet::of(provenances);
        part(part: impl Into<String>) => part = Some(part.into());
        labels(labels: impl IntoIterator<Item = impl Into<String>>) => labels = strings(labels);
        polarity(polarity: Polarity) => polarity = Some(polarity);
        unit(unit: f64) => unit = Some(unit);
    }

    State {
        pad_to(pad_to: u32) => pad_to = Some(pad_to);
        dtype(dtype: impl Into<String>) => dtype = dtype.into();
        reshape(reshape: impl IntoIterator<Item = i64>) => reshape = listed(reshape);
        container(container: StateContainer) => container = container;
        clip(low: f64, high: f64) => clip = Some((low, high));
    }

    Text {
        container(container: TextContainer) => container = container;
        fill(fill: impl Into<String>) => fill = Some(fill.into());
    }

    Timing {
        execution(execution: u32) => execution = Some(execution);
        tick_hz(tick_hz: f64) => tick_hz = Some(tick_hz);
    }

    Actuator {
        encoding(encoding: impl Into<ActionEncoding>) => encoding = Some(encoding.into());
        range(low: f64, high: f64) => range = Some((low, high));
        binary() => binary = true;
        scale(scale: f64) => scale = Some(scale);
        offset(offset: f64) => offset = Some(offset);
        axis_scale(axis_scale: impl IntoIterator<Item = f64>) => axis_scale = listed(axis_scale);
        axis_offset(axis_offset: impl IntoIterator<Item = f64>)
            => axis_offset = listed(axis_offset);
        invert() => invert = true;
        threshold(threshold: f64) => threshold = Some(threshold);
        clip() => clip = true;
        fill(fill: f64) => fill = fill;
        optional() => optional = true;
        frame(frame: impl Into<FrameRef>) => frame = Some(frame.into());
        reference(reference: impl Into<FrameRef>) => reference = Some(reference.into());
        part(part: impl Into<String>) => part = Some(part.into());
        labels(labels: impl IntoIterator<Item = impl Into<String>>) => labels = strings(labels);
        polarity(polarity: Polarity) => polarity = Some(polarity);
        unit(unit: f64) => unit = Some(unit);
    }

    Action {
        clip(low: f64, high: f64) => clip = Some((low, high));
    }

    ImageTag {
        layout(layout: ImageLayout) => layout = layout;
        upside_down() => upside_down = true;
        part(part: impl Into<String>) => part = Some(part.into());
    }

    StateTag {
        encoding(encoding: RotationEncoding)
            => encoding = Some(AcceptSet::single(encoding));
        /// The env's own first; an empty list unsets it.
        encodings(encodings: impl IntoIterator<Item = RotationEncoding>)
            => encoding = AcceptSet::of(encodings);
        range(low: f64, high: f64) => range = Some((low, high));
        frame(frame: impl Into<FrameRef>) => frame = Some(frame.into());
        provenance(provenance: Provenance) => provenance = provenance_ref(provenance);
        part(part: impl Into<String>) => part = Some(part.into());
        labels(labels: impl IntoIterator<Item = impl Into<String>>) => labels = strings(labels);
        polarity(polarity: Polarity) => polarity = Some(polarity);
        unit(unit: f64) => unit = Some(unit);
    }

    Field {
        encoding(encoding: RotationEncoding)
            => encoding = Some(AcceptSet::single(encoding));
        /// The env's own first; an empty list unsets it.
        encodings(encodings: impl IntoIterator<Item = RotationEncoding>)
            => encoding = AcceptSet::of(encodings);
        range(low: f64, high: f64) => range = Some((low, high));
        frame(frame: impl Into<FrameRef>) => frame = Some(frame.into());
        provenance(provenance: Provenance) => provenance = provenance_ref(provenance);
        part(part: impl Into<String>) => part = Some(part.into());
        labels(labels: impl IntoIterator<Item = impl Into<String>>) => labels = strings(labels);
        polarity(polarity: Polarity) => polarity = Some(polarity);
        unit(unit: f64) => unit = Some(unit);
    }

    CustomEncoding {
        name(name: impl Into<String>) => name = name.into();
        from_base(from_base: impl Into<String>) => from_base = Some(from_base.into());
        to_base(to_base: impl Into<String>) => to_base = Some(to_base.into());
    }
}

impl Image {
    pub fn size(self, size: u32) -> Self {
        self.height(size).width(size)
    }

    /// Call it after `stack`: `stack(4).stride(2)` sets `offsets` to `[-6, -4, -2, 0]`.
    pub fn stride(self, stride: u32) -> Self {
        let stack = i64::from(self.stack);
        let offsets = (0..stack)
            .map(|step| i32::try_from(-(stack - 1 - step) * i64::from(stride)).unwrap_or(i32::MIN));
        self.offsets(offsets)
    }
}

#[cfg(test)]
mod tests;
