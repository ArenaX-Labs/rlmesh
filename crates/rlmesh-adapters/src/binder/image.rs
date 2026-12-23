use std::collections::BTreeMap;

use crate::advisory::Advisory;
use crate::binder::apply::cast;
use crate::binder::bind::{LeafKey, Projections, Result, dtype, err, find_leaf};
use crate::binder::error::ErrorCode;
use crate::binder::fmt::{quoted, quoted_leaf_keys};
use crate::binder::path::NodePath;
use crate::binder::plan::{CropPlan, ImagePlan};
use crate::binder::state::part_suffix;
use crate::host::RESAMPLES;
use crate::roles::registry;
use crate::spec::{CHANNEL_ORDERS, CROP_MODES, EnvImage, Image, StackPad};
use rlmesh_protocol::spec::controller::{ImageLayout, Resample};
use rlmesh_protocol::spec::image::{crop_cut, normalise_table};
use rlmesh_protocol::spec::plan::Fit;
use rlmesh_protocol::spec::projection::Projection;
use rlmesh_protocol::wire::part::DType;

const MAX_STACK_SPAN: i32 = 128;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Crop {
    fraction: f64,
    area: Option<f64>,
    /// Cut to whole pixels before the resize (`slice`), or sampled through by it (`zoom`).
    slice: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CheckedImage {
    resample: Resample,
    dtype: DType,
    crop: Option<Crop>,
}

pub(super) fn check_image(input: &Image, at: &str) -> Result<CheckedImage> {
    if input.fill.is_some() && !input.optional {
        return Err(err(
            ErrorCode::Unsupported,
            format!(
                "model input {at}: fill only applies to an optional camera; \
                 set optional or drop fill"
            ),
        ));
    }
    let resample = Resample::parse(&input.resample)
        .filter(|_| RESAMPLES.contains(&input.resample.as_str()))
        .ok_or_else(|| {
            err(
                ErrorCode::Unsupported,
                format!(
                    "model input {at}: unsupported resample {}; expected one of {RESAMPLES:?}",
                    quoted(&input.resample),
                ),
            )
        })?;
    for (field, value, vocabulary) in [
        ("crop_mode", &input.crop_mode, CROP_MODES),
        ("channel_order", &input.channel_order, CHANNEL_ORDERS),
    ] {
        if !vocabulary.contains(&value.as_str()) {
            return Err(err(
                ErrorCode::Unsupported,
                format!(
                    "model input {at}: unsupported {field} {}; expected one of {vocabulary:?}",
                    quoted(value)
                ),
            ));
        }
    }
    if input.crop.is_some() && input.crop_area.is_some() {
        return Err(err(
            ErrorCode::Unsupported,
            format!(
                "model input {at}: pass crop (a side fraction) or crop_area (an area \
                 fraction), not both"
            ),
        ));
    }
    let crop = input
        .crop
        .or_else(|| input.crop_area.map(f64::sqrt))
        .map(|fraction| Crop {
            fraction,
            area: input.crop_area,
            slice: input.crop_mode == "slice",
        });
    let dtype = dtype(&input.dtype, at)?;
    let whole = |(low, high)| {
        let levels = normalise_table(low, high).map(f64::from);
        cast(&levels, vec![256], dtype).is_ok()
    };
    if !input.normalize.range().is_none_or(whole) {
        return Err(err(
            ErrorCode::Unsupported,
            format!("model input {at}: normalize needs a float dtype; set dtype=\"float32\""),
        ));
    }
    Ok(CheckedImage {
        resample,
        dtype,
        crop,
    })
}

pub(super) fn plan_image(
    model_input: &Image,
    checked: &CheckedImage,
    placement: NodePath,
    images_by_role: &BTreeMap<LeafKey, &EnvImage>,
    unknown_roles: &BTreeMap<String, String>,
    advisories: &mut Vec<Advisory>,
    projections: &mut Projections,
) -> Result<ImagePlan> {
    let at = quoted(&placement.to_string());
    let bound = find_leaf(
        images_by_role,
        &model_input.role,
        model_input.part.as_deref(),
        None,
        &format!("model input {at}"),
        "image role",
        "env",
        advisories,
    )?;
    let (mut env_image, mut part) = match bound {
        Some(bound) => (Some(*bound.feature), bound.part),
        None => (None, model_input.part.clone()),
    };
    if env_image.is_none() {
        crate::binder::bind::reject_referenced_unknown(
            &model_input.role,
            &placement,
            unknown_roles,
        )?;
    }
    if env_image.is_none()
        && !model_input.optional
        && images_by_role.len() == 1
        && model_input.part.is_none()
        && registry::is_sanctioned_role(&model_input.role)
    {
        let ((_, only_part, _), only) = images_by_role.iter().next().expect("one camera");
        projections.apply(
            Projection::RebindCamera,
            format!(
                "model input {at} (role {}) reads the env's only camera (role {})",
                quoted(&model_input.role),
                quoted(&only.role)
            ),
            ErrorCode::MissingRole,
            format!(
                "model input {at} needs camera role {} but the env's only camera has role {}",
                quoted(&model_input.role),
                quoted(&only.role)
            ),
        )?;
        env_image = Some(*only);
        part = only_part.clone();
    }
    let Some(env_image) = env_image else {
        if model_input.optional {
            return zero_fill_image_plan(model_input, checked, placement);
        }
        return Err(err(
            ErrorCode::MissingRole,
            format!(
                "model input {at} wants an image with role {}{} but the env offers {}",
                quoted(&model_input.role),
                part_suffix(model_input.part.as_deref()),
                quoted_leaf_keys(images_by_role)
            ),
        ));
    };
    if let Some(expected) = model_input.channels
        && env_image.channels != 0
        && env_image.channels != expected
    {
        return Err(err(
            ErrorCode::Unsupported,
            format!(
                "model input {at}: expects {expected} channel(s) but the env image has {}; the \
             adapter does not convert between channel counts (e.g. RGB vs grayscale)",
                env_image.channels
            ),
        ));
    }
    let render = model_input.render.filter(|_| known_size(env_image));
    if let Some((height, width)) = render
        && (env_image.height, env_image.width) != (height, width)
    {
        return Err(err(
            ErrorCode::RenderMismatch,
            format!(
                "model input {at}: declares render {height}x{width} but the bound camera {} \
                 renders {}x{}",
                quoted(&env_image.role),
                env_image.height,
                env_image.width
            ),
        ));
    }
    let size = match (model_input.height, model_input.width) {
        (Some(height), Some(width)) => Some((height, width)),
        (Some(height), None) => Some((height, env_image.width)),
        (None, Some(width)) => Some((env_image.height, width)),
        (None, None) => None,
    };
    let swap_rb = model_input.channel_order == "bgr";
    if let Some(channels) = model_input
        .channels
        .or(Some(env_image.channels))
        .filter(|&c| c != 0)
        && channels != 3
    {
        for (declared, what) in [
            (swap_rb, "channel_order \"bgr\""),
            (model_input.jpeg_quality.is_some(), "jpeg_quality"),
        ] {
            if declared {
                return Err(err(
                    ErrorCode::Unsupported,
                    format!(
                        "model input {at}: {what} needs a 3-channel image, \
                         got {channels} channel(s)"
                    ),
                ));
            }
        }
    }
    let crop = crop_plan(checked.crop, env_image);
    let fit = resolve_fit(model_input, &at, env_image, size, crop.as_ref())?;
    let offsets = stack_window(model_input, &at)?;
    let processed = match size {
        Some(size) => Some(size),
        None => match crop.as_ref().and_then(|crop| crop.cut) {
            Some(cut) => Some(cut),
            None if known_size(env_image) => Some((env_image.height, env_image.width)),
            None => None,
        },
    };
    let channels = model_input
        .channels
        .or(Some(env_image.channels))
        .filter(|&channels| channels != 0);
    Ok(ImagePlan {
        placement,
        source: env_image.source.clone(),
        src_layout: env_image.layout.into(),
        dst_layout: model_input.layout.into(),
        flip: env_image.upside_down != model_input.upside_down,
        size,
        fit,
        resample: checked.resample,
        dtype: checked.dtype,
        normalize: model_input.normalize.range(),
        lead_dims: model_input.lead_dims,
        src_range: env_image.value_range,
        stack: model_input.stack,
        zero_fill: None,
        fill: model_input.fill.unwrap_or(0),
        crop,
        jpeg_quality: model_input.jpeg_quality,
        swap_rb,
        render,
        offsets,
        stack_pad: model_input.stack_pad,
        frame_bytes: frame_bytes(checked.dtype, processed, channels),
        part,
    })
}

fn known_size(env_image: &EnvImage) -> bool {
    env_image.height != 0 && env_image.width != 0
}

fn crop_plan(crop: Option<Crop>, env_image: &EnvImage) -> Option<CropPlan> {
    let Crop {
        fraction,
        area,
        slice,
    } = crop?;
    let cut = (slice && env_image.height != 0 && env_image.width != 0).then(|| {
        (
            crop_cut(env_image.height as usize, fraction) as u32,
            crop_cut(env_image.width as usize, fraction) as u32,
        )
    });
    Some(CropPlan {
        fraction,
        area,
        slice,
        cut,
    })
}

fn zero_fill_image_plan(
    model_input: &Image,
    checked: &CheckedImage,
    placement: NodePath,
) -> Result<ImagePlan> {
    let offsets = stack_window(model_input, &quoted(&placement.to_string()))?;
    let (Some(height), Some(width), Some(channels)) =
        (model_input.height, model_input.width, model_input.channels)
    else {
        return Err(err(
            ErrorCode::MissingWidth,
            format!(
                "model input {}: an optional image the env does not provide needs height, width, \
             and channels to size the zero-filled frame",
                quoted(&placement.to_string())
            ),
        ));
    };
    Ok(ImagePlan {
        placement,
        source: NodePath::root(),
        src_layout: ImageLayout::Hwc,
        dst_layout: model_input.layout.into(),
        flip: false,
        size: None,
        fit: Fit::Stretch,
        resample: checked.resample,
        dtype: checked.dtype,
        normalize: model_input.normalize.range(),
        lead_dims: model_input.lead_dims,
        src_range: None,
        stack: model_input.stack,
        zero_fill: Some((height, width, channels)),
        fill: model_input.fill.unwrap_or(0),
        crop: None,
        jpeg_quality: None,
        swap_rb: false,
        render: None,
        offsets,
        stack_pad: model_input.stack_pad,
        frame_bytes: frame_bytes(checked.dtype, Some((height, width)), Some(channels)),
        part: model_input.part.clone(),
    })
}

fn frame_bytes(dtype: DType, size: Option<(u32, u32)>, channels: Option<u32>) -> u64 {
    let (Some((height, width)), Some(channels)) = (size, channels) else {
        return 0;
    };
    u64::from(height) * u64::from(width) * u64::from(channels) * dtype.size()
}

fn stack_window(model_input: &Image, at: &str) -> Result<Option<Vec<i32>>> {
    if model_input.stack_pad != StackPad::First && model_input.stack <= 1 {
        return Err(err(
            ErrorCode::Unsupported,
            format!(
                "model input {at}: stack_pad only applies to a stacked image; set stack > 1 or \
                 drop stack_pad"
            ),
        ));
    }
    let Some(offsets) = &model_input.offsets else {
        return Ok(None);
    };
    let ordered = offsets.windows(2).all(|pair| pair[0] < pair[1]);
    if offsets.is_empty() || !ordered || offsets.last() != Some(&0) || offsets[0] > 0 {
        return Err(err(
            ErrorCode::Unsupported,
            format!(
                "model input {at}: offsets must be non-positive and strictly increasing, ending \
                 at 0 (the current frame), got {offsets:?}"
            ),
        ));
    }
    if offsets.len() != model_input.stack as usize {
        return Err(err(
            ErrorCode::Unsupported,
            format!(
                "model input {at}: stack={} disagrees with {} offset(s) {offsets:?}; a frame \
                 window declares both and they are never inferred from each other",
                model_input.stack,
                offsets.len()
            ),
        ));
    }
    let span = 1 - offsets[0];
    if span > MAX_STACK_SPAN {
        return Err(err(
            ErrorCode::Unsupported,
            format!(
                "model input {at}: stack={} over offsets {offsets:?} spans {span} consecutive \
                 frames, more than the {MAX_STACK_SPAN} a window may hold",
                model_input.stack
            ),
        ));
    }
    Ok(Some(offsets.clone()))
}

fn resolve_fit(
    model_input: &Image,
    at: &str,
    env_image: &EnvImage,
    size: Option<(u32, u32)>,
    crop: Option<&CropPlan>,
) -> Result<Fit> {
    let Some((target_height, target_width)) = size else {
        return Ok(Fit::Stretch);
    };
    let (env_height, env_width) = match crop {
        Some(crop) => (
            crop_cut(env_image.height as usize, crop.fraction) as u32,
            crop_cut(env_image.width as usize, crop.fraction) as u32,
        ),
        None => (env_image.height, env_image.width),
    };
    let known = env_height != 0 && env_width != 0;

    let upscales = |mode: Fit| -> bool {
        if !known {
            return false;
        }
        match mode {
            Fit::Stretch | Fit::Crop => target_height > env_height || target_width > env_width,
            Fit::Pad => target_height > env_height && target_width > env_width,
        }
    };

    let aspect_differs = known
        && u64::from(env_height) * u64::from(target_width)
            != u64::from(env_width) * u64::from(target_height);

    let permitted: Vec<Fit> = model_input
        .fit
        .as_ref()
        .map(|set| set.known().map(Fit::from).collect())
        .unwrap_or_default();

    if aspect_differs {
        let first_usable = permitted
            .iter()
            .copied()
            .find(|&mode| model_input.allow_upscale || !upscales(mode));
        if let Some(mode) = first_usable {
            return Ok(mode);
        }
        let message = match &model_input.fit {
            None => format!(
                "model input {at}: target {target_height}x{target_width} changes the env's \
             {env_height}x{env_width} aspect ratio; set fit to 'stretch', 'crop', or 'pad'"
            ),
            Some(set) if permitted.is_empty() => format!(
                "model input {at}: target {target_height}x{target_width} changes the env's \
             {env_height}x{env_width} aspect ratio and the declared fit {:?} names no mode this \
             build recognizes; expected 'stretch', 'crop', or 'pad'",
                set.wire_names()
            ),
            Some(_) => format!(
                "model input {at}: every declared fit would upscale {} to \
                 {target_height}x{target_width}; declare a fit that downscales (e.g. 'pad'), or {}",
                upscale_source(env_image, crop, env_height, env_width),
                upscale_remedy(crop),
            ),
        };
        return Err(err(ErrorCode::Unsupported, message));
    }

    if let Some(set) = &model_input.fit
        && permitted.is_empty()
    {
        return Err(err(
            ErrorCode::Unsupported,
            format!(
                "model input {at}: the declared fit {:?} names no mode this build \
             recognizes; expected 'stretch', 'crop', or 'pad'",
                set.wire_names()
            ),
        ));
    }
    let mode = permitted.first().copied().unwrap_or(Fit::Stretch);
    if !model_input.allow_upscale && upscales(mode) {
        return Err(err(
            ErrorCode::Unsupported,
            format!(
                "model input {at}: target {target_height}x{target_width} upscales {}; {}",
                upscale_source(env_image, crop, env_height, env_width),
                upscale_remedy(crop),
            ),
        ));
    }
    Ok(if known { Fit::Stretch } else { mode })
}

fn upscale_source(
    env_image: &EnvImage,
    crop: Option<&CropPlan>,
    source_height: u32,
    source_width: u32,
) -> String {
    let camera = format!("the env's {}x{} camera", env_image.height, env_image.width);
    match crop {
        None => camera,
        Some(crop) => {
            let declared = match crop.area {
                Some(area) => format!("crop_area={area}"),
                None => format!("crop={}", crop.fraction),
            };
            format!(
                "the {source_height}x{source_width} crop box the model's {declared} cuts from \
                 {camera}"
            )
        }
    }
}

fn upscale_remedy(crop: Option<&CropPlan>) -> String {
    let crop_less = if crop.is_some() { ", or crop less" } else { "" };
    format!(
        "set allow_upscale on the model's Image input (`adapt.Image(..., allow_upscale=True)`, \
         JSON `\"allow_upscale\": true`) to interpolate detail that is not there, or have the \
         env publish a larger camera{crop_less}"
    )
}

#[cfg(test)]
mod tests;
