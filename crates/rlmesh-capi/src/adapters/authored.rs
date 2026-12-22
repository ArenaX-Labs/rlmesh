//! Env tags and model specs described as C structs. A struct is written as the JSON form of its
//! declaration, so the one parser checks it.

use std::ffi::{c_char, c_void};
use std::marker::PhantomData;

use rlmesh::adapters::{self as a, SpecMetadata};
use serde_json::{Map, Value as Json, json};

use super::{RLMeshEnvTags, RLMeshModelSpec};
use crate::abi::sizing::{self, SizedInput};
use crate::abi::status::{CapiError, RLMeshStatus, guard};
use crate::spaces::slice_arg;
use crate::value::{dtype::dtype_from_c, handle::write_out};

type Result<T> = std::result::Result<T, CapiError>;

/// A struct field, with its length where the header has one. `None` is an unset field.
trait Member {
    unsafe fn json(&self) -> Result<Option<Json>>;
}

macro_rules! members {
    ($($name:ident($($inner:ty),+) |$self:ident| $json:expr;)+) => {$(
        #[repr(C)]
        #[derive(Clone, Copy)]
        pub struct $name($($inner),+);
        impl Member for $name {
            #[allow(unused_unsafe, reason = "a member that holds no pointer reads none")]
            unsafe fn json(&$self) -> Result<Option<Json>> {
                unsafe { $json }
            }
        }
    )+};
}
members! {
    Text(*const c_char) |self| Ok(crate::ffi::text(self.0)?.map(Json::from));
    Flag(u8) |self| match self.0 {
        0 => Ok(None),
        1 => Ok(Some(true.into())),
        _ => Err(CapiError::invalid_arg("invalid bool byte")),
    };
    Count(u32) |self| Ok((self.0 != 0).then(|| self.0.into()));
    Size([u32; 2]) |self| Ok((self.0 != [0, 0]).then(|| json!(self.0)));
    Number(f64) |self| if self.0 == 0.0 { Ok(None) } else { number(&self.0).map(Some) };
    NumberAt(*const f64) |self| self.0.as_ref().map(number).transpose();
    Pair(*const f64) |self| if self.0.is_null() { Ok(None) } else { list(self.0, 2, number) };
    Numbers(*const f64, usize) |self| list(self.0, self.1, number);
    CountAt(*const u32) |self| Ok(self.0.as_ref().map(|&v| v.into()));
    ByteAt(*const u8) |self| Ok(self.0.as_ref().map(|&v| v.into()));
    Steps(*const i32, usize) |self| list(self.0, self.1, |&v| Ok(v.into()));
    Axes(*const i64, usize) |self| list(self.0, self.1, |&v| Ok(v.into()));
    Labels(*const *const c_char, usize) |self|
        list(self.0, self.1, |&v| Ok(label(v)?.into()));
    DType(i32) |self| match dtype_from_c(self.0) {
        _ if self.0 == 0 => Ok(None),
        Some(dtype) => Ok(Some(dtype.as_str().into())),
        None => Err(CapiError::invalid_arg(format!("no dtype has the value {}", self.0))),
    };
    RotationAt(*const RLMeshRotation) |self| {
        let Some(rotation) = self.0.as_ref() else { return Ok(None) };
        let encoding = rotation.encoding.json()?;
        let dims = a::RotationEncoding::ALL
            .into_iter()
            .find(|known| encoding.as_ref().is_some_and(|word| word == known.as_str()))
            .map_or(0, a::RotationEncoding::dims);
        Ok(Some(json!({"encoding": encoding, "value": rotation.value[..dims as usize]})))
    };
    CustomEncodingAt(*const RLMeshCustomEncoding) |self| {
        let Some(custom) = self.0.as_ref() else { return Ok(None) };
        let mut out = Map::new();
        put(&mut out, "base", &custom.base)?;
        put(&mut out, "name", &custom.name)?;
        put(&mut out, "from_base", &custom.from_base)?;
        put(&mut out, "to_base", &custom.to_base)?;
        Ok(Some(out.into()))
    };
}

unsafe fn label(text: *const c_char) -> Result<String> {
    unsafe { crate::ffi::text(text) }?.ok_or_else(|| CapiError::invalid_arg("a label is NULL"))
}

fn number(value: &f64) -> Result<Json> {
    if value.is_finite() {
        Ok(json!(value))
    } else {
        Err(CapiError::invalid_arg(format!(
            "must be a finite number, got {value}"
        )))
    }
}

unsafe fn list<T>(
    items: *const T,
    len: usize,
    json: impl Fn(&T) -> Result<Json>,
) -> Result<Option<Json>> {
    match (items.is_null(), len) {
        (true, 0) => Ok(None),
        (false, 0) => Err(CapiError::invalid_arg("a list is set and its length is 0")),
        _ => {
            let items = unsafe { slice_arg(items, len, "list") }?;
            Ok(Some(
                items.iter().map(json).collect::<Result<Vec<_>>>()?.into(),
            ))
        }
    }
}

/// An enum's words in the order of its constants, which start at 1.
trait Words {
    fn words() -> Vec<&'static str>;
}

#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Word<W>(i32, PhantomData<W>);

impl<W: Words> Member for Word<W> {
    unsafe fn json(&self) -> Result<Option<Json>> {
        if self.0 == 0 {
            return Ok(None);
        }
        let index = usize::try_from(self.0 - 1).unwrap_or(usize::MAX);
        W::words()
            .get(index)
            .map(|&word| Some(word.into()))
            .ok_or_else(|| {
                CapiError::invalid_arg(format!("no enum constant has the value {}", self.0))
            })
    }
}

impl<W: Words, const N: usize> Member for [Word<W>; N] {
    unsafe fn json(&self) -> Result<Option<Json>> {
        let words = self.iter().map(|word| unsafe { word.json() });
        let words = words.collect::<Result<Vec<_>>>()?;
        let len = words.iter().position(Option::is_none).unwrap_or(N);
        if words[len..].iter().any(Option::is_some) {
            return Err(CapiError::invalid_arg("a value follows an unset one"));
        }
        Ok((len > 0).then(|| words.into_iter().flatten().collect()))
    }
}

macro_rules! words {
    ($($name:ident: $words:expr;)+) => {$(
        #[derive(Clone, Copy)]
        pub struct $name;
        impl Words for $name {
            fn words() -> Vec<&'static str> {
                $words.to_vec()
            }
        }
    )+};
}
words! {
    Rotations: a::RotationEncoding::ALL.map(a::RotationEncoding::as_str);
    Frames: a::FRAMES;
    References: a::REFERENCES;
    Provenances: a::PROVENANCES;
    Polarities: ["open", "close"];
    Layouts: ["hwc", "chw"];
    Resamples: a::RESAMPLES;
    Fits: a::FitMode::ALL.map(a::FitMode::as_str);
    CropModes: a::CROP_MODES;
    ChannelOrders: a::CHANNEL_ORDERS;
    StackPads: ["first", "black"];
    StateContainers: ["array", "list"];
    TextContainers: ["str", "list"];
    Sources: ["observation", "action"];
    Projections: ["drop_action", "select_state", "rebind_camera", "flip_gripper", "convert_units", "change_rate"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshCustomEncoding {
    base: Word<Rotations>,
    name: Text,
    from_base: Text,
    to_base: Text,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshRotation {
    encoding: Word<Rotations>,
    value: [f64; 6],
}

/// `error` under one more step of its path. A message that begins with `.` or `[` already carries
/// the rest of the path.
fn at(step: &str, mut error: CapiError) -> CapiError {
    let joint = if error.message.starts_with(['.', '[']) {
        ""
    } else {
        ": "
    };
    error.message = format!("{step}{joint}{}", error.message);
    error
}

unsafe fn put(out: &mut Map<String, Json>, field: &str, member: &impl Member) -> Result<()> {
    if let Some(json) = unsafe { member.json() }.map_err(|error| at(&format!(".{field}"), error))? {
        out.insert(field.to_owned(), json);
    }
    Ok(())
}

unsafe fn put_extra(out: &mut Map<String, Json>, extra: *const c_char) -> Result<()> {
    let Some(text) = unsafe { crate::ffi::text(extra) }? else {
        return Ok(());
    };
    let fields: Map<String, Json> = serde_json::from_str(&text)
        .map_err(|error| CapiError::invalid_arg(format!("extra: not a JSON object: {error}")))?;
    for (field, value) in fields {
        if field == "type" || out.insert(field.clone(), value).is_some() {
            return Err(CapiError::invalid_arg(format!(
                "extra: {field:?} is set twice"
            )));
        }
    }
    Ok(())
}

/// A leaf that is read into `T`'s JSON form.
trait Leaf: SizedInput {
    const NAME: &'static str;
    unsafe fn fields(&self) -> Result<Map<String, Json>>;

    unsafe fn read(leaf: *const Self) -> Result<Json> {
        let leaf = unsafe { sizing::read(leaf, Self::NAME) }?
            .ok_or_else(|| CapiError::invalid_arg(format!("null {}", Self::NAME)))?;
        Ok(unsafe { leaf.fields() }?.into())
    }
}

/// Every field of the declaration type is listed, or this does not compile: the pattern has no
/// `..`.
macro_rules! leaves {
    ($($name:ident for $native:ident $(($($unwritten:ident),+))? {
        $($field:ident: $member:ty,)+
        $(; $custom:ident as $key:literal: $custom_member:ty,)?
    })+) => {$(
        #[repr(C)]
        #[derive(Clone, Copy)]
        pub struct $name {
            struct_size: usize,
            $($field: $member,)+
            $($custom: $custom_member,)?
            extra: *const c_char,
        }
        // SAFETY: every member is an integer, a float or a pointer.
        unsafe impl SizedInput for $name {
            const BOOL_FIELDS: &'static [(usize, &'static str)] = &[];
        }
        const _: fn(a::$native) = |a::$native { $($field: _,)+ $($($unwritten: _),+)? }| ();
        impl Leaf for $name {
            const NAME: &'static str = stringify!($name);
            unsafe fn fields(&self) -> Result<Map<String, Json>> {
                let mut out = Map::new();
                unsafe {
                    $(put(&mut out, stringify!($field), &self.$field)?;)+
                    $(if let Some(json) = self.$custom.json()? {
                        if out.insert($key.to_owned(), json).is_some() {
                            return Err(CapiError::invalid_arg(concat!(
                                $key, " and ", stringify!($custom), " are both set"
                            )));
                        }
                    })?
                    put_extra(&mut out, self.extra)?;
                }
                Ok(out)
            }
        }
    )+};
}
leaves! {
    RLMeshImageTag for ImageTag (unknown) {
        role: Text,
        part: Text,
        layout: Word<Layouts>,
        upside_down: Flag,
    }
    RLMeshStateTag for StateTag (unknown) {
        role: Text,
        encoding: Word<Rotations>,
        frame: Word<Frames>,
        range: Pair,
        part: Text,
        provenance: Word<Provenances>,
        polarity: Word<Polarities>,
        unit: Number,
        labels: Labels,
    }
    RLMeshField for Field (unknown) {
        role: Text,
        dim: Count,
        encoding: Word<Rotations>,
        frame: Word<Frames>,
        range: Pair,
        part: Text,
        provenance: Word<Provenances>,
        polarity: Word<Polarities>,
        unit: Number,
        labels: Labels,
    }
    RLMeshSplit for SplitLayout {
        fields: Leaves<RLMeshField>,
    }
    RLMeshTextTag for TextTag (unknown) {
        role: Text,
    }
    RLMeshImage for Image (unknown) {
        role: Text,
        part: Text,
        height: Count,
        width: Count,
        fit: [Word<Fits>; 4],
        layout: Word<Layouts>,
        dtype: DType,
        normalize: Pair,
        resample: Word<Resamples>,
        render: Size,
        channel_order: Word<ChannelOrders>,
        channels: Count,
        lead_dims: Count,
        upside_down: Flag,
        allow_upscale: Flag,
        optional: Flag,
        fill: ByteAt,
        stack: Count,
        stack_pad: Word<StackPads>,
        offsets: Steps,
        crop: Number,
        crop_area: Number,
        crop_mode: Word<CropModes>,
        jpeg_quality: Count,
    }
    RLMeshStatePart for ConcatPart (unknown) {
        role: Text,
        dim: Count,
        encoding: [Word<Rotations>; 8],
        frame: Word<Frames>,
        range: Pair,
        part: Text,
        source: Word<Sources>,
        provenance: [Word<Provenances>; 4],
        polarity: Word<Polarities>,
        unit: Number,
        optional: Flag,
        fill: Number,
        index: CountAt,
        scale: NumberAt,
        offset: NumberAt,
        axis_scale: Numbers,
        axis_offset: Numbers,
        post_rotate: RotationAt,
        labels: Labels,
        ; custom_encoding as "encoding": CustomEncodingAt,
    }
    RLMeshState for State (unknown) {
        components: Leaves<RLMeshStatePart>,
        pad_to: Count,
        dtype: DType,
        reshape: Axes,
        container: Word<StateContainers>,
        clip: Pair,
    }
    RLMeshText for Text (unknown) {
        role: Text,
        container: Word<TextContainers>,
        fill: Text,
    }
    RLMeshCustom for Custom (unknown) {
        transform: Text,
    }
    RLMeshActuator for Actuator (unknown, drops_nonfinite) {
        role: Text,
        dim: Count,
        encoding: Word<Rotations>,
        frame: Word<Frames>,
        range: Pair,
        part: Text,
        reference: Word<References>,
        polarity: Word<Polarities>,
        unit: Number,
        binary: Flag,
        invert: Flag,
        clip: Flag,
        optional: Flag,
        fill: Number,
        threshold: NumberAt,
        scale: NumberAt,
        offset: NumberAt,
        axis_scale: Numbers,
        axis_offset: Numbers,
        labels: Labels,
        ; custom_encoding as "encoding": CustomEncodingAt,
    }
}

/// Pointers to leaves, up to a NULL.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Leaves<T>(*const *const T);

impl<T: Leaf> Member for Leaves<T> {
    unsafe fn json(&self) -> Result<Option<Json>> {
        let mut out = Vec::new();
        if !self.0.is_null() {
            while let leaf = unsafe { *self.0.add(out.len()) }
                && !leaf.is_null()
            {
                let json = unsafe { T::read(leaf) };
                out.push(json.map_err(|error| at(&format!("[{}]", out.len()), error))?);
            }
        }
        Ok(Some(out.into()))
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshNode {
    kind: i32,
    value: *const c_void,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshNodeEntry {
    key: *const c_char,
    node: RLMeshNode,
}
/// The levels a tree may have: room for the leaves below what the JSON parser takes.
const MAX_DEPTH: usize = 100;

impl Member for RLMeshNode {
    unsafe fn json(&self) -> Result<Option<Json>> {
        unsafe { self.at_depth(0) }
    }
}

impl RLMeshNode {
    unsafe fn at_depth(&self, depth: usize) -> Result<Option<Json>> {
        unsafe fn leaf<T: Leaf>(node: &RLMeshNode, tag: &str) -> Result<Option<Json>> {
            let mut json = unsafe { T::read(node.value.cast()) }?;
            json["type"] = tag.into();
            Ok(Some(json))
        }
        unsafe {
            match self.kind {
                0 => Err(CapiError::invalid_arg("nothing is described here")),
                1 | 2 => self.children(depth + 1).map(Some),
                3 => leaf::<RLMeshImageTag>(self, "image"),
                4 => leaf::<RLMeshStateTag>(self, "state"),
                5 => leaf::<RLMeshSplit>(self, "split"),
                6 => leaf::<RLMeshTextTag>(self, "text"),
                7 => leaf::<RLMeshImage>(self, "image"),
                8 => leaf::<RLMeshState>(self, "state"),
                9 => leaf::<RLMeshText>(self, "text"),
                10 => leaf::<RLMeshCustom>(self, "custom"),
                kind => Err(CapiError::invalid_arg(format!(
                    "no node kind has the value {kind}"
                ))),
            }
        }
    }
}

fn plain(key: &str) -> bool {
    key.chars()
        .all(|c| c.is_ascii_alphanumeric() || "_-".contains(c))
}

impl RLMeshNode {
    unsafe fn children(&self, depth: usize) -> Result<Json> {
        if depth > MAX_DEPTH {
            return Err(CapiError::invalid_arg(format!(
                "the tree is more than {MAX_DEPTH} levels deep"
            )));
        }
        let entries = self.value.cast::<RLMeshNodeEntry>();
        if entries.is_null() {
            return Err(CapiError::invalid_arg("the dict or tuple has no entries"));
        }
        let (mut dict, mut tuple) = (Map::new(), Vec::new());
        for index in 0.. {
            let entry = unsafe { &*entries.add(index) };
            if entry.key.is_null() && entry.node.kind == 0 {
                break;
            }
            let key = unsafe { crate::ffi::text(entry.key) }?;
            let step = match (self.kind, &key) {
                (1, Some(key)) if plain(key) => format!(".{key}"),
                (1, Some(key)) => format!("[{key:?}]"),
                (1, None) => {
                    return Err(at(
                        &format!("[{index}]"),
                        CapiError::invalid_arg("a dict entry needs a key"),
                    ));
                }
                (_, Some(key)) => {
                    return Err(at(
                        &format!("[{index}]"),
                        CapiError::invalid_arg(format!("a tuple entry takes no key, got {key:?}")),
                    ));
                }
                (_, None) => format!("[{index}]"),
            };
            let child = unsafe { entry.node.at_depth(depth) }.map_err(|error| at(&step, error))?;
            let child = child.unwrap_or_default();
            if let Some(key) = key {
                if dict.insert(key, child).is_some() {
                    return Err(at(
                        &step,
                        CapiError::invalid_arg("the dict has this key twice"),
                    ));
                }
            } else {
                tuple.push(child);
            }
        }
        if dict.is_empty() && tuple.is_empty() {
            return Err(CapiError::invalid_arg("the dict or tuple is empty"));
        }
        Ok(if self.kind == 1 {
            dict.into()
        } else {
            tuple.into()
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshEnvTagsDesc {
    struct_size: usize,
    observation: RLMeshNode,
    action: Leaves<RLMeshActuator>,
    clip: Pair,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshModelSpecDesc {
    struct_size: usize,
    input: RLMeshNode,
    output: Leaves<RLMeshActuator>,
    allow: [Word<Projections>; 8],
    execution: Count,
    tick_hz: Number,
}
const _: fn(a::EnvTags) = |a::EnvTags {
                               observation: _,
                               action: _,
                           }| ();
const _: fn(a::Action) = |a::Action {
                              components: _,
                              clip: _,
                          }| ();
const _: fn(a::ModelSpec) = |a::ModelSpec {
                                 input: _,
                                 output: _,
                                 allow: _,
                                 timing: _,
                             }| ();
const _: fn(a::Timing) = |a::Timing {
                              execution: _,
                              tick_hz: _,
                          }| ();

trait Description: SizedInput {
    const NAME: &'static str;
    type Declaration: SpecMetadata;
    unsafe fn json(&self) -> Result<Json>;

    unsafe fn declare(desc: *const Self) -> Result<Self::Declaration> {
        let desc = unsafe { sizing::read(desc, Self::NAME) }?
            .ok_or_else(|| CapiError::invalid_arg(format!("null {}", Self::NAME)))?;
        let json = unsafe { desc.json() }.map_err(|mut error| {
            error.message = error.message.trim_start_matches('.').to_owned();
            error
        })?;
        Ok(Self::Declaration::from_json(&json.to_string())?)
    }
}
// SAFETY: every member is an integer, a float or a pointer.
unsafe impl SizedInput for RLMeshEnvTagsDesc {
    const BOOL_FIELDS: &'static [(usize, &'static str)] = &[];
}
impl Description for RLMeshEnvTagsDesc {
    const NAME: &'static str = "RLMeshEnvTagsDesc";
    type Declaration = a::EnvTags;
    unsafe fn json(&self) -> Result<Json> {
        let (mut out, mut action) = (Map::new(), Map::new());
        unsafe {
            put(&mut out, "observation", &self.observation)?;
            put(&mut action, "components", &self.action).map_err(|error| at(".action", error))?;
            put(&mut action, "clip", &self.clip)?;
        }
        out.insert("action".into(), action.into());
        Ok(out.into())
    }
}
// SAFETY: every member is an integer or a pointer.
unsafe impl SizedInput for RLMeshModelSpecDesc {
    const BOOL_FIELDS: &'static [(usize, &'static str)] = &[];
}
impl Description for RLMeshModelSpecDesc {
    const NAME: &'static str = "RLMeshModelSpecDesc";
    type Declaration = a::ModelSpec;
    unsafe fn json(&self) -> Result<Json> {
        let (mut out, mut output, mut timing) = (Map::new(), Map::new(), Map::new());
        unsafe {
            put(&mut out, "input", &self.input)?;
            put(&mut output, "components", &self.output).map_err(|error| at(".output", error))?;
            put(&mut out, "allow", &self.allow)?;
            put(&mut timing, "execution", &self.execution)?;
            put(&mut timing, "tick_hz", &self.tick_hz)?;
        }
        out.insert("output".into(), output.into());
        out.insert("timing".into(), timing.into());
        Ok(out.into())
    }
}

/// # Safety
/// `desc` and everything it points at is live for the call; `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_env_tags_new(
    desc: *const RLMeshEnvTagsDesc,
    out: *mut *mut RLMeshEnvTags,
) -> RLMeshStatus {
    guard(|| unsafe {
        write_out(out, std::ptr::null_mut())?;
        let tags = RLMeshEnvTags::new(Description::declare(desc)?);
        write_out(out, Box::into_raw(Box::new(tags)))
    })
}
/// # Safety
/// As [`rlmesh_env_tags_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_model_spec_new(
    desc: *const RLMeshModelSpecDesc,
    out: *mut *mut RLMeshModelSpec,
) -> RLMeshStatus {
    guard(|| unsafe {
        write_out(out, std::ptr::null_mut())?;
        let spec = RLMeshModelSpec::new(Description::declare(desc)?);
        write_out(out, Box::into_raw(Box::new(spec)))
    })
}
