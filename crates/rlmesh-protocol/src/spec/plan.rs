//! An input converts its units and then rescales, an action rescales and then converts: a range is
//! always in the entry's own unit.

#[allow(unused_imports)]
use crate::prelude::*;

use core::fmt;

use crate::wire::part::DType;

use crate::spec::controller::{Allow, Resample};
use crate::spec::explain::num;
use crate::spec::projection::Projection;
use crate::spec::rotation::Rotation;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Size {
    pub width: u32,
    pub height: u32,
}

impl Size {
    pub fn aspect(self) -> String {
        let g = gcd(self.width, self.height).max(1);
        format!("{}:{}", self.width / g, self.height / g)
    }

    pub fn same_aspect(self, other: Self) -> bool {
        u64::from(self.width) * u64::from(other.height)
            == u64::from(self.height) * u64::from(other.width)
    }
}

impl fmt::Display for Size {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}", self.width, self.height)
    }
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fit {
    Crop,
    Pad,
    Stretch,
}

impl Fit {
    pub fn allow(self) -> Allow {
        match self {
            Self::Crop => Allow::Crop,
            Self::Pad => Allow::Pad,
            Self::Stretch => Allow::Stretch,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Order {
    Robot,
    Identical,
    /// `[i]` is the robot's index of the model's element i.
    Reorder(Vec<usize>),
    Select(Vec<usize>),
    Positional,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    Decode,
    Fields(Vec<String>),
    Names(Order),
    Units {
        field: String,
        from: String,
        to: String,
        factor: f64,
        auto: bool,
    },
    GripperWidth {
        to_normalized: bool,
        low: f64,
        high: f64,
    },
    /// 0 is no reading, and becomes NaN.
    DepthMetres,
    Rotation {
        field: String,
        from: Rotation,
        to: Rotation,
        auto: bool,
    },
    Rotate180,
    CenterCrop {
        fraction: f64,
        from: Size,
        to: Size,
    },
    Resize {
        kernel: Resample,
        from: Size,
        to: Size,
        fit: Option<Fit>,
    },
    Bgr,
    Chw,
    Cast {
        from: DType,
        to: DType,
        exact: bool,
    },
    Normalise {
        low: f64,
        high: f64,
        dtype: DType,
    },
    Rescale {
        from: (f64, f64),
        to: (f64, f64),
    },
    Affine {
        scale: Vec<f64>,
        offset: Vec<f64>,
    },
    Window(u32),
    Blank {
        what: String,
        /// One, or one per image channel.
        fill: Vec<f64>,
        /// The channels are the first image axis, not the last.
        chw: bool,
    },
    Project(Projection),
}

impl Step {
    pub fn is_auto(&self) -> bool {
        match self {
            Self::Names(Order::Reorder(_)) | Self::Chw => true,
            Self::Units { auto, .. } | Self::Rotation { auto, .. } => *auto,
            _ => false,
        }
    }
}

fn values(v: &[f64]) -> String {
    match v {
        [one] => num(*one),
        many => format!("{} values", many.len()),
    }
}

impl fmt::Display for Step {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let auto = if self.is_auto() { "auto " } else { "" };
        match self {
            Self::Decode => f.write_str("decode(jpeg)"),
            Self::Fields(fields) => write!(f, "fields {}", fields.join(", ")),
            Self::Names(Order::Robot) => f.write_str("robot order"),
            Self::Names(Order::Identical) => f.write_str("names identical"),
            Self::Names(Order::Reorder(_)) => write!(f, "{auto}reorder(by names)"),
            Self::Names(Order::Select(picked)) => write!(f, "select({} by names)", picked.len()),
            Self::Names(Order::Positional) => f.write_str("positional"),
            Self::Units {
                field, from, to, ..
            } => write!(f, "{auto}units({field} {from} → {to})"),
            Self::GripperWidth {
                to_normalized,
                low,
                high,
            } => {
                let span = format!("{}…{} m", num(*low), num(*high));
                if *to_normalized {
                    write!(f, "units(pos {span} → 0…1)")
                } else {
                    write!(f, "units(pos 0…1 → {span})")
                }
            }
            Self::DepthMetres => f.write_str("units(depth mm → m, 0 → NaN)"),
            Self::Rotation {
                field, from, to, ..
            } => write!(f, "{auto}rotation({field} {from} → {to})"),
            Self::Rotate180 => f.write_str("rotate180"),
            Self::CenterCrop { fraction, from, to } => {
                write!(f, "crop({} of {from} → {to})", num(*fraction))
            }
            Self::Resize {
                kernel,
                to,
                fit: None,
                ..
            } => write!(f, "resize({}, {to})", kernel.name()),
            Self::Resize {
                kernel,
                from,
                to,
                fit: Some(fit),
            } => {
                let name = match fit {
                    Fit::Crop => "crop",
                    Fit::Pad => "pad",
                    Fit::Stretch => "stretch",
                };
                write!(f, "{name}({from} → {to}, {})", kernel.name())
            }
            Self::Bgr => f.write_str("bgr"),
            Self::Chw => write!(f, "{auto}layout(chw)"),
            Self::Cast { from, to, exact } => write!(
                f,
                "{}cast({} → {})",
                if *exact { "auto " } else { "" },
                short(*from),
                short(*to)
            ),
            Self::Normalise { low, high, dtype } => write!(
                f,
                "normalise(u8 → {}…{} {})",
                num(*low),
                num(*high),
                short(*dtype)
            ),
            Self::Rescale { from, to } => write!(
                f,
                "rescale({}…{} → {}…{})",
                num(from.0),
                num(from.1),
                num(to.0),
                num(to.1)
            ),
            Self::Affine { scale, offset } => {
                let mut parts = Vec::new();
                if !scale.is_empty() {
                    parts.push(format!("scale({})", values(scale)));
                }
                if !offset.is_empty() {
                    parts.push(format!("offset({})", values(offset)));
                }
                f.write_str(&parts.join(" → "))
            }
            Self::Window(n) => write!(f, "window({n} by seq)"),
            Self::Blank { what, .. } => write!(f, "blank({what})"),
            Self::Project(projection) => write!(f, "{projection}"),
        }
    }
}

pub fn short(dtype: DType) -> &'static str {
    match dtype {
        DType::Bool => "bool",
        DType::U8 => "u8",
        DType::U16 => "u16",
        DType::U32 => "u32",
        DType::U64 => "u64",
        DType::I8 => "i8",
        DType::I16 => "i16",
        DType::I32 => "i32",
        DType::I64 => "i64",
        DType::F16 => "f16",
        DType::F32 => "f32",
        DType::F64 => "f64",
        DType::Utf8 => "str",
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Delivered {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Delivery {
    /// A single field, or 1-D fields of one dtype concatenated.
    Array {
        dtype: DType,
        shape: Vec<u32>,
        concat: Vec<String>,
    },
    Dict(Vec<Delivered>),
    Text,
}

impl Delivery {
    pub fn of(fields: Vec<Delivered>, lead: Option<u32>) -> Self {
        if let [field] = fields.as_slice()
            && field.dtype == DType::Utf8
        {
            return Self::Text;
        }
        let with_lead = |mut shape: Vec<u32>| {
            if let Some(n) = lead {
                shape.insert(0, n);
            }
            shape
        };
        match fields.as_slice() {
            [field] => Self::Array {
                dtype: field.dtype,
                shape: with_lead(field.shape.clone()),
                concat: Vec::new(),
            },
            [first, ..]
                if fields
                    .iter()
                    .all(|f| f.shape.len() == 1 && f.dtype == first.dtype) =>
            {
                Self::Array {
                    dtype: first.dtype,
                    shape: with_lead(vec![fields.iter().map(|f| f.shape[0]).sum()]),
                    concat: fields.iter().map(|f| f.name.clone()).collect(),
                }
            }
            _ => Self::Dict(
                fields
                    .into_iter()
                    .map(|f| Delivered {
                        shape: with_lead(f.shape),
                        ..f
                    })
                    .collect(),
            ),
        }
    }
}

fn shape(shape: &[u32]) -> String {
    format!(
        "[{}]",
        shape
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

impl fmt::Display for Delivery {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Array {
                dtype, shape: s, ..
            } => write!(f, "{} {}", short(*dtype), shape(s)),
            Self::Dict(fields) => {
                let items: Vec<String> = fields
                    .iter()
                    .map(|d| format!("{}: {} {}", d.name, short(d.dtype), shape(&d.shape)))
                    .collect();
                write!(f, "{{{}}}", items.join(", "))
            }
            Self::Text => f.write_str("str"),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    pub steps: Vec<Step>,
    pub notes: Vec<String>,
}

impl fmt::Display for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let steps: Vec<String> = self
            .steps
            .iter()
            .filter(|s| !matches!(s, Step::Names(Order::Identical | Order::Robot)))
            .map(ToString::to_string)
            .collect();
        if steps.is_empty() {
            f.write_str("none")?;
        } else {
            f.write_str(&steps.join(" → "))?;
        }
        let identical = self
            .steps
            .iter()
            .any(|s| matches!(s, Step::Names(Order::Identical)));
        if identical {
            f.write_str("; names identical")?;
        }
        for note in &self.notes {
            write!(f, "; {note}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deliveries_concatenate_1d_fields_of_one_dtype() {
        let f = |name: &str, dtype, shape: &[u32]| Delivered {
            name: name.into(),
            dtype,
            shape: shape.to_vec(),
        };
        let pos_vel = Delivery::of(
            vec![f("pos", DType::F32, &[6]), f("vel", DType::F32, &[6])],
            None,
        );
        assert_eq!(pos_vel.to_string(), "f32 [12]");
        let window = Delivery::of(
            vec![f("force", DType::F32, &[3]), f("torque", DType::F32, &[3])],
            Some(50),
        );
        assert_eq!(window.to_string(), "f32 [50, 6]");
        let mixed = Delivery::of(
            vec![f("pos", DType::F32, &[3]), f("rot", DType::F64, &[4])],
            None,
        );
        assert_eq!(mixed.to_string(), "{pos: f32 [3], rot: f64 [4]}");
        let mixed_window = Delivery::of(
            vec![f("pos", DType::F32, &[3]), f("rot", DType::F64, &[4])],
            Some(50),
        );
        assert_eq!(
            mixed_window.to_string(),
            "{pos: f32 [50, 3], rot: f64 [50, 4]}"
        );
        assert_eq!(
            Delivery::of(vec![f("text", DType::Utf8, &[])], None),
            Delivery::Text
        );
    }

    #[test]
    fn plans_read_like_the_spec() {
        let plan = Plan {
            steps: vec![
                Step::Decode,
                Step::Resize {
                    kernel: Resample::Bilinear,
                    from: Size {
                        width: 1280,
                        height: 720,
                    },
                    to: Size {
                        width: 224,
                        height: 224,
                    },
                    fit: Some(Fit::Pad),
                },
            ],
            notes: Vec::new(),
        };
        assert_eq!(
            plan.to_string(),
            "decode(jpeg) → pad(1280x720 → 224x224, bilinear)"
        );
        let state = Plan {
            steps: vec![
                Step::Fields(vec!["pos".into()]),
                Step::Names(Order::Identical),
            ],
            notes: Vec::new(),
        };
        assert_eq!(state.to_string(), "fields pos; names identical");
        assert_eq!(Plan::default().to_string(), "none");
        assert_eq!(
            Size {
                width: 1280,
                height: 720
            }
            .aspect(),
            "16:9"
        );
    }
}
