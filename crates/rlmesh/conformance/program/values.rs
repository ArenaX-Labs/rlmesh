use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use half::f16;
use rlmesh::spaces::{self, Bound, BoxOptions, Dict, Discrete, DiscreteOptions, Space, SpaceSpec};
use rlmesh::{DType, Metadata, Tensor, Value};
use serde_json::{Value as Json, json};

use super::Fault;

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
pub const FRAME_WORD: u64 = 1 << 32;
const DTYPES: [&str; 12] = [
    "bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float16",
    "float32", "float64",
];

pub fn mix(x: u64) -> u64 {
    let mut z = x.wrapping_add(GAMMA);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xCBF2_9CE4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
    })
}

fn words(seed: i64, word: u64, path: &str, count: usize) -> Vec<u64> {
    let key = mix(mix(seed as u64) ^ mix(word) ^ fnv(path));
    (0..count as u64)
        .map(|i| mix(key.wrapping_add(i)))
        .collect()
}

fn one(desc: &Json) -> Result<(&str, &Json), Fault> {
    let map = desc.as_object().filter(|map| map.len() == 1);
    map.and_then(|map| map.iter().next())
        .map(|(kind, inner)| (kind.as_str(), inner))
        .ok_or_else(|| Fault::program(format!("not a space description: {desc}")))
}

fn int(desc: &Json, key: &str) -> Result<i64, Fault> {
    desc[key]
        .as_i64()
        .ok_or_else(|| Fault::program(format!("{key} is not an integer in {desc}")))
}

fn dims(desc: &Json) -> Result<Vec<usize>, Fault> {
    let list = desc["shape"]
        .as_array()
        .ok_or_else(|| Fault::program("no shape"))?;
    list.iter()
        .map(|n| n.as_u64().map(|n| n as usize))
        .collect::<Option<_>>()
        .ok_or_else(|| Fault::program("a shape dimension is not an integer"))
}

fn bound(value: &Json) -> f64 {
    match value {
        Json::String(text) if text == "-inf" => f64::NEG_INFINITY,
        Json::String(_) => f64::INFINITY,
        other => other.as_f64().unwrap_or(f64::NAN),
    }
}

fn dtype(desc: &Json) -> Result<DType, Fault> {
    let name = desc["dtype"].as_str().unwrap_or_default();
    DType::parse(name).ok_or_else(|| Fault::program(format!("unknown dtype {name:?}")))
}

fn sorted<K: AsRef<str>, V>(entries: impl Iterator<Item = (K, V)>) -> Vec<(K, V)> {
    let mut entries: Vec<_> = entries.collect();
    entries.sort_by(|a, b| a.0.as_ref().as_bytes().cmp(b.0.as_ref().as_bytes()));
    entries
}

pub fn build_space(desc: &Json) -> Result<Space, Fault> {
    let (kind, inner) = one(desc)?;
    Ok(match kind {
        "discrete" => {
            let start = inner.get("start").and_then(Json::as_i64).unwrap_or(0);
            let options = DiscreteOptions {
                start,
                ..Default::default()
            };
            Discrete::new(int(inner, "n")?, options)?.into()
        }
        "box" => {
            let dtype = dtype(inner)?;
            let shape: Vec<i64> = dims(inner)?.into_iter().map(|n| n as i64).collect();
            let options = BoxOptions { dtype };
            let (low, high) = (bound(&inner["low"]), bound(&inner["high"]));
            let typed = |value: f64| match dtype.as_str() {
                "bool" | "float16" | "float32" | "float64" => Bound::Float(value),
                _ if value.is_finite() => Bound::Int(value as i64),
                _ => Bound::Float(value),
            };
            spaces::Box::new(typed(low), typed(high), shape, options)?.into()
        }
        "dict" => {
            let map = inner.as_object().ok_or_else(|| Fault::program("dict"))?;
            let children = map
                .iter()
                .map(|(key, child)| Ok((key.clone(), SpaceSpec::from(build_space(child)?))))
                .collect::<Result<Vec<_>, Fault>>()?;
            Dict::new(children)?.into()
        }
        "multi_binary" | "multi_discrete" | "text" | "tuple" => {
            return Err(Fault::Unsupported(format!(
                "rlmesh has no public constructor for a {kind} space"
            )));
        }
        other => return Err(Fault::program(format!("unknown space kind {other:?}"))),
    })
}

pub fn generate(desc: &Json, seed: i64, word: u64, path: &str) -> Result<Value, Fault> {
    let (kind, inner) = one(desc)?;
    Ok(match kind {
        "discrete" => {
            let start = inner.get("start").and_then(Json::as_i64).unwrap_or(0);
            let n = int(inner, "n")? as u64;
            Value::Int(start + (words(seed, word, path, 1)[0] % n) as i64)
        }
        "multi_discrete" => {
            let nvec = inner["nvec"]
                .as_array()
                .ok_or_else(|| Fault::program("nvec"))?;
            let w = words(seed, word, path, nvec.len());
            let ints: Vec<i64> = (w.iter().zip(nvec))
                .map(|(x, n)| (x % n.as_u64().unwrap_or(1)) as i64)
                .collect();
            let bytes: Vec<u8> = ints.iter().flat_map(|v| v.to_le_bytes()).collect();
            Value::Tensor(Tensor::new(&bytes, &[ints.len()], DType::Int64)?)
        }
        "multi_binary" => {
            let shape = dims(inner)?;
            let w = words(seed, word, path, shape.iter().product());
            let bytes: Vec<u8> = w.iter().map(|x| (x & 1) as u8).collect();
            Value::Tensor(Tensor::new(&bytes, &shape, DType::Uint8)?)
        }
        "box" => generate_box(inner, seed, word, path)?,
        "text" => {
            let (lo, hi) = (int(inner, "min_length")?, int(inner, "max_length")?);
            let charset: Vec<char> = inner["charset"]
                .as_str()
                .unwrap_or_default()
                .chars()
                .collect();
            let first = words(seed, word, path, 1)[0];
            let length = lo as u64 + first % (hi - lo + 1) as u64;
            let w = words(seed, word, path, length as usize + 1);
            let text = w[1..]
                .iter()
                .map(|x| charset[(x % charset.len() as u64) as usize])
                .collect();
            Value::Text(text)
        }
        "dict" => {
            let map = inner.as_object().ok_or_else(|| Fault::program("dict"))?;
            let mut out = Metadata::new();
            for (key, child) in sorted(map.iter()) {
                out.insert(
                    key.clone(),
                    generate(child, seed, word, &format!("{path}.{key}"))?,
                );
            }
            Value::Dict(out)
        }
        "tuple" => {
            let items = inner.as_array().ok_or_else(|| Fault::program("tuple"))?;
            let children = items.iter().enumerate();
            Value::Tuple(
                children
                    .map(|(j, child)| generate(child, seed, word, &format!("{path}[{j}]")))
                    .collect::<Result<_, _>>()?,
            )
        }
        other => return Err(Fault::program(format!("unknown space kind {other:?}"))),
    })
}

fn generate_box(desc: &Json, seed: i64, word: u64, path: &str) -> Result<Value, Fault> {
    let dtype = dtype(desc)?;
    let shape = dims(desc)?;
    let w = words(seed, word, path, shape.iter().product());
    let name = dtype.as_str();
    let width = rlmesh::ext::dtype_size(dtype);
    let (lo, hi) = (bound(&desc["low"]), bound(&desc["high"]));
    let mut bytes = Vec::with_capacity(w.len() * width);
    if name == "bool" {
        bytes.extend(w.iter().map(|x| (x & 1) as u8));
    } else if name.starts_with("float") {
        let infinite = lo.is_infinite() && hi.is_infinite();
        if !infinite && !(lo.is_finite() && hi.is_finite()) {
            return Err(Fault::program(
                "a float Box with one finite and one infinite bound is not generated",
            ));
        }
        for x in &w {
            if infinite {
                let mask = if width == 8 {
                    u64::MAX
                } else {
                    (1 << (width * 8)) - 1
                };
                let exponent = [0x7C00, 0x7F80_0000, 0x7FF0_0000_0000_0000][width / 4];
                let top = [0x4000, 0x4000_0000, 0x4000_0000_0000_0000][width / 4];
                let mut raw = x & mask;
                if raw & exponent == exponent {
                    raw &= !top;
                }
                bytes.extend(&raw.to_le_bytes()[..width]);
                continue;
            }
            let u = (x >> 11) as f64 * 2f64.powi(-53);
            let scaled = lo * (1.0 - u) + hi * u;
            match width {
                2 => {
                    let v = f16::from_f64(scaled)
                        .max(f16::from_f64(lo))
                        .min(f16::from_f64(hi));
                    bytes.extend(v.to_le_bytes());
                }
                4 => bytes.extend((scaled as f32).max(lo as f32).min(hi as f32).to_le_bytes()),
                _ => bytes.extend(scaled.max(lo).min(hi).to_le_bytes()),
            }
        }
    } else {
        let bits = width as u32 * 8;
        let (min, max): (i128, i128) = if name.starts_with('u') {
            (0, (1i128 << bits) - 1)
        } else {
            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
        };
        let lo = if lo.is_infinite() { min } else { lo as i128 };
        let hi = if hi.is_infinite() { max } else { hi as i128 };
        let span = (hi - lo + 1) as u128;
        for x in &w {
            let value = if span == 1 << 64 {
                i128::from(*x)
            } else {
                lo + (u128::from(*x) % span) as i128
            };
            bytes.extend(&(value as u64).to_le_bytes()[..width]);
        }
    }
    Ok(Value::Tensor(Tensor::new(&bytes, &shape, dtype)?))
}

fn element_words(tensor: &Tensor) -> Vec<u64> {
    let name = tensor.dtype().as_str();
    let width = rlmesh::ext::dtype_size(tensor.dtype());
    tensor
        .tobytes()
        .chunks(width)
        .map(|chunk| {
            let mut raw = [0u8; 8];
            raw[..width].copy_from_slice(chunk);
            let bits = u64::from_le_bytes(raw);
            if name.starts_with("int") && width < 8 {
                let shift = 64 - 8 * width as u32;
                (((bits << shift) as i64) >> shift) as u64
            } else {
                bits
            }
        })
        .collect()
}

fn leaf(path: &str, code: u64, items: &[u64]) -> u64 {
    let total = items.iter().enumerate().fold(0u64, |sum, (i, w)| {
        sum.wrapping_add((i as u64 + 1).wrapping_mul(mix(*w)))
    });
    mix(fnv(path) ^ mix(code) ^ mix(items.len() as u64) ^ total)
}

fn shape_words(tensor: &Tensor) -> Vec<u64> {
    tensor.shape().iter().map(|n| *n as u64).collect()
}

fn leaves(
    space: Option<&Json>,
    value: &Value,
    path: &str,
    out: &mut Vec<u64>,
) -> Result<(), Fault> {
    let (kind, desc) = match space {
        Some(space) => one(space).map(|(kind, desc)| (Some(kind), Some(desc)))?,
        None => (None, None),
    };
    let field = desc.filter(|_| kind == Some("dict"));
    let item = desc.filter(|_| kind == Some("tuple"));
    match value {
        Value::Tensor(tensor) if matches!(kind, Some("multi_binary" | "multi_discrete")) => {
            let code = if kind == Some("multi_binary") { 6 } else { 7 };
            let mut items = shape_words(tensor);
            if tensor.dtype().as_str().starts_with("float") {
                return Err(Fault::program("a float MultiBinary or MultiDiscrete value"));
            }
            items.extend(element_words(tensor));
            out.push(leaf(path, code, &items));
        }
        Value::Dict(map) => {
            for (key, value) in sorted(map.iter()) {
                let child = field.and_then(|d| d.get(key));
                leaves(child, value, &format!("{path}.{key}"), out)?;
            }
        }
        Value::List(items) | Value::Tuple(items) => {
            for (j, value) in items.iter().enumerate() {
                leaves(
                    item.and_then(|d| d.get(j)),
                    value,
                    &format!("{path}[{j}]"),
                    out,
                )?;
            }
        }
        Value::Bool(flag) => out.push(leaf(path, 2, &[u64::from(*flag)])),
        Value::Int(number) => out.push(leaf(path, 1, &[*number as u64])),
        Value::Float(number) => out.push(leaf(path, 3, &[number.to_bits()])),
        Value::Text(text) => out.push(leaf(
            path,
            4,
            &text.bytes().map(u64::from).collect::<Vec<_>>(),
        )),
        Value::Bytes(bytes) => out.push(leaf(
            path,
            5,
            &bytes.iter().map(|b| u64::from(*b)).collect::<Vec<_>>(),
        )),
        Value::Tensor(tensor) => {
            let index = DTYPES
                .iter()
                .position(|d| *d == tensor.dtype().as_str())
                .unwrap_or(0);
            let mut items = shape_words(tensor);
            items.extend(element_words(tensor));
            out.push(leaf(path, 16 + index as u64, &items));
        }
        other => {
            return Err(Fault::program(format!(
                "no digest for a {:?} value",
                other.kind()
            )));
        }
    }
    Ok(())
}

pub fn digest(space: &Json, value: &Value) -> Result<String, Fault> {
    let mut out = Vec::new();
    leaves(Some(space), value, "$", &mut out)?;
    Ok(format!(
        "{:016x}",
        mix(out.iter().fold(0u64, |a, b| a.wrapping_add(*b)))
    ))
}

fn float_text(number: f64) -> String {
    match number {
        n if n.is_nan() => "nan".into(),
        f64::INFINITY => "inf".into(),
        f64::NEG_INFINITY => "-inf".into(),
        n => format!("{n:?}"),
    }
}

pub fn encode(value: &Value) -> Json {
    match value {
        Value::None => Json::Null,
        Value::Bool(flag) => json!(flag),
        Value::Int(number) => json!(number),
        Value::Float(number) => json!({ "$float": float_text(*number) }),
        Value::Text(text) => json!(text),
        Value::Bytes(bytes) => json!({ "$bytes": STANDARD.encode(bytes) }),
        Value::Tensor(tensor) => json!({ "$array": {
            "dtype": tensor.dtype().as_str(),
            "shape": tensor.shape(),
            "data": STANDARD.encode(tensor.tobytes()),
        }}),
        Value::List(items) => Json::Array(items.iter().map(encode).collect()),
        Value::Tuple(items) => json!({ "$tuple": items.iter().map(encode).collect::<Vec<_>>() }),
        Value::Dict(map) => Json::Object(
            map.iter()
                .map(|(k, v)| (k.to_string(), encode(v)))
                .collect(),
        ),
        other => json!({ "$unknown": format!("{:?}", other.kind()) }),
    }
}

pub fn decode(value: &Json) -> Result<Value, Fault> {
    Ok(match value {
        Json::Null => Value::None,
        Json::Bool(flag) => Value::Bool(*flag),
        Json::Number(number) => match number.as_i64() {
            Some(int) => Value::Int(int),
            None => Value::Float(number.as_f64().unwrap_or(f64::NAN)),
        },
        Json::String(text) => Value::Text(text.clone()),
        Json::Array(items) => Value::List(items.iter().map(decode).collect::<Result<_, _>>()?),
        Json::Object(map) => {
            if let Some(text) = map.get("$float").and_then(Json::as_str) {
                let parsed = text.parse::<f64>();
                return parsed
                    .map(Value::Float)
                    .map_err(|_| Fault::program(format!("float {text:?}")));
            }
            if let Some(data) = map.get("$bytes").and_then(Json::as_str) {
                return Ok(Value::Bytes(base64(data)?));
            }
            if let Some(items) = map.get("$tuple").and_then(Json::as_array) {
                return Ok(Value::Tuple(
                    items.iter().map(decode).collect::<Result<_, _>>()?,
                ));
            }
            if let Some(array) = map.get("$array") {
                let shape = dims(array)?;
                let data = base64(array["data"].as_str().unwrap_or_default())?;
                return Ok(Value::Tensor(Tensor::new(&data, &shape, dtype(array)?)?));
            }
            let mut out = Metadata::new();
            for (key, item) in map {
                out.insert(key.clone(), decode(item)?);
            }
            Value::Dict(out)
        }
    })
}

pub fn decode_dict(value: Option<&Json>) -> Result<Metadata, Fault> {
    match value.map(decode).transpose()? {
        None | Some(Value::None) => Ok(Metadata::new()),
        Some(Value::Dict(map)) => Ok(map),
        Some(other) => Err(Fault::program(format!("not a dict: {:?}", other.kind()))),
    }
}

fn base64(data: &str) -> Result<Vec<u8>, Fault> {
    STANDARD
        .decode(data)
        .map_err(|err| Fault::program(format!("base64: {err}")))
}

fn stacked(kind: &str) -> bool {
    matches!(kind, "box" | "multi_binary" | "multi_discrete")
}

pub fn batch(space: &Json, values: Vec<Value>) -> Result<Value, Fault> {
    let (kind, desc) = one(space)?;
    let column = |values: &[Value], key: &Json| -> Vec<Value> {
        values
            .iter()
            .map(|v| match (v, key) {
                (Value::Dict(map), Json::String(k)) => map.get(k).cloned().unwrap_or(Value::None),
                (Value::Tuple(items), Json::Number(j)) => {
                    items[j.as_u64().unwrap_or(0) as usize].clone()
                }
                _ => Value::None,
            })
            .collect()
    };
    Ok(match kind {
        _ if stacked(kind) => {
            let mut bytes = Vec::new();
            let mut shape = vec![values.len()];
            let mut element = DType::Float32;
            for value in &values {
                let tensor = value.as_tensor()?;
                bytes.extend(tensor.tobytes());
                element = tensor.dtype();
                if shape.len() == 1 {
                    shape.extend(tensor.shape());
                }
            }
            Value::Tensor(Tensor::new(&bytes, &shape, element)?)
        }
        "discrete" => {
            let bytes: Vec<u8> = values
                .iter()
                .map(Value::as_int)
                .collect::<rlmesh::Result<Vec<_>>>()?
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect();
            Value::Tensor(Tensor::new(&bytes, &[values.len()], DType::Int64)?)
        }
        "dict" => {
            let map = desc.as_object().ok_or_else(|| Fault::program("dict"))?;
            let mut out = Metadata::new();
            for (key, child) in map {
                out.insert(key.clone(), batch(child, column(&values, &json!(key)))?);
            }
            Value::Dict(out)
        }
        "tuple" => {
            let items = desc.as_array().ok_or_else(|| Fault::program("tuple"))?;
            Value::Tuple(
                (items.iter().enumerate())
                    .map(|(j, child)| batch(child, column(&values, &json!(j))))
                    .collect::<Result<_, _>>()?,
            )
        }
        _ => Value::List(values),
    })
}

pub fn lane(space: &Json, batch: &Value, k: usize) -> Result<Value, Fault> {
    let (kind, desc) = one(space)?;
    Ok(match (kind, batch) {
        ("discrete", Value::Tensor(tensor)) => {
            let row = element_words(&row(tensor, k)?);
            Value::Int(row[0] as i64)
        }
        (_, Value::Tensor(tensor)) if stacked(kind) => Value::Tensor(row(tensor, k)?),
        ("dict", Value::Dict(map)) => {
            let mut out = Metadata::new();
            for (key, item) in map {
                out.insert(key, lane(&desc[key], item, k)?);
            }
            Value::Dict(out)
        }
        ("tuple", Value::Tuple(items) | Value::List(items)) => Value::Tuple(
            (items.iter().enumerate())
                .map(|(j, item)| lane(&desc[j], item, k))
                .collect::<Result<_, _>>()?,
        ),
        (_, Value::List(items) | Value::Tuple(items)) => items
            .get(k)
            .cloned()
            .ok_or_else(|| Fault::program(format!("no lane {k}")))?,
        (_, other) => {
            return Err(Fault::program(format!(
                "a {kind} batch is a {:?}",
                other.kind()
            )));
        }
    })
}

fn row(tensor: &Tensor, k: usize) -> Result<Tensor, Fault> {
    let lanes = tensor.shape().first().copied().unwrap_or(0);
    if k >= lanes {
        return Err(Fault::program(format!("no lane {k} in a batch of {lanes}")));
    }
    let bytes = tensor.tobytes();
    let size = bytes.len() / lanes;
    Ok(Tensor::new(
        &bytes[k * size..(k + 1) * size],
        &tensor.shape()[1..],
        tensor.dtype(),
    )?)
}
