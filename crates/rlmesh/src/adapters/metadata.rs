//! A v1 declaration as contract metadata, and the checks a declaration built in code gets.
use super::core;
use crate::specs::{json_to_value, value_to_json};
use crate::{Error, Metadata, Result, Value};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value as Json;
use std::collections::BTreeSet;
use std::sync::Mutex;

fn err(e: impl std::fmt::Display) -> Error {
    Error::invalid_argument(e.to_string())
}

/// `spec` read back from its wire form, which runs the checks a parsed declaration gets on one
/// built in code.
pub(crate) fn checked<T: Serialize + DeserializeOwned + PartialEq>(spec: &T) -> Result<T> {
    let read: T = core::parse_value(serde_json::to_value(spec).map_err(err)?).map_err(err)?;
    if read != *spec {
        return Err(err(
            "the declaration does not survive its JSON form; every number in it must be finite",
        ));
    }
    Ok(read)
}

/// Warn the author of `declaration` about each word in it that no vocabulary here lists, once in
/// the process: a factory hands the same tags over for every env it makes.
pub(crate) fn warn_unknown_words(declaration: &impl Serialize) -> Result<()> {
    static WARNED: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
    let json = serde_json::to_value(declaration).map_err(err)?;
    let mut fresh = core::unknown_words(&json);
    fresh.retain(|text| {
        let mut warned = WARNED.lock().unwrap_or_else(|err| err.into_inner());
        warned.insert(text.clone())
    });
    fresh
        .into_iter()
        .try_for_each(|text| crate::warnings::warn(crate::WarningCategory::UserWarning, text))
}

/// A v1 declaration as contract metadata: its typed dictionary, its canonical JSON, and the
/// fragment under its metadata key. Every form is checked as the strict publish gate checks it,
/// so an unknown field or kind is refused.
pub trait SpecMetadata: Sized {
    /// The contract metadata key the declaration is published under.
    const KEY: &'static str;

    /// Validate and serialize to canonical typed metadata.
    ///
    /// # Errors
    ///
    /// A declaration its own parse refuses, an unknown field or kind, or a model spec with a
    /// custom input.
    fn to_dict(&self) -> Result<Metadata>;

    /// Read and validate a JSON representation.
    ///
    /// # Errors
    ///
    /// Malformed JSON, a declaration its parse refuses, or an unknown field or kind.
    fn from_json(payload: &str) -> Result<Self>;

    /// Serialize to canonical compact, sorted UTF-8 JSON.
    ///
    /// # Errors
    ///
    /// As [`to_dict`](Self::to_dict).
    fn to_json(&self) -> Result<String> {
        format_json(&value_to_json(&Value::Dict(self.to_dict()?))?)
    }

    /// The fragment to merge into contract metadata.
    ///
    /// # Errors
    ///
    /// As [`to_dict`](Self::to_dict).
    fn to_metadata(&self) -> Result<Metadata> {
        let mut metadata = Metadata::new();
        metadata.insert(Self::KEY, self.to_dict()?);
        Ok(metadata)
    }

    /// Read and validate a typed metadata representation.
    ///
    /// # Errors
    ///
    /// As [`from_json`](Self::from_json), or a value JSON cannot carry.
    fn from_dict(data: &Metadata) -> Result<Self> {
        Self::from_json(&metadata_json(data)?)
    }

    /// Read the versioned metadata key; absent or None yields None.
    ///
    /// # Errors
    ///
    /// The key holds something other than a mapping, or [`from_dict`](Self::from_dict) fails.
    fn from_metadata(metadata: &Metadata) -> Result<Option<Self>> {
        match metadata.get(Self::KEY) {
            None | Some(Value::None) => Ok(None),
            Some(Value::Dict(data)) => Self::from_dict(data).map(Some),
            _ => Err(Error::adapter_resolution(format!(
                "metadata key {:?} must hold a mapping",
                Self::KEY
            ))),
        }
    }
}

fn has_custom(node: &core::InputNode) -> bool {
    node.leaves()
        .iter()
        .any(|(_, leaf)| matches!(leaf, core::ModelLeaf::Custom(_)))
}

impl SpecMetadata for core::ModelSpec {
    const KEY: &'static str = core::MODEL_METADATA_KEY;

    fn to_dict(&self) -> Result<Metadata> {
        if has_custom(&self.input) {
            return Err(err(
                "custom input cannot be published in v1 contract metadata",
            ));
        }
        let spec = checked(self)?;
        core::reject_unknowns_model(&spec).map_err(err)?;
        metadata(serde_json::to_value(spec).map_err(err)?)
    }

    fn from_json(payload: &str) -> Result<Self> {
        let spec: Self = core::parse(payload).map_err(err)?;
        core::reject_unknowns_model(&spec).map_err(err)?;
        Ok(spec)
    }
}

impl SpecMetadata for core::EnvTags {
    const KEY: &'static str = core::ENV_METADATA_KEY;

    fn to_dict(&self) -> Result<Metadata> {
        let tags = checked(self)?;
        core::reject_unknowns_env(&tags).map_err(err)?;
        metadata(serde_json::to_value(tags).map_err(err)?)
    }

    fn from_json(payload: &str) -> Result<Self> {
        let tags: Self = core::parse(payload).map_err(err)?;
        core::reject_unknowns_env(&tags).map_err(err)?;
        Ok(tags)
    }
}

fn metadata(json: Json) -> Result<Metadata> {
    match json_to_value(json) {
        Value::Dict(dict) => Ok(dict),
        _ => Err(err("expected a metadata dictionary")),
    }
}

pub(crate) fn format_json(json: &Json) -> Result<String> {
    serde_json::to_string(&sorted(json.clone())).map_err(err)
}

pub(crate) fn sorted(json: Json) -> Json {
    match json {
        Json::Object(map) => {
            let mut pairs: Vec<_> = map.into_iter().collect();
            pairs.sort_by(|a, b| a.0.cmp(&b.0));
            Json::Object(pairs.into_iter().map(|(k, v)| (k, sorted(v))).collect())
        }
        Json::Array(items) => Json::Array(items.into_iter().map(sorted).collect()),
        other => other,
    }
}

fn metadata_json(metadata: &Metadata) -> Result<String> {
    Ok(format!(
        "{{{}}}",
        metadata
            .iter()
            .map(|(k, v)| Ok(format!(
                "{}:{}",
                serde_json::to_string(k).map_err(err)?,
                value_json(v)?
            )))
            .collect::<Result<Vec<_>>>()?
            .join(",")
    ))
}

pub(crate) fn value_json(value: &Value) -> Result<String> {
    match value {
        Value::Float(v) if !v.is_finite() => Err(err("adapter JSON numbers must be finite")),
        Value::Bytes(_) | Value::Tensor(_) => {
            Err(err("adapter JSON cannot contain bytes or tensors"))
        }
        Value::Dict(dict) => metadata_json(dict),
        Value::List(items) | Value::Tuple(items) => Ok(format!(
            "[{}]",
            items
                .iter()
                .map(value_json)
                .collect::<Result<Vec<_>>>()?
                .join(",")
        )),
        _ => serde_json::to_string(&value_to_json(value)?).map_err(err),
    }
}
