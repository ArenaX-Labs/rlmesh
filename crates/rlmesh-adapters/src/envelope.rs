//! The describe envelope: the versioned JSON artifact that fully describes an
//! `EnvFactory` or `Model`.
//!
//! A producer gathers the language-specific pieces (signature reflection,
//! variants, spaces, runtime versions) into one JSON object;
//! [`build_describe_envelope`] stamps the schema version, validates the wrapper
//! and serializes the whole tree, the wrapper's fields in a fixed order and
//! nested objects with sorted keys, so identical logical
//! input gives identical bytes from any producer language. Sub-pieces are carried
//! opaque: the envelope owns only the wrapper, the ordering and the serialization.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::keys::DESCRIBE_SCHEMA_VERSION;

const MAX_PIECES_BYTES: usize = 4 << 20;

/// What an envelope describes. An unknown kind is rejected; the wire form is `"env"` or
/// `"model"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Env,
    Model,
}

impl Kind {
    fn parse(raw: &str) -> Result<Self, EnvelopeError> {
        match raw {
            "env" => Ok(Self::Env),
            "model" => Ok(Self::Model),
            other => Err(EnvelopeError::UnknownKind(other.to_owned())),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pieces {
    #[serde(default)]
    target: Option<Value>,
    #[serde(default)]
    env_spec: Option<Value>,
    #[serde(default)]
    env_tags: Option<Value>,
    #[serde(default)]
    env_contracts: Option<Value>,
    #[serde(default)]
    model_spec: Option<Value>,
    #[serde(default)]
    spec_less: Option<Value>,
    #[serde(default)]
    corners: Option<Value>,
    #[serde(default)]
    native_chunk: Option<Value>,
    #[serde(default)]
    execution_horizon: Option<Value>,
    #[serde(default)]
    params: Option<Value>,
    #[serde(default)]
    variants: Option<Value>,
    #[serde(default)]
    runtime: Option<Value>,
}

impl Pieces {
    fn check_kind(&self, kind: Kind) -> Result<(), EnvelopeError> {
        let offender = match kind {
            Kind::Env if self.model_spec.is_some() => Some("model_spec"),
            Kind::Env if self.spec_less.is_some() => Some("spec_less"),
            Kind::Env if self.corners.is_some() => Some("corners"),
            Kind::Env if self.native_chunk.is_some() => Some("native_chunk"),
            Kind::Env if self.execution_horizon.is_some() => Some("execution_horizon"),
            Kind::Model if self.env_spec.is_some() => Some("env_spec"),
            Kind::Model if self.env_tags.is_some() => Some("env_tags"),
            Kind::Model if self.env_contracts.is_some() => Some("env_contracts"),
            _ => None,
        };
        match offender {
            Some(field) => Err(EnvelopeError::KindMismatch { kind, field }),
            None => Ok(()),
        }
    }
}

#[derive(Debug, Serialize)]
struct EnvEnvelope {
    schema_version: u32,
    kind: Kind,
    #[serde(skip_serializing_if = "Option::is_none")]
    generated_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    target: Option<Value>,
    env_spec: Value,
    env_tags: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    env_contracts: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    params: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    variants: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    runtime: Option<Value>,
}

#[derive(Debug, Serialize)]
struct ModelEnvelope {
    schema_version: u32,
    kind: Kind,
    #[serde(skip_serializing_if = "Option::is_none")]
    generated_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    target: Option<Value>,
    model_spec: Value,
    /// `true` for a built model known to have no spec. Absent, a null `model_spec` does not
    /// say so: the class may set one in `load()`.
    #[serde(skip_serializing_if = "Option::is_none")]
    spec_less: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    corners: Option<Value>,
    /// The model's declared native chunk length K, when it declares one; absent
    /// for the elastic (undeclared) contract.
    #[serde(skip_serializing_if = "Option::is_none")]
    native_chunk: Option<Value>,
    /// The execution horizon a built model's `load()` chose for its
    /// checkpoint, which a run naming none executes at; absent when `load()`
    /// set none (the spec's `timing.execution`, then 1, apply).
    #[serde(skip_serializing_if = "Option::is_none")]
    execution_horizon: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    params: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    variants: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    runtime: Option<Value>,
}

/// Errors a producer can hit building an envelope.
#[derive(Debug, thiserror::Error)]
pub enum EnvelopeError {
    #[error("pieces blob is {0} bytes, over the {MAX_PIECES_BYTES}-byte limit")]
    TooLarge(usize),
    #[error("unknown kind {0:?}; expected \"env\" or \"model\"")]
    UnknownKind(String),
    #[error("{field} is not allowed on a {kind:?} envelope")]
    KindMismatch { kind: Kind, field: &'static str },
    #[error("generated_at must be an RFC-3339 timestamp, got {0:?}")]
    BadTimestamp(String),
    #[error("could not parse pieces: {0}")]
    Parse(serde_json::Error),
    #[error("could not serialize envelope: {0}")]
    Serialize(serde_json::Error),
}

/// Build the canonical describe-envelope JSON string.
///
/// `kind` is `"env"` or `"model"`; `pieces_json` is the producer's sub-pieces as one JSON
/// object. `generated_at`, when given, must be RFC 3339; omit it for a content-addressable
/// artifact. The schema version is stamped here, never by the caller.
pub fn build_describe_envelope(
    kind: &str,
    pieces_json: &str,
    generated_at: Option<&str>,
) -> Result<String, EnvelopeError> {
    if pieces_json.len() > MAX_PIECES_BYTES {
        return Err(EnvelopeError::TooLarge(pieces_json.len()));
    }
    let kind = Kind::parse(kind)?;
    if let Some(ts) = generated_at
        && !is_rfc3339(ts)
    {
        return Err(EnvelopeError::BadTimestamp(ts.to_owned()));
    }
    let pieces: Pieces = serde_json::from_str(pieces_json).map_err(EnvelopeError::Parse)?;
    pieces.check_kind(kind)?;

    let generated_at = generated_at.map(str::to_owned);
    match kind {
        Kind::Env => serde_json::to_string(&EnvEnvelope {
            schema_version: DESCRIBE_SCHEMA_VERSION,
            kind,
            generated_at,
            target: pieces.target,
            env_spec: pieces.env_spec.unwrap_or(Value::Null),
            env_tags: pieces.env_tags.unwrap_or(Value::Null),
            env_contracts: pieces.env_contracts,
            params: pieces.params,
            variants: pieces.variants,
            runtime: pieces.runtime,
        }),
        Kind::Model => serde_json::to_string(&ModelEnvelope {
            schema_version: DESCRIBE_SCHEMA_VERSION,
            kind,
            generated_at,
            target: pieces.target,
            model_spec: pieces.model_spec.unwrap_or(Value::Null),
            spec_less: pieces.spec_less,
            corners: pieces.corners,
            native_chunk: pieces.native_chunk,
            execution_horizon: pieces.execution_horizon,
            params: pieces.params,
            variants: pieces.variants,
            runtime: pieces.runtime,
        }),
    }
    .map_err(EnvelopeError::Serialize)
}

fn is_rfc3339(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() < 20 || b.len() > 64 {
        return false;
    }
    let digit = |i: usize| b[i].is_ascii_digit();
    let at = |i: usize, c: u8| b[i] == c;
    if !(digit(0)
        && digit(1)
        && digit(2)
        && digit(3)
        && at(4, b'-')
        && digit(5)
        && digit(6)
        && at(7, b'-')
        && digit(8)
        && digit(9))
    {
        return false;
    }
    if !at(10, b'T') {
        return false;
    }
    if !(digit(11)
        && digit(12)
        && at(13, b':')
        && digit(14)
        && digit(15)
        && at(16, b':')
        && digit(17)
        && digit(18))
    {
        return false;
    }
    let mut i = 19;
    if i < b.len() && b[i] == b'.' {
        i += 1;
        let start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return false;
        }
    }
    match b.get(i) {
        Some(b'Z') => i + 1 == b.len(),
        Some(b'+') | Some(b'-') => {
            b.len() - i == 6
                && digit(i + 1)
                && digit(i + 2)
                && at(i + 3, b':')
                && digit(i + 4)
                && digit(i + 5)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> Value {
        serde_json::from_str(s).expect("valid json")
    }

    #[test]
    fn stamps_version_and_orders_wrapper_first() {
        let out = build_describe_envelope(
            "env",
            r#"{"env_tags": {"b": 1, "a": 2}, "params": {"signature_tier": []}}"#,
            None,
        )
        .expect("builds");
        assert!(out.starts_with(r#"{"schema_version":1,"kind":"env","#));
        assert!(out.contains(r#""env_tags":{"a":2,"b":1}"#));
        assert!(!out.contains("generated_at"));
        assert!(!out.contains("model_spec"));
        let v = parse(&out);
        assert_eq!(v["schema_version"], 1);
        assert_eq!(v["kind"], "env");
    }

    #[test]
    fn byte_identical_regardless_of_input_key_order() {
        let a = build_describe_envelope("model", r#"{"model_spec":{"x":1,"y":2}}"#, None).unwrap();
        let b = build_describe_envelope("model", r#"{"model_spec":{"y":2,"x":1}}"#, None).unwrap();
        assert_eq!(
            a, b,
            "sorted re-serialization must erase producer key order"
        );
    }

    #[test]
    fn caller_supplied_timestamp_passes_through() {
        let out =
            build_describe_envelope("env", "{}", Some("2026-06-28T19:30:00Z")).expect("builds");
        assert!(out.contains(r#""generated_at":"2026-06-28T19:30:00Z""#));
        assert!(build_describe_envelope("env", "{}", Some("2026-06-28T19:30:00.5+01:00")).is_ok());
    }

    #[test]
    fn rejects_bad_timestamp() {
        let err = build_describe_envelope("env", "{}", Some("June 28")).unwrap_err();
        assert!(matches!(err, EnvelopeError::BadTimestamp(_)));
        assert!(!is_rfc3339("2026-06-28 19:30:00Z"));
        assert!(!is_rfc3339("2026-06-28T19:30:00"));
        assert!(!is_rfc3339("2026-06-28T19:30:00.Z"));
    }

    #[test]
    fn generated_at_follows_the_rfc_3339_date_time_grammar() {
        let fraction = |digits: usize| format!("2026-06-28T19:30:00.{}Z", "1".repeat(digits));
        let (longest, too_long) = (fraction(43), fraction(44));
        assert_eq!((longest.len(), too_long.len()), (64, 65));
        for (ts, accepted) in [
            ("1985-04-12T23:20:50.52Z", true),
            ("1996-12-19T16:39:57-08:00", true),
            ("1990-12-31T23:59:60Z", true),
            ("1937-01-01T12:00:27.87+00:20", true),
            ("2026-06-28T19:30:00-00:00", true),
            (longest.as_str(), true),
            (too_long.as_str(), false),
            ("2026/06/28T19:30:00Z", false),
            ("2026-06-28T19:30.00Z", false),
            ("2026-06-28T19:30Z", false),
            ("26-06-28T19:30:00Z", false),
            ("2026-0x-28T19:30:00Z", false),
            ("2026-06-x8T19:30:00Z", false),
            ("2026-06-28T19:3x:00Z", false),
            ("2026-06-28T19:30:00.123", false),
            ("2026-06-28T19:30:00+01:x0", false),
            ("2026-06-28T19:30:00+01-00", false),
            ("2026-06-28T19:30:00+x1:00", false),
            ("2026-06-28T19:30:00+0100", false),
            ("2026-06-28T19:30:00+01:00:00", false),
            ("2026-06-28T19:30:00Zjunk", false),
        ] {
            let built = build_describe_envelope("env", "{}", Some(ts));
            assert_eq!(built.is_ok(), accepted, "{ts}: {built:?}");
        }
    }

    #[test]
    fn rejects_unknown_kind() {
        let err = build_describe_envelope("widget", "{}", None).unwrap_err();
        assert!(matches!(err, EnvelopeError::UnknownKind(k) if k == "widget"));
    }

    #[test]
    fn rejects_unknown_top_level_field() {
        let err = build_describe_envelope("env", r#"{"bogus": 1}"#, None).unwrap_err();
        assert!(matches!(err, EnvelopeError::Parse(_)));
    }

    #[test]
    fn enforces_env_vs_model_invariant() {
        for (kind, wrong) in [
            (Kind::Env, "model_spec"),
            (Kind::Env, "corners"),
            (Kind::Env, "native_chunk"),
            (Kind::Env, "execution_horizon"),
            (Kind::Model, "env_spec"),
            (Kind::Model, "env_tags"),
            (Kind::Model, "env_contracts"),
        ] {
            let name = if kind == Kind::Env { "env" } else { "model" };
            let pieces = format!(r#"{{"{wrong}": {{"x": 1}}}}"#);
            let err = build_describe_envelope(name, &pieces, None).unwrap_err();
            assert!(
                matches!(err, EnvelopeError::KindMismatch { kind: k, field } if k == kind && field == wrong),
                "{name} {wrong}: {err:?}"
            );
        }
    }

    #[test]
    fn model_spec_is_present_even_when_null() {
        let out = build_describe_envelope("model", "{}", None).expect("builds");
        assert!(out.contains(r#""model_spec":null"#));
        assert!(!out.contains("env_spec") && !out.contains("env_tags"));
        let env = build_describe_envelope("env", r#"{"env_spec":{"a":1}}"#, None).unwrap();
        assert!(env.contains(r#""env_tags":null"#));
        assert!(!env.contains("model_spec"));
    }

    #[test]
    fn a_loaded_execution_horizon_is_a_model_only_piece() {
        let out = build_describe_envelope("model", r#"{"execution_horizon":8}"#, None).unwrap();
        assert!(out.contains(r#""execution_horizon":8"#));
        assert!(
            !build_describe_envelope("model", "{}", None)
                .unwrap()
                .contains("execution_horizon")
        );
        assert!(matches!(
            build_describe_envelope("env", r#"{"execution_horizon":8}"#, None).unwrap_err(),
            EnvelopeError::KindMismatch {
                kind: Kind::Env,
                field: "execution_horizon"
            }
        ));
    }

    #[test]
    fn native_chunk_is_a_model_only_piece() {
        let out = build_describe_envelope("model", r#"{"native_chunk":30}"#, None).expect("builds");
        assert!(out.contains(r#""native_chunk":30"#));
        let bare = build_describe_envelope("model", "{}", None).expect("builds");
        assert!(!bare.contains("native_chunk"));
        assert!(matches!(
            build_describe_envelope("env", r#"{"native_chunk":30}"#, None).unwrap_err(),
            EnvelopeError::KindMismatch {
                kind: Kind::Env,
                field: "native_chunk"
            }
        ));
    }

    #[test]
    fn env_contracts_is_env_only_and_omitted_when_absent() {
        let plain = build_describe_envelope("env", r#"{"env_spec":{"a":1}}"#, None).unwrap();
        assert!(!plain.contains("env_contracts"));
        let branched = build_describe_envelope(
            "env",
            r#"{"env_spec":{"a":1},"env_contracts":{"discriminants":["action_type"]}}"#,
            None,
        )
        .unwrap();
        assert!(
            branched
                .contains(r#""env_tags":null,"env_contracts":{"discriminants":["action_type"]}"#)
        );
        assert!(matches!(
            build_describe_envelope("model", r#"{"env_contracts":{}}"#, None).unwrap_err(),
            EnvelopeError::KindMismatch {
                kind: Kind::Model,
                field: "env_contracts"
            }
        ));
    }

    #[test]
    fn pieces_up_to_the_limit_build_and_one_byte_more_is_refused() {
        let pieces = |len: usize| format!(r#"{{"params":"{}"}}"#, "x".repeat(len - 13));
        assert!(build_describe_envelope("env", &pieces(MAX_PIECES_BYTES), None).is_ok());
        assert!(matches!(
            build_describe_envelope("env", &pieces(MAX_PIECES_BYTES + 1), None).unwrap_err(),
            EnvelopeError::TooLarge(len) if len == MAX_PIECES_BYTES + 1
        ));
    }
}
