use std::fmt;
use std::marker::PhantomData;

use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::AcceptSet;
use super::rotations::RotationEncoding;

fn default_name() -> String {
    "custom".to_owned()
}

fn is_default_name(name: &str) -> bool {
    name == "custom"
}

/// The arms name callables that only the process which registered them can run. Everything here
/// treats the value as its `base`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustomEncoding {
    pub base: RotationEncoding,
    #[serde(default = "default_name", skip_serializing_if = "is_default_name")]
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_base: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_base: Option<String>,
}

impl CustomEncoding {
    pub fn new(base: RotationEncoding) -> Self {
        Self {
            base,
            name: default_name(),
            from_base: None,
            to_base: None,
        }
    }

    pub fn base(&self) -> RotationEncoding {
        self.base
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.from_base.is_none() && self.to_base.is_none() {
            return Err(format!(
                "custom encoding {:?} needs at least one of from_base (observation \
                 side) or to_base (action side)",
                self.name
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Encoding<N> {
    Native(N),
    Custom(CustomEncoding),
}

pub type StateEncoding = Encoding<AcceptSet<RotationEncoding>>;

pub type ActionEncoding = Encoding<RotationEncoding>;

impl<N> Encoding<N> {
    pub fn custom(&self) -> Option<&CustomEncoding> {
        match self {
            Encoding::Custom(custom) => Some(custom),
            Encoding::Native(_) => None,
        }
    }
}

impl StateEncoding {
    pub fn accept_set(&self) -> AcceptSet<RotationEncoding> {
        match self {
            Encoding::Native(set) => set.clone(),
            Encoding::Custom(custom) => AcceptSet::single(custom.base),
        }
    }

    pub fn base(&self) -> Option<RotationEncoding> {
        match self {
            Encoding::Native(set) => set.first_known(),
            Encoding::Custom(custom) => Some(custom.base),
        }
    }
}

impl ActionEncoding {
    pub fn base(&self) -> RotationEncoding {
        match self {
            Encoding::Native(encoding) => *encoding,
            Encoding::Custom(custom) => custom.base,
        }
    }
}

impl From<RotationEncoding> for StateEncoding {
    fn from(encoding: RotationEncoding) -> Self {
        Encoding::Native(AcceptSet::single(encoding))
    }
}

impl From<RotationEncoding> for ActionEncoding {
    fn from(encoding: RotationEncoding) -> Self {
        Encoding::Native(encoding)
    }
}

impl<N> From<CustomEncoding> for Encoding<N> {
    fn from(custom: CustomEncoding) -> Self {
        Encoding::Custom(custom)
    }
}

impl<N: Serialize> Serialize for Encoding<N> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Encoding::Native(native) => native.serialize(serializer),
            Encoding::Custom(custom) => custom.serialize(serializer),
        }
    }
}

impl<'de, N: Deserialize<'de>> Deserialize<'de> for Encoding<N> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct EncodingVisitor<N>(PhantomData<N>);

        impl<'de, N: Deserialize<'de>> Visitor<'de> for EncodingVisitor<N> {
            type Value = Encoding<N>;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str(
                    "an encoding name, a list of encoding names, or a \
                     custom-encoding object",
                )
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<Encoding<N>, E> {
                N::deserialize(de::value::StrDeserializer::new(value)).map(Encoding::Native)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Encoding<N>, A::Error> {
                N::deserialize(de::value::SeqAccessDeserializer::new(seq)).map(Encoding::Native)
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Encoding<N>, A::Error> {
                let custom =
                    CustomEncoding::deserialize(de::value::MapAccessDeserializer::new(map))?;
                custom.validate().map_err(de::Error::custom)?;
                Ok(Encoding::Custom(custom))
            }
        }

        deserializer.deserialize_any(EncodingVisitor(PhantomData))
    }
}

#[cfg(test)]
mod tests {
    use super::{ActionEncoding, CustomEncoding, StateEncoding};
    use crate::spec::rotations::RotationEncoding;

    #[test]
    fn custom_encoding_object_round_trips() {
        let json = r#"{"base":"euler_xyz","name":"default_rot","from_base":"m:f","to_base":"m:g"}"#;
        let custom: CustomEncoding = serde_json::from_str(json).unwrap();
        assert_eq!(custom.base, RotationEncoding::EulerXyz);
        assert_eq!(custom.name, "default_rot");
        assert_eq!(custom.from_base.as_deref(), Some("m:f"));
        assert_eq!(custom.to_base.as_deref(), Some("m:g"));
        assert_eq!(serde_json::to_string(&custom).unwrap(), json);
    }

    #[test]
    fn default_name_is_elided_on_the_wire() {
        let custom: CustomEncoding =
            serde_json::from_str(r#"{"base":"rot6d","from_base":"m:f"}"#).unwrap();
        assert_eq!(custom.name, "custom");
        assert_eq!(
            serde_json::to_string(&custom).unwrap(),
            r#"{"base":"rot6d","from_base":"m:f"}"#
        );
    }

    #[test]
    fn custom_needs_at_least_one_arm() {
        let err = serde_json::from_str::<StateEncoding>(r#"{"base":"euler_xyz"}"#).unwrap_err();
        assert!(
            err.to_string().contains("at least one of from_base"),
            "{err}"
        );
    }

    #[test]
    fn custom_rejects_unknown_field() {
        let err = serde_json::from_str::<StateEncoding>(
            r#"{"base":"euler_xyz","from_base":"m:f","extra_field":"nope"}"#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("unknown field"), "{err}");
    }

    #[test]
    fn state_encoding_native_forms_round_trip() {
        let bare: StateEncoding = serde_json::from_str(r#""quat_xyzw""#).unwrap();
        assert!(matches!(bare, StateEncoding::Native(_)));
        assert_eq!(serde_json::to_string(&bare).unwrap(), r#""quat_xyzw""#);
        assert_eq!(bare.base(), Some(RotationEncoding::QuatXyzw));

        let list: StateEncoding = serde_json::from_str(r#"["rot6d","quat_xyzw"]"#).unwrap();
        assert_eq!(
            serde_json::to_string(&list).unwrap(),
            r#"["rot6d","quat_xyzw"]"#
        );
        assert_eq!(
            list.accept_set().first_known(),
            Some(RotationEncoding::Rot6d)
        );
    }

    #[test]
    fn state_encoding_custom_shadows_to_base() {
        let custom: StateEncoding =
            serde_json::from_str(r#"{"base":"euler_xyz","from_base":"m:f"}"#).unwrap();
        assert_eq!(custom.base(), Some(RotationEncoding::EulerXyz));
        assert_eq!(
            custom.accept_set().first_known(),
            Some(RotationEncoding::EulerXyz)
        );
        assert!(custom.custom().is_some());
    }

    #[test]
    fn action_encoding_native_and_custom_but_not_list() {
        let native: ActionEncoding = serde_json::from_str(r#""rot6d""#).unwrap();
        assert_eq!(native.base(), RotationEncoding::Rot6d);
        assert_eq!(serde_json::to_string(&native).unwrap(), r#""rot6d""#);

        let custom: ActionEncoding =
            serde_json::from_str(r#"{"base":"euler_xyz","to_base":"m:g"}"#).unwrap();
        assert_eq!(custom.base(), RotationEncoding::EulerXyz);
        assert!(custom.custom().is_some());

        assert!(serde_json::from_str::<ActionEncoding>(r#"["rot6d","quat_wxyz"]"#).is_err());
        assert!(serde_json::from_str::<ActionEncoding>(r#""rot10d""#).is_err());
    }
}
