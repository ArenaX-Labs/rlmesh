//! Unknown entries are kept and skipped, so an older build still negotiates over the ones it knows.
//! A set with none of those is refused at resolve, not when read.

use std::collections::BTreeSet;
use std::fmt;
use std::marker::PhantomData;

use serde::de::{self, SeqAccess, Visitor};
use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

pub trait WireVocab: Copy + Eq + Sized {
    fn from_wire(name: &str) -> Option<Self>;
    fn as_wire(self) -> &'static str;
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Entry<T> {
    Known(T),
    Unknown(String),
}

impl<T: WireVocab> Entry<T> {
    fn parse(raw: String) -> Self {
        match T::from_wire(&raw) {
            Some(value) => Entry::Known(value),
            None => Entry::Unknown(raw),
        }
    }

    fn wire(&self) -> &str {
        match self {
            Entry::Known(value) => value.as_wire(),
            Entry::Unknown(raw) => raw,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcceptSet<T> {
    // Never empty.
    entries: Vec<Entry<T>>,
}

impl<T: WireVocab> AcceptSet<T> {
    pub fn single(value: T) -> Self {
        AcceptSet {
            entries: vec![Entry::Known(value)],
        }
    }

    pub fn of(values: impl IntoIterator<Item = T>) -> Option<Self> {
        let mut entries: Vec<Entry<T>> = Vec::new();
        for value in values {
            if !entries.contains(&Entry::Known(value)) {
                entries.push(Entry::Known(value));
            }
        }
        (!entries.is_empty()).then_some(AcceptSet { entries })
    }

    pub fn known(&self) -> impl Iterator<Item = T> + '_ {
        self.entries.iter().filter_map(|entry| match entry {
            Entry::Known(value) => Some(*value),
            Entry::Unknown(_) => None,
        })
    }

    pub fn first_known(&self) -> Option<T> {
        self.known().next()
    }

    pub fn accepts(&self, value: T) -> bool {
        self.known().any(|known| known == value)
    }

    pub fn wire_names(&self) -> Vec<&str> {
        self.entries.iter().map(Entry::wire).collect()
    }
}

impl<T: WireVocab> Serialize for AcceptSet<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // One entry is a bare string: that is how a single value was always written.
        if let [only] = self.entries.as_slice() {
            return serializer.serialize_str(only.wire());
        }
        let mut seq = serializer.serialize_seq(Some(self.entries.len()))?;
        for entry in &self.entries {
            seq.serialize_element(entry.wire())?;
        }
        seq.end()
    }
}

impl<'de, T: WireVocab> Deserialize<'de> for AcceptSet<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct AcceptSetVisitor<T>(PhantomData<T>);

        impl<'de, T: WireVocab> Visitor<'de> for AcceptSetVisitor<T> {
            type Value = AcceptSet<T>;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("an encoding name or a non-empty list of encoding names")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<AcceptSet<T>, E> {
                Ok(AcceptSet {
                    entries: vec![Entry::parse(value.to_owned())],
                })
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<AcceptSet<T>, A::Error> {
                let mut entries: Vec<Entry<T>> = Vec::new();
                let mut seen: BTreeSet<String> = BTreeSet::new();
                while let Some(raw) = seq.next_element::<String>()? {
                    if seen.insert(raw.clone()) {
                        entries.push(Entry::parse(raw));
                    }
                }
                if entries.is_empty() {
                    return Err(de::Error::custom(
                        "an encoding preference list must name at least one encoding",
                    ));
                }
                Ok(AcceptSet { entries })
            }
        }

        deserializer.deserialize_any(AcceptSetVisitor(PhantomData))
    }
}

impl WireVocab for super::Provenance {
    fn from_wire(name: &str) -> Option<Self> {
        Self::from_name(name)
    }

    fn as_wire(self) -> &'static str {
        self.as_str()
    }
}

#[cfg(test)]
mod tests {
    use super::{AcceptSet, WireVocab};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Vocab {
        A,
        B,
    }

    impl WireVocab for Vocab {
        fn from_wire(name: &str) -> Option<Self> {
            match name {
                "a" => Some(Vocab::A),
                "b" => Some(Vocab::B),
                _ => None,
            }
        }
        fn as_wire(self) -> &'static str {
            match self {
                Vocab::A => "a",
                Vocab::B => "b",
            }
        }
    }

    fn parse(json: &str) -> AcceptSet<Vocab> {
        serde_json::from_str(json).expect("parse")
    }

    #[test]
    fn singleton_round_trips_as_a_bare_string() {
        let set = parse(r#""a""#);
        assert_eq!(set.known().collect::<Vec<_>>(), vec![Vocab::A]);
        assert_eq!(serde_json::to_string(&set).unwrap(), r#""a""#);
        assert_eq!(AcceptSet::single(Vocab::A), set);
    }

    #[test]
    fn list_preserves_order_and_serializes_as_a_list() {
        let set = parse(r#"["b", "a"]"#);
        assert_eq!(set.known().collect::<Vec<_>>(), vec![Vocab::B, Vocab::A]);
        assert_eq!(set.first_known(), Some(Vocab::B));
        assert!(set.accepts(Vocab::A));
        assert_eq!(serde_json::to_string(&set).unwrap(), r#"["b","a"]"#);
    }

    #[test]
    fn unknown_entries_are_tolerated_and_skipped() {
        let set = parse(r#"["c", "a"]"#);
        assert_eq!(set.known().collect::<Vec<_>>(), vec![Vocab::A]);
        assert_eq!(set.first_known(), Some(Vocab::A));
        assert_eq!(set.wire_names(), vec!["c", "a"]);
        assert_eq!(serde_json::to_string(&set).unwrap(), r#"["c","a"]"#);
    }

    #[test]
    fn a_wholly_unknown_declaration_has_no_known_value() {
        let set = parse(r#""rot10d""#);
        assert_eq!(set.first_known(), None);
        assert_eq!(set.known().count(), 0);
        assert_eq!(serde_json::to_string(&set).unwrap(), r#""rot10d""#);
    }

    #[test]
    fn duplicate_entries_are_de_duplicated_in_order() {
        let set = parse(r#"["a", "b", "a"]"#);
        assert_eq!(set.wire_names(), vec!["a", "b"]);
    }

    #[test]
    fn empty_list_is_rejected_at_parse() {
        let err = serde_json::from_str::<AcceptSet<Vocab>>("[]").unwrap_err();
        assert!(
            err.to_string().contains("at least one encoding"),
            "got: {err}"
        );
    }

    #[test]
    fn a_provenance_set_tolerates_an_unknown_value() {
        use crate::spec::Provenance;
        let set: AcceptSet<Provenance> = serde_json::from_str(r#""estimated""#).unwrap();
        assert_eq!(set.first_known(), Some(Provenance::Estimated));
        assert_eq!(serde_json::to_string(&set).unwrap(), r#""estimated""#);
        let set: AcceptSet<Provenance> =
            serde_json::from_str(r#"["privileged", "estimated", "guessed"]"#).unwrap();
        assert_eq!(set.known().count(), 2);
        assert_eq!(set.wire_names(), vec!["privileged", "estimated", "guessed"]);
    }
}
