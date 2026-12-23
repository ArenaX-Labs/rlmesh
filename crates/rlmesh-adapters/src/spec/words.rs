//! The open vocabularies of a declaration. A reader keeps a word it does not know, so a newer
//! declaration survives it; an author's misspelling reads the same, so the author is warned.

use serde_json::Value;

use super::{
    CHANNEL_ORDERS, CROP_MODES, FRAMES, FitMode, PROVENANCES, REFERENCES, RotationEncoding,
};
use crate::apply::RESAMPLES;
use rlmesh_protocol::spec::Projection;

/// What to tell the author who wrote `word` in `field`, or `None` when this build knows the word
/// or the field takes no open vocabulary.
pub fn unknown_word(field: &str, word: &str) -> Option<String> {
    let known = match field {
        "encoding" => RotationEncoding::ALL.map(RotationEncoding::as_str).to_vec(),
        "frame" => FRAMES.to_vec(),
        "reference" => REFERENCES.to_vec(),
        "provenance" => PROVENANCES.to_vec(),
        "resample" => RESAMPLES.to_vec(),
        "fit" => FitMode::ALL.map(FitMode::as_str).to_vec(),
        "crop_mode" => CROP_MODES.to_vec(),
        "channel_order" => CHANNEL_ORDERS.to_vec(),
        "allow" => Projection::ALL.map(Projection::name).to_vec(),
        _ => return None,
    };
    (!known.contains(&word)).then(|| {
        format!(
            "unknown {field} {word:?}; this build knows {}",
            known.join(", ")
        )
    })
}

/// [`unknown_word`] over a declaration's JSON form, each word once.
pub fn unknown_words(declaration: &Value) -> Vec<String> {
    fn walk(field: &str, value: &Value, found: &mut Vec<String>) {
        match value {
            Value::Object(map) => map
                .iter()
                .filter(|(key, _)| !super::strict::is_reserved_ext(key))
                .for_each(|(key, value)| walk(key, value, found)),
            Value::Array(items) => items.iter().for_each(|item| walk(field, item, found)),
            Value::String(word) => {
                found.extend(unknown_word(field, word).filter(|text| !found.contains(text)));
            }
            _ => {}
        }
    }
    let mut found = Vec::new();
    walk("", declaration, &mut found);
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_unknown_word_is_named_once_beside_the_known_ones() {
        let words = unknown_words(&serde_json::json!({
            "input": {
                // A dict node may be named like a field.
                "frame": {"type": "state", "components": [
                    {"role": "proprio/eef_rot", "encoding": ["quat", "rot6d"], "frame": "tool"},
                    {"role": "proprio/eef_rot", "part": "left", "encoding": "quat"}]},
                "image": {"type": "image", "role": "image/primary", "resample": "linear", "fit": ["pad"],
                          "x-note": {"frame": "see the docs"}}},
            "output": {"components": [{"role": "action/gripper", "dim": 1, "reference": "last"}]},
            "allow": ["drop_action", "drop_state"]
        }));
        let subjects: Vec<_> = words.iter().map(|w| w.split(';').next().unwrap()).collect();
        assert_eq!(
            subjects,
            [
                "unknown allow \"drop_state\"",
                "unknown encoding \"quat\"",
                "unknown resample \"linear\"",
                "unknown reference \"last\"",
            ]
        );
        assert!(
            words[3].ends_with("this build knows current, target"),
            "{}",
            words[3]
        );
    }
}
