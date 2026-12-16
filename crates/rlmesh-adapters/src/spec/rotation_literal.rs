use serde::{Deserialize, Serialize};

use rlmesh_protocol::spec::rotation::{self, Matrix};

use crate::spec::RotationEncoding;

const ORTHONORMAL_TOL: f64 = 1e-4;

/// A fixed rotation authored on a model state part's `post_rotate`.
///
/// Applied as `R_out = R_in @ R(post_rotate)` after the env's rotation is decoded and before it
/// is re-encoded. The value must be a rotation: it is validated orthonormal (`|det - 1| <= 1e-4`)
/// at deserialization, not re-orthonormalized.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RotationLiteralWire")]
pub struct RotationLiteral {
    pub encoding: RotationEncoding,
    pub value: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RotationLiteralWire {
    encoding: RotationEncoding,
    value: Vec<f64>,
}

/// Why `matrix` is not a rotation, within `|M^T M - I|` and `|det - 1|` of 1e-4 per entry, or
/// `None` when it is one. The text continues a sentence naming the value.
pub(crate) fn rotation_fault(matrix: &Matrix) -> Option<String> {
    let entry = |row: usize, col: usize| matrix[row][col];
    for left in 0..3 {
        for right in 0..3 {
            let dot: f64 = (0..3).map(|row| entry(row, left) * entry(row, right)).sum();
            let want = if left == right { 1.0 } else { 0.0 };
            if (dot - want).abs() > ORTHONORMAL_TOL {
                return Some("is not a rotation (its columns are not orthonormal)".to_owned());
            }
        }
    }
    let det = entry(0, 0) * (entry(1, 1) * entry(2, 2) - entry(1, 2) * entry(2, 1))
        - entry(0, 1) * (entry(1, 0) * entry(2, 2) - entry(1, 2) * entry(2, 0))
        + entry(0, 2) * (entry(1, 0) * entry(2, 1) - entry(1, 1) * entry(2, 0));
    if (det - 1.0).abs() > ORTHONORMAL_TOL {
        return Some(format!(
            "has determinant {det} (a rotation has 1; a reflection is not supported)"
        ));
    }
    None
}

fn from_columns(c0: [f64; 3], c1: [f64; 3]) -> Matrix {
    let c2 = [
        c0[1] * c1[2] - c0[2] * c1[1],
        c0[2] * c1[0] - c0[0] * c1[2],
        c0[0] * c1[1] - c0[1] * c1[0],
    ];
    [
        [c0[0], c1[0], c2[0]],
        [c0[1], c1[1], c2[1]],
        [c0[2], c1[2], c2[2]],
    ]
}

impl RotationLiteral {
    /// The 3x3 rotation this literal denotes.
    pub(crate) fn matrix(&self) -> Matrix {
        let value = &self.value;
        match self.encoding {
            RotationEncoding::Rot6d => from_columns(
                [value[0], value[1], value[2]],
                [value[3], value[4], value[5]],
            ),
            RotationEncoding::Rot6dRowMajor => from_columns(
                [value[0], value[2], value[4]],
                [value[1], value[3], value[5]],
            ),
            other => rotation::to_matrix(value, other.into()),
        }
    }
}

impl TryFrom<RotationLiteralWire> for RotationLiteral {
    type Error = String;

    fn try_from(wire: RotationLiteralWire) -> Result<Self, Self::Error> {
        if wire.encoding.is_sink() {
            return Err(format!(
                "post_rotate: encoding {:?} is a direction, not a rotation; only a rotation \
                 encoding converts into it, and none out of it",
                wire.encoding.as_str()
            ));
        }
        let expected = wire.encoding.dims() as usize;
        if wire.value.len() != expected {
            return Err(format!(
                "post_rotate: encoding {:?} needs {expected} values, got {}",
                wire.encoding.as_str(),
                wire.value.len()
            ));
        }
        if let Some(bad) = wire.value.iter().find(|value| !value.is_finite()) {
            return Err(format!("post_rotate: value {bad} must be finite"));
        }
        let literal = RotationLiteral {
            encoding: wire.encoding,
            value: wire.value,
        };
        if let Some(fault) = rotation_fault(&literal.matrix()) {
            return Err(format!(
                "post_rotate: {:?} value {:?} {fault}",
                literal.encoding.as_str(),
                literal.value
            ));
        }
        Ok(literal)
    }
}

#[cfg(test)]
mod tests {
    use super::RotationLiteral;

    #[test]
    fn accepts_a_rot6d_quarter_turn_and_round_trips() {
        let literal: RotationLiteral = serde_json::from_str(
            r#"{"encoding": "rot6d", "value": [0.0, -1.0, 0.0, 1.0, 0.0, 0.0]}"#,
        )
        .expect("parse");
        let matrix = literal.matrix();
        assert_eq!(matrix[0], [0.0, 1.0, 0.0]);
        assert_eq!(matrix[1], [-1.0, 0.0, 0.0]);
        assert_eq!(matrix[2], [0.0, 0.0, 1.0]);
        let json = serde_json::to_string(&literal).expect("serialize");
        assert_eq!(
            json,
            r#"{"encoding":"rot6d","value":[0.0,-1.0,0.0,1.0,0.0,0.0]}"#
        );
    }

    #[test]
    fn a_rot6d_literal_denotes_the_rotation_its_two_columns_span() {
        use rlmesh_protocol::spec::rotation::{Rotation, to_matrix};
        let want = to_matrix(&[0.2, -0.4, 0.3, 0.8], Rotation::QuatXyzw);
        let column = |col: usize| [want[0][col], want[1][col], want[2][col]];
        let (c0, c1) = (column(0), column(1));
        for (encoding, value) in [
            ("rot6d", [c0[0], c0[1], c0[2], c1[0], c1[1], c1[2]]),
            ("rot6d_rowmajor", [c0[0], c1[0], c0[1], c1[1], c0[2], c1[2]]),
        ] {
            let literal: RotationLiteral =
                serde_json::from_value(serde_json::json!({"encoding": encoding, "value": value}))
                    .expect(encoding);
            let got = literal.matrix();
            for (row, want_row) in want.iter().enumerate() {
                for (col, want_entry) in want_row.iter().enumerate() {
                    assert!(
                        (got[row][col] - want_entry).abs() < 1e-12,
                        "{encoding}: {got:?} vs {want:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_a_non_orthonormal_basis() {
        let err = serde_json::from_str::<RotationLiteral>(
            r#"{"encoding": "rot6d", "value": [1.0, 0.0, 0.0, 0.5, 1.0, 0.0]}"#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("orthonormal"), "got: {err}");
    }

    #[test]
    fn rejects_the_gravity_sink() {
        let err = serde_json::from_str::<RotationLiteral>(
            r#"{"encoding": "gravity_xyz", "value": [0.0, 0.0, -1.0]}"#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("not a rotation"), "got: {err}");
    }

    #[test]
    fn rejects_a_wrong_width_value() {
        let err = serde_json::from_str::<RotationLiteral>(
            r#"{"encoding": "rot6d", "value": [1.0, 0.0, 0.0]}"#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("needs 6 values"), "got: {err}");
    }
}
