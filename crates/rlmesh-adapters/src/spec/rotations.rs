use rlmesh_protocol::spec::rotation::Rotation;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RotationEncoding {
    QuatXyzw,
    QuatWxyz,
    AxisAngle,
    /// The matrix's first two columns, one after the other: `[m00, m10, m20, m01, m11, m21]` (Zhou
    /// et al. 2019).
    Rot6d,
    #[serde(rename = "rot6d_rowmajor")]
    Rot6dRowMajor,
    /// Extrinsic roll, pitch, yaw: `R = Rz(yaw) * Ry(pitch) * Rx(roll)`, scipy's lowercase `'xyz'`.
    EulerXyz,
    /// The direction of gravity in the body frame, `R_world_from_base^T * (0, 0, -1)`. It has no
    /// yaw, so any encoding converts into it and none out of it.
    GravityXyz,
}

impl RotationEncoding {
    pub const ALL: [Self; 7] = [
        Self::QuatXyzw,
        Self::QuatWxyz,
        Self::AxisAngle,
        Self::Rot6d,
        Self::Rot6dRowMajor,
        Self::EulerXyz,
        Self::GravityXyz,
    ];

    pub const fn dims(self) -> u32 {
        match self {
            Self::QuatXyzw | Self::QuatWxyz => 4,
            Self::AxisAngle | Self::EulerXyz | Self::GravityXyz => 3,
            Self::Rot6d | Self::Rot6dRowMajor => 6,
        }
    }

    pub const fn is_sink(self) -> bool {
        matches!(self, Self::GravityXyz)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::QuatXyzw => "quat_xyzw",
            Self::QuatWxyz => "quat_wxyz",
            Self::AxisAngle => "axis_angle",
            Self::Rot6d => "rot6d",
            Self::Rot6dRowMajor => "rot6d_rowmajor",
            Self::EulerXyz => "euler_xyz",
            Self::GravityXyz => "gravity_xyz",
        }
    }
}

impl From<RotationEncoding> for Rotation {
    fn from(encoding: RotationEncoding) -> Self {
        match encoding {
            RotationEncoding::QuatXyzw => Rotation::QuatXyzw,
            RotationEncoding::QuatWxyz => Rotation::QuatWxyz,
            RotationEncoding::AxisAngle => Rotation::AxisAngle,
            RotationEncoding::Rot6d => Rotation::Rot6d,
            RotationEncoding::Rot6dRowMajor => Rotation::Rot6dRowMajor,
            RotationEncoding::EulerXyz => Rotation::EulerXyz,
            RotationEncoding::GravityXyz => Rotation::GravityXyz,
        }
    }
}

impl crate::spec::accept_set::WireVocab for RotationEncoding {
    fn from_wire(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|encoding| encoding.as_str() == name)
    }

    fn as_wire(self) -> &'static str {
        self.as_str()
    }
}

#[cfg(test)]
mod tests {
    use super::RotationEncoding;

    #[test]
    fn known_vocab_roundtrips_and_serde_matches_as_str() {
        for encoding in RotationEncoding::ALL {
            let json = serde_json::to_string(&encoding).expect("serialize");
            assert_eq!(json.trim_matches('"'), encoding.as_str());
            let back: RotationEncoding = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(back, encoding);
        }
    }

    #[test]
    fn unknown_encoding_is_rejected() {
        assert!(serde_json::from_str::<RotationEncoding>("\"rot10d\"").is_err());
    }

    #[test]
    fn gravity_is_the_only_sink_and_is_three_wide() {
        assert_eq!(RotationEncoding::GravityXyz.dims(), 3);
        let sinks: Vec<_> = RotationEncoding::ALL
            .into_iter()
            .filter(|encoding| encoding.is_sink())
            .collect();
        assert_eq!(sinks, vec![RotationEncoding::GravityXyz]);
    }
}
