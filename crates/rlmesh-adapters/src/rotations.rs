use rlmesh_protocol::spec::rotation::{self, Rotation};

/// `axis_angle` to a quaternion does not go through the matrix, unlike in an adapter, so an angle
/// past pi comes back unchanged. A `matrix` is nine row-major values, used as given.
pub fn convert_rotation(values: &[f64], from: &str, to: &str) -> Result<Vec<f64>, String> {
    let parse = |name: &str| {
        Rotation::from_name(name).ok_or_else(|| {
            let known: Vec<&str> = Rotation::ALL.iter().map(|r| r.name()).collect();
            format!(
                "unknown rotation encoding {name:?}; expected one of {}",
                known.join(", ")
            )
        })
    };
    let (from, to) = (parse(from)?, parse(to)?);
    if !from.is_source() {
        return Err(format!("{from} discards yaw, so nothing converts from it"));
    }
    let width = from.width() as usize;
    if !values.len().is_multiple_of(width) {
        return Err(format!(
            "{} values are not a whole number of {from} rotations ({width} each)",
            values.len()
        ));
    }
    if from == Rotation::Matrix {
        let (matrices, _) = values.as_chunks::<9>();
        for (index, m) in matrices.iter().enumerate() {
            let rows = [[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]];
            if let Some(fault) = crate::spec::rotation_fault(&rows) {
                return Err(format!("matrix {index} {fault}"));
            }
        }
    }
    let mut out = Vec::with_capacity(values.len() / width * to.width() as usize);
    if from == Rotation::AxisAngle && to.is_quaternion() {
        rotation::axis_angle_to_quat(values, to, &mut out);
    } else {
        rotation::convert(values, from, to, &mut out);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::convert_rotation;

    #[test]
    fn it_converts_by_name_and_refuses_what_the_codec_cannot_read() {
        let quarter = core::f64::consts::FRAC_PI_2;
        let quat = convert_rotation(&[0.0, 0.0, quarter], "axis_angle", "quat_xyzw").unwrap();
        let half = core::f64::consts::FRAC_1_SQRT_2;
        assert!(
            quat.iter()
                .zip([0.0, 0.0, half, half])
                .all(|(a, b)| (a - b).abs() < 1e-12),
            "{quat:?}"
        );
        let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert_eq!(
            convert_rotation(&[identity, identity].concat(), "matrix", "matrix")
                .unwrap()
                .len(),
            18
        );
        let scaled = identity.map(|v| v * 2.0);
        let err = convert_rotation(&scaled, "matrix", "quat_xyzw").unwrap_err();
        assert!(err.contains("not orthonormal"), "{err}");
        let reflection = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let err = convert_rotation(&reflection, "matrix", "quat_xyzw").unwrap_err();
        assert!(err.contains("a reflection is not supported"), "{err}");
        assert!(convert_rotation(&[0.0; 3], "gravity_xyz", "matrix").is_err());
        assert!(convert_rotation(&[0.0; 3], "euler_zyx", "matrix").is_err());
        assert!(convert_rotation(&[0.0; 5], "quat_xyzw", "matrix").is_err());
    }
}
