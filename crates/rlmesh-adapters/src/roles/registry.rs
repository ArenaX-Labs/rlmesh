//! A role names a raw quantity, sensed or commanded; what is computed from one is an encoding or a
//! transform. A role that repeats on a body carries a `part`, never a suffix. The strings are wire
//! format: a released one is never renamed.

use super::{body, core, manipulation};

pub const KINDS: [&str; 5] = ["image/", "proprio/", "text/", "action/", "command/"];

pub fn check_role(role: &str) -> Result<(), String> {
    let known = role
        .split_once('/')
        .is_none_or(|(kind, _)| kind == "x" || KINDS.contains(&format!("{kind}/").as_str()));
    if !known {
        return Err(format!(
            "role {role:?} carries a kind this core does not define; the kinds are {KINDS:?}. \
             Use one of them, or prefix a deliberately non-standard role with the x/ escape \
             (e.g. x/target_pos)"
        ));
    }
    Ok(())
}

/// A role without a kind is still accepted, as older specs declare such roles.
pub fn kindless_hint(role: &str) -> Option<String> {
    (!role.contains('/')).then(|| {
        format!(
            "{role:?} names no kind, so the closed-kind check never sees it: prefix it with \
             one of {KINDS:?}, or with the x/ escape if it is deliberately non-standard \
             (e.g. x/{role})"
        )
    })
}

/// Checked against the `dim` an author declares, never filled in for them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DimLaw {
    Fixed(u32),
    ByEncoding,
    Variable,
}

pub struct RoleDef {
    pub name: &'static str,
    pub dim: DimLaw,
    pub doc: &'static str,
}

const DOMAINS: &[&[RoleDef]] = &[core::ROLES, manipulation::ROLES, body::ROLES];

pub fn role_def(name: &str) -> Option<&'static RoleDef> {
    DOMAINS
        .iter()
        .copied()
        .flatten()
        .find(|role| role.name == name)
}

pub fn fixed_dim(name: &str) -> Option<u32> {
    match role_def(name)?.dim {
        DimLaw::Fixed(dim) => Some(dim),
        DimLaw::ByEncoding | DimLaw::Variable => None,
    }
}

pub fn is_known_role(name: &str) -> bool {
    role_def(name).is_some()
}

/// An `x/` role is outside the registry on purpose, and binds only to the identical string.
pub fn is_sanctioned_role(name: &str) -> bool {
    name.starts_with("x/") || is_known_role(name)
}

#[cfg(test)]
mod tests {
    use super::{DimLaw, KINDS, check_role, is_known_role, kindless_hint, role_def};

    #[test]
    fn check_role_enforces_the_closed_kinds() {
        assert_eq!(KINDS.len(), 5);
        for role in [
            "image/primary",
            "proprio/eef_pos",
            "text/instruction",
            "action/gripper",
            "command/base_vel",
            "x/anything",
            "bare",
        ] {
            assert!(check_role(role).is_ok(), "{role}");
        }
        let err = check_role("audio/mic").unwrap_err();
        assert!(err.contains("kind this core does not define"), "{err}");
        assert!(err.contains("e.g. x/target_pos"), "{err}");
        assert!(!err.contains("  "), "{err:?}");
    }

    #[test]
    fn kindless_roles_draw_a_hint_and_kinded_ones_do_not() {
        let hint = kindless_hint("bare").expect("a kind-less role is hinted");
        assert!(
            hint.contains("names no kind") && hint.contains("e.g. x/bare"),
            "{hint}"
        );
        assert!(!hint.contains("  "), "{hint:?}");
        for role in ["proprio/eef_pos", "x/anything", "audio/mic"] {
            assert!(kindless_hint(role).is_none(), "{role}");
        }
    }

    #[test]
    fn the_registry_holds_exactly_these_roles() {
        use DimLaw::{ByEncoding, Fixed, Variable};
        let expected = [
            ("image/primary", Variable),
            ("image/secondary", Variable),
            ("text/instruction", Variable),
            ("proprio/joint_pos", Variable),
            ("proprio/joint_vel", Variable),
            ("action/joint_pos", Variable),
            ("action/joint_vel", Variable),
            ("image/wrist", Variable),
            ("proprio/eef_pos", Fixed(3)),
            ("proprio/eef_rot", ByEncoding),
            ("proprio/gripper", Variable),
            ("proprio/eef_wrench", Fixed(6)),
            ("action/delta_eef_pos", Fixed(3)),
            ("action/delta_eef_rot", ByEncoding),
            ("action/gripper", Variable),
            ("action/eef_pos", Fixed(3)),
            ("action/eef_rot", ByEncoding),
            ("proprio/base_ang_vel", Fixed(3)),
            ("proprio/base_rot", ByEncoding),
            ("command/base_vel", Fixed(3)),
        ];
        let registered: Vec<_> = super::DOMAINS
            .iter()
            .copied()
            .flatten()
            .map(|role| (role.name, role.dim))
            .collect();
        assert_eq!(registered, expected);
        for (name, _) in expected {
            assert_eq!(role_def(name).map(|role| role.name), Some(name));
        }
        for name in [
            "action/joint_pos_2",
            "image/wrist_2",
            "image/front",
            "action/base_motion",
            "action/something_ad_hoc",
            "action/eef_wrench",
            "proprio/projected_gravity",
            "proprio/base_lin_vel",
        ] {
            assert!(!is_known_role(name), "{name}");
        }
    }

    #[test]
    fn every_role_carries_a_doc() {
        for role in super::DOMAINS.iter().copied().flatten() {
            assert!(!role.doc.is_empty(), "role {:?} has no doc", role.name);
        }
    }
}
