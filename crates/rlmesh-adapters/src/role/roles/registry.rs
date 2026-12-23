//! A role names a raw quantity, sensed or commanded; what is computed from one is an encoding or a
//! transform. A role that repeats on a body carries a `part`, never a suffix. The strings are wire
//! format: a released one is never renamed.

use super::{body, core, manipulation};
use crate::role::frames::{FrameLaw, ReferenceLaw};

pub const KINDS: [&str; 5] = ["image/", "proprio/", "text/", "action/", "command/"];

pub fn is_known_kind(role: &str) -> bool {
    match role.split_once('/') {
        Some((kind, _)) => kind == "x" || KINDS.contains(&format!("{kind}/").as_str()),
        None => true,
    }
}

pub fn check_role(role: &str) -> Result<(), String> {
    if !is_known_kind(role) {
        return Err(format!(
            "role {role:?} carries a kind this core does not define; the kinds are {KINDS:?}. \
             Use one of them, or prefix a deliberately non-standard role with the x/ escape \
             (e.g. x/target_pos)"
        ));
    }
    Ok(())
}

/// Still accepted, as older specs declare such roles.
pub fn is_kindless(role: &str) -> bool {
    !role.contains('/')
}

pub fn kindless_hint(role: &str) -> Option<String> {
    is_kindless(role).then(|| {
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
    pub frame: FrameLaw,
    pub reference: ReferenceLaw,
}

const DOMAINS: &[&[RoleDef]] = &[core::ROLES, manipulation::ROLES, body::ROLES];

pub fn role_def(name: &str) -> Option<&'static RoleDef> {
    DOMAINS
        .iter()
        .copied()
        .flatten()
        .find(|role| role.name == name)
}

pub fn is_known_role(name: &str) -> bool {
    role_def(name).is_some()
}

/// Deliberately outside the registry. Such a role binds only to the identical string.
pub fn is_escape_role(name: &str) -> bool {
    name.starts_with("x/")
}

pub fn is_sanctioned_role(name: &str) -> bool {
    is_escape_role(name) || is_known_role(name)
}

#[cfg(test)]
mod tests {
    use super::{DimLaw, KINDS, check_role, is_known_role, kindless_hint, role_def};

    const RAW_QUANTITIES: &[&str] = &[
        "image/primary",
        "image/secondary",
        "image/wrist",
        "text/instruction",
        "proprio/joint_pos",
        "proprio/joint_vel",
        "proprio/eef_pos",
        "proprio/eef_rot",
        "proprio/gripper",
        "proprio/eef_wrench",
        "action/joint_pos",
        "action/joint_vel",
        "action/delta_eef_pos",
        "action/delta_eef_rot",
        "action/gripper",
        "action/eef_pos",
        "action/eef_rot",
        "proprio/base_ang_vel",
        "proprio/base_rot",
        "command/base_vel",
    ];

    const DERIVED_EXCEPTIONS: &[(&str, &str)] = &[];

    #[test]
    fn every_registered_role_is_a_raw_quantity() {
        for role in super::DOMAINS.iter().copied().flatten() {
            let allowed = RAW_QUANTITIES.contains(&role.name)
                || DERIVED_EXCEPTIONS
                    .iter()
                    .any(|(name, _)| *name == role.name);
            assert!(
                allowed,
                "role {:?} is registered but not listed as a raw sensed or commanded \
                 quantity; a derived quantity is an encoding or a transform, not a role \
                 (see the registry docs)",
                role.name
            );
        }
        for (name, why) in DERIVED_EXCEPTIONS {
            assert!(is_known_role(name), "exception {name:?} is not registered");
            assert!(!why.is_empty(), "exception {name:?} gives no reason");
        }
    }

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
        use super::{FrameLaw, ReferenceLaw};
        use DimLaw::{ByEncoding, Fixed, Variable};
        use FrameLaw::{Framed, Frameless};
        use ReferenceLaw::{Referenced, Unreferenced};
        let expected = [
            ("image/primary", Variable, Frameless, Unreferenced),
            ("image/secondary", Variable, Frameless, Unreferenced),
            ("text/instruction", Variable, Frameless, Unreferenced),
            ("proprio/joint_pos", Variable, Frameless, Unreferenced),
            ("proprio/joint_vel", Variable, Frameless, Unreferenced),
            ("action/joint_pos", Variable, Frameless, Unreferenced),
            ("action/joint_vel", Variable, Frameless, Unreferenced),
            ("image/wrist", Variable, Frameless, Unreferenced),
            ("proprio/eef_pos", Fixed(3), Framed, Unreferenced),
            ("proprio/eef_rot", ByEncoding, Framed, Unreferenced),
            ("proprio/gripper", Variable, Frameless, Unreferenced),
            ("proprio/eef_wrench", Fixed(6), Framed, Unreferenced),
            ("action/delta_eef_pos", Fixed(3), Frameless, Referenced),
            ("action/delta_eef_rot", ByEncoding, Frameless, Referenced),
            ("action/gripper", Variable, Frameless, Unreferenced),
            ("action/eef_pos", Fixed(3), Framed, Unreferenced),
            ("action/eef_rot", ByEncoding, Framed, Unreferenced),
            ("proprio/base_ang_vel", Fixed(3), Framed, Unreferenced),
            ("proprio/base_rot", ByEncoding, Framed, Unreferenced),
            ("command/base_vel", Fixed(3), Framed, Unreferenced),
        ];
        let registered: Vec<_> = super::DOMAINS
            .iter()
            .copied()
            .flatten()
            .map(|role| (role.name, role.dim, role.frame, role.reference))
            .collect();
        assert_eq!(registered, expected);
        for (name, ..) in expected {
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
    fn no_role_is_both_framed_and_referenced() {
        use super::{FrameLaw, ReferenceLaw};
        for role in super::DOMAINS.iter().copied().flatten() {
            assert!(
                !(role.frame == FrameLaw::Framed && role.reference == ReferenceLaw::Referenced),
                "role {:?} claims both a frame and a reference",
                role.name
            );
        }
    }

    #[test]
    fn every_role_carries_a_doc() {
        for role in super::DOMAINS.iter().copied().flatten() {
            assert!(!role.doc.is_empty(), "role {:?} has no doc", role.name);
        }
    }

    #[test]
    fn no_duplicate_role_names_across_domains() {
        let mut names: Vec<&str> = super::DOMAINS
            .iter()
            .copied()
            .flatten()
            .map(|r| r.name)
            .collect();
        let total = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), total, "a role name is registered twice");
    }
}
