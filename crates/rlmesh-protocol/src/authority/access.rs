//! An attach above the device's cap is refused, never clamped. A device with no entry may do
//! nothing; `local` may do everything.

use alloc::collections::BTreeMap;

use crate::auth::LOCAL_DEVICE;
use crate::prelude::*;
use crate::wire::{CtlError, CtlStatus, ParticipantId, PriorityClass, Role};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verb {
    Arm,
    Disarm,
}

impl Verb {
    fn name(self) -> &'static str {
        match self {
            Self::Arm => "arm",
            Self::Disarm => "disarm",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceAccess {
    /// `None`: observer only.
    pub max_priority: Option<PriorityClass>,
    /// It may always attach as an observer.
    pub roles: Vec<Role>,
    /// Globs over `{robot}/{path}`: `*` one path segment, `**` any number.
    pub parts: Vec<String>,
    pub verbs: Vec<Verb>,
}

impl DeviceAccess {
    pub fn new(max_priority: Option<PriorityClass>) -> Self {
        let operator = max_priority.is_some_and(|p| p >= PriorityClass::Operator);
        Self {
            max_priority,
            roles: vec![Role::Embodiment, Role::Controller, Role::Observer],
            parts: vec!["**".into()],
            verbs: if operator {
                vec![Verb::Arm, Verb::Disarm]
            } else {
                Vec::new()
            },
        }
    }

    fn covers(&self, robot: &ParticipantId, path: &str) -> bool {
        self.parts
            .iter()
            .any(|glob| glob_match(glob, robot.as_str(), path))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Access {
    devices: BTreeMap<String, DeviceAccess>,
}

fn refused(message: String) -> CtlError {
    CtlError::new(CtlStatus::NotAuthorized, message)
}

fn role_name(role: Role) -> &'static str {
    match role {
        Role::Embodiment => "embodiment",
        Role::Controller => "controller",
        Role::Observer => "observer",
    }
}

impl Access {
    /// `local` has no entry.
    pub fn set(&mut self, device: impl Into<String>, access: DeviceAccess) {
        self.devices.insert(device.into(), access);
    }

    pub fn remove(&mut self, device: &str) {
        self.devices.remove(device);
    }

    pub fn get(&self, device: &str) -> Option<&DeviceAccess> {
        self.devices.get(device)
    }

    fn entry(&self, device: &str) -> Result<Option<&DeviceAccess>, CtlError> {
        if device == LOCAL_DEVICE {
            return Ok(None);
        }
        self.devices
            .get(device)
            .map(Some)
            .ok_or_else(|| refused(format!("device {device} has no entry on this host")))
    }

    /// `None`: observer only.
    pub fn max_priority(&self, device: &str) -> Option<PriorityClass> {
        match self.entry(device) {
            Ok(None) => Some(PriorityClass::Safety),
            // A non-local entry never reaches `safety`.
            Ok(Some(entry)) => entry.max_priority.map(|p| p.min(PriorityClass::Operator)),
            Err(_) => None,
        }
    }

    fn check_class(&self, device: &str, class: PriorityClass, what: &str) -> Result<(), CtlError> {
        let cap = self.max_priority(device);
        if cap.is_some_and(|cap| class <= cap) {
            return Ok(());
        }
        let hint = if class == PriorityClass::Safety {
            "; safety is reserved for the robot's own machine (local)".to_string()
        } else {
            format!(
                "; on the robot: rlmesh devices allow {device} --max {}",
                class
            )
        };
        Err(refused(format!(
            "{device} may {what} at {} at most (asked {}){hint}",
            cap.map_or("observer", PriorityClass::name),
            class
        )))
    }

    pub fn check_attach(
        &self,
        device: &str,
        roles: &[Role],
        priority: PriorityClass,
    ) -> Result<(), CtlError> {
        if let Some(entry) = self.entry(device)?
            && let Some(role) = roles
                .iter()
                .find(|r| **r != Role::Observer && !entry.roles.contains(r))
        {
            return Err(refused(format!(
                "{device} may not attach as {}: its entry allows {}",
                role_name(*role),
                entry
                    .roles
                    .iter()
                    .map(|r| role_name(*r))
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        if self.max_priority(device).is_none() {
            return if roles.iter().all(|r| *r == Role::Observer) {
                Ok(())
            } else {
                Err(refused(format!("{device} may attach only as an observer")))
            };
        }
        self.check_class(device, priority, "attach")
    }

    pub fn check_lease(
        &self,
        device: &str,
        robot: &ParticipantId,
        path: &str,
        class: PriorityClass,
    ) -> Result<(), CtlError> {
        let Some(entry) = self.entry(device)? else {
            return Ok(());
        };
        if !entry.covers(robot, path) {
            return Err(refused(format!(
                "{device} may not lease {robot}:{path} (its parts: {:?})",
                entry.parts
            )));
        }
        self.check_class(device, class, &format!("lease {robot}/{path}"))
    }

    /// `path` may end in `/_applied`.
    pub fn may_read(&self, device: &str, robot: &ParticipantId, path: &str) -> bool {
        let path = path.strip_suffix("/_applied").unwrap_or(path);
        match self.entry(device) {
            Ok(None) => true,
            Ok(Some(entry)) => entry.covers(robot, path),
            Err(_) => false,
        }
    }

    pub fn check_verb(&self, device: &str, verb: Verb) -> Result<(), CtlError> {
        match self.entry(device)? {
            Some(entry) if !entry.verbs.contains(&verb) => Err(refused(format!(
                "{device} may not {}; on the robot: rlmesh devices allow {device} --verbs {}",
                verb.name(),
                verb.name()
            ))),
            _ => Ok(()),
        }
    }
}

fn glob_match(glob: &str, robot: &str, path: &str) -> bool {
    fn go(glob: &[&str], name: &[&str]) -> bool {
        match glob.split_first() {
            None => name.is_empty(),
            Some((&"**", rest)) => (0..=name.len()).any(|skip| go(rest, &name[skip..])),
            Some((first, rest)) => name
                .split_first()
                .is_some_and(|(n, tail)| (*first == "*" || first == n) && go(rest, tail)),
        }
    }
    let glob: Vec<&str> = glob.split('/').collect();
    let name: Vec<&str> = core::iter::once(robot).chain(path.split('/')).collect();
    go(&glob, &name)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pid(id: &str) -> ParticipantId {
        ParticipantId::new(id).expect("id")
    }

    #[test]
    fn globs_attach_leases_reads_and_verbs_follow_the_entry() {
        let mut access = Access::default();
        access.set(
            "laptop",
            DeviceAccess {
                parts: vec!["ur10e/arm".into(), "ur10e/wrist/*".into()],
                verbs: Vec::new(),
                ..DeviceAccess::new(Some(PriorityClass::Model))
            },
        );
        access.set("eye", DeviceAccess::new(None));
        access.set("rogue", DeviceAccess::new(Some(PriorityClass::Safety)));
        let ur = pid("ur10e");
        let status = |r: Result<(), CtlError>| r.err().map(|e| e.status);
        let denied = Some(CtlStatus::NotAuthorized);

        for (device, robot, path, reads) in [
            ("laptop", "ur10e", "arm", true),
            ("laptop", "ur10e", "arm/_applied", true),
            ("laptop", "ur10e", "wrist/cam", true),
            ("laptop", "ur10e", "wrist/cam/depth", false),
            ("laptop", "ur10e", "base", false),
            ("laptop", "ur5", "arm", false),
            ("eye", "ur5", "a/b/c", true),
            ("local", "ur5", "anything", true),
            ("stranger", "ur10e", "arm", false),
        ] {
            assert_eq!(
                access.may_read(device, &pid(robot), path),
                reads,
                "{device} {robot}/{path}"
            );
        }
        let ctl = [Role::Controller];
        assert_eq!(
            status(access.check_attach("laptop", &ctl, PriorityClass::Model)),
            None
        );
        assert_eq!(
            status(access.check_attach("laptop", &ctl, PriorityClass::Operator)),
            denied
        );
        assert_eq!(
            status(access.check_attach("eye", &[Role::Observer], PriorityClass::Model)),
            None
        );
        assert_eq!(
            status(access.check_attach("eye", &ctl, PriorityClass::Scripted)),
            denied
        );
        assert_eq!(
            status(access.check_attach("rogue", &ctl, PriorityClass::Safety)),
            denied
        );
        assert_eq!(
            status(access.check_attach("local", &ctl, PriorityClass::Safety)),
            None
        );
        assert_eq!(
            status(access.check_attach("stranger", &ctl, PriorityClass::Scripted)),
            denied
        );
        assert_eq!(
            status(access.check_lease("laptop", &ur, "arm", PriorityClass::Model)),
            None
        );
        let err = access
            .check_lease("laptop", &ur, "base", PriorityClass::Model)
            .expect_err("outside its parts");
        assert!(err.message.contains("ur10e:base"), "{err}");
        assert_eq!(
            status(access.check_lease("laptop", &ur, "arm", PriorityClass::Operator)),
            denied
        );
        assert_eq!(status(access.check_verb("laptop", Verb::Arm)), denied);
        assert_eq!(status(access.check_verb("rogue", Verb::Disarm)), None);
        assert_eq!(status(access.check_verb("local", Verb::Arm)), None);
    }

    #[test]
    fn a_removed_device_may_do_nothing() {
        let mut access = Access::default();
        access.set("laptop", DeviceAccess::new(Some(PriorityClass::Operator)));
        assert!(access.may_read("laptop", &pid("ur10e"), "arm"));
        access.remove("laptop");
        assert_eq!(access.get("laptop"), None);
        assert!(!access.may_read("laptop", &pid("ur10e"), "arm"));
    }

    #[test]
    fn a_refusal_names_the_role_or_class_and_how_to_allow_it() {
        let mut access = Access::default();
        access.set(
            "laptop",
            DeviceAccess {
                roles: vec![Role::Embodiment, Role::Observer],
                ..DeviceAccess::new(Some(PriorityClass::Model))
            },
        );
        let message = |roles: &[Role], class| {
            access
                .check_attach("laptop", roles, class)
                .expect_err("refused")
                .message
        };
        assert_eq!(
            message(&[Role::Controller], PriorityClass::Model),
            "laptop may not attach as controller: its entry allows embodiment, observer"
        );
        assert_eq!(
            message(&[Role::Embodiment], PriorityClass::Operator),
            "laptop may attach at model at most (asked operator); \
             on the robot: rlmesh devices allow laptop --max operator"
        );
        assert_eq!(
            message(&[Role::Embodiment], PriorityClass::Safety),
            "laptop may attach at model at most (asked safety); \
             safety is reserved for the robot's own machine (local)"
        );
    }
}
