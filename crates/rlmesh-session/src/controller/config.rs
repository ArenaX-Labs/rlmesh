use std::time::Duration;

#[cfg(doc)]
use super::Controller;

/// How a controller runs.
#[derive(Clone, Debug)]
pub struct ControllerConfig {
    /// The lease ttl (`None`: the session's lease grace).
    pub lease_ttl: Option<Duration>,
    /// How long [`Controller::bind`] waits for the robot's parts
    /// ([`Duration::MAX`]: for as long as it takes), and (until
    /// [`Controller::set_wait_timeout`]) [`Controller::acquire`] for the
    /// clocks to be mapped and [`Controller::release_to`] for the hand-back.
    /// A run whose binding again keeps failing for this long ends with
    /// [`RunError::Rebind`](super::RunError::Rebind).
    pub bind_timeout: Duration,
    /// How often a wanted lease is re-requested while it is refused (it is
    /// also re-requested on every authority change).
    pub lease_retry: Duration,
    /// An inference running this long is reported.
    pub pending_after: Duration,
    /// The robot's parts as the caller settled what its values mean by (`None`: it did not). A
    /// part the controller uses that differs from these in anything (its joint names or their
    /// order, its frame, its limits) is refused at [`Controller::bind`], gets no command after
    /// it, and ends the run, even if the controller still binds to it.
    pub fixed_parts: Option<Vec<crate::wire::PartSpec>>,
}

impl Default for ControllerConfig {
    fn default() -> Self {
        Self {
            lease_ttl: None,
            bind_timeout: Duration::from_secs(10),
            lease_retry: Duration::from_millis(250),
            pending_after: Duration::from_secs(2),
            fixed_parts: None,
        }
    }
}

/// Whether [`Controller::run`] commands its robot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RunMode {
    /// It takes the leases and sends its actions. A start with no lease held (the session not
    /// armed, preempted, its robot held) is skipped (`no_lease`): `predict` runs only while the
    /// controller can command.
    #[default]
    Command,
    /// It never asks for a lease and never sends a command, whatever the robot's state:
    /// `predict` runs, and its actions are packed and checked as for sending, then dropped.
    Shadow,
}

impl RunMode {
    /// Every mode.
    pub const ALL: [Self; 2] = [Self::Command, Self::Shadow];

    /// The mode's name: `command` or `shadow`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Command => "command",
            Self::Shadow => "shadow",
        }
    }

    /// The mode called `name`.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.name() == name)
    }
}

impl std::fmt::Display for RunMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// What [`Controller::run`] does once a higher class took a part from it, which stops it
/// commanding every part, and let go.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Resume {
    /// It stays parked: it asks for no part again until the part is handed back or
    /// [`Controller::resume`].
    #[default]
    Manual,
    /// It asks for its parts again as soon as they are all free, as after any other loss (an
    /// unattended demo).
    Auto,
}

impl Resume {
    /// Every setting.
    pub const ALL: [Self; 2] = [Self::Manual, Self::Auto];

    /// The setting's name: `manual` or `auto`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::Auto => "auto",
        }
    }

    /// The setting called `name`.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|resume| resume.name() == name)
    }
}

impl std::fmt::Display for Resume {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// How one [`Controller::run`] runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunConfig {
    /// How long it runs (`None`: until [`Controller::stop`] or a failure).
    pub duration: Option<Duration>,
    /// Whether it commands the robot.
    pub mode: RunMode,
    /// What a part a higher class took does once it is free.
    pub resume: Resume,
    /// When the run ends (its duration, a stop, or an error its
    /// [`Predictor::ended`](super::Predictor::ended) says ended it), each part its leases took
    /// from a lower class goes back to the controller it took it from, and the others are
    /// released. A run that fails releases them plainly, so that controller
    /// stays parked: a robot never moves again because the run that held it broke.
    pub hand_back: bool,
    /// The run never waits behind another holder: it ends when, before its first start, someone
    /// of its class or a higher one holds one of its parts, and when someone of its class does
    /// later. A part a higher class took while the run held none is as good as taken from it.
    pub refuse_held: bool,
}

impl RunConfig {
    /// Runs for `duration`.
    #[must_use]
    pub fn duration(mut self, duration: Duration) -> Self {
        self.duration = Some(duration);
        self
    }

    /// Runs in `mode`.
    #[must_use]
    pub fn mode(mut self, mode: RunMode) -> Self {
        self.mode = mode;
        self
    }

    /// Takes a part a higher class took back as `resume` says.
    #[must_use]
    pub fn resume(mut self, resume: Resume) -> Self {
        self.resume = resume;
        self
    }

    /// Hands the parts it took from a lower class back when it ends.
    #[must_use]
    pub fn hand_back(mut self, hand_back: bool) -> Self {
        self.hand_back = hand_back;
        self
    }

    /// Ends the run rather than wait behind another holder.
    #[must_use]
    pub fn refuse_held(mut self, refuse_held: bool) -> Self {
        self.refuse_held = refuse_held;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_mode_is_found_by_its_own_name_only() {
        let names: Vec<String> = RunMode::ALL.iter().map(ToString::to_string).collect();
        assert_eq!(names, ["command", "shadow"]);
        for mode in RunMode::ALL {
            assert_eq!(RunMode::from_name(mode.name()), Some(mode));
        }
        assert_eq!(RunMode::from_name("dry"), None);
    }

    #[test]
    fn a_resume_setting_is_found_by_its_own_name_only() {
        let names: Vec<String> = Resume::ALL.iter().map(ToString::to_string).collect();
        assert_eq!(names, ["manual", "auto"]);
        for resume in Resume::ALL {
            assert_eq!(Resume::from_name(resume.name()), Some(resume));
        }
        assert_eq!(Resume::from_name("later"), None);
    }

    #[test]
    fn a_run_config_builder_sets_only_its_own_field() {
        let config = RunConfig::default()
            .duration(Duration::from_secs(3))
            .mode(RunMode::Shadow)
            .resume(Resume::Auto)
            .hand_back(true)
            .refuse_held(true);
        assert_eq!(
            config,
            RunConfig {
                duration: Some(Duration::from_secs(3)),
                mode: RunMode::Shadow,
                resume: Resume::Auto,
                hand_back: true,
                refuse_held: true,
            }
        );
    }
}
