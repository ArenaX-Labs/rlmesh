//! The controller runtime: a bound controller's inputs, leases, chunks and run
//! loop. Language bindings wrap it; users write
//! `predict` and nothing else.
//!
//! - [`Controller::bind`] waits for the robot's parts, binds the controller (refuse-and-explain),
//!   declares the binding and opens its inputs ([`Inputs`]).
//! - **Leases.** A background keeper holds the binding's leases while they are wanted, as one
//!   [`LeaseGroup`]: it requests them, re-requests them after a lapse, a disarm or a re-arm (each
//!   with a fresh token), and declares a chunk sender per granted lease.
//! - **Parked.** When a higher class takes one of its parts (an operator jumping in), the
//!   controller stops commanding all of them and gives the others back, so they go to their safe
//!   behaviour: a policy trained to move an arm and its gripper together never keeps the gripper
//!   while a person holds the arm. It does not ask again when that holder lets go, detaches or is
//!   lost, until [`Controller::resume`] or [`Controller::acquire`], so a robot never starts
//!   moving because someone else released it. A run reports the part once
//!   ([`RunEvent::Parked`]) and skips its starts as `parked`. [`Resume::Auto`] asks again as soon
//!   as the part is free. Either way the parts come back all together or not at all.
//! - **Hand-back.** The holder that took it may give it back explicitly
//!   ([`Controller::release_to`]); the parts that release names (with their command group) are
//!   resumed as by [`Controller::resume`] and reported as [`RunEvent::HandedBack`].
//! - [`Controller::send`] packs `predict`'s output per action entry and sends one timed chunk per
//!   commanded part: `t0` at the snapshot (or at send, `t0: "send"`), the binding's action grid,
//!   `valid_until = t0 + min(chunk × dt, ttl)`, `replace_from = t0` and the snapshot's
//!   `based_on`.
//! - [`Controller::run`] runs the controller loop: the first start as soon as its inputs are
//!   complete and its leases held, then starts on the replan grid, one inference in flight,
//!   skipped starts with their reasons (and one warning naming what it waits for when none comes
//!   for a few seconds), leases requested only once a first snapshot of the required inputs is
//!   complete, window gaps recovered from the host's history store, and
//!   reporting through [`StartSchedule`]. On the wall clock the grid is phased just after one
//!   sampled input's publication ([`PhaseAlign`]). If `predict` fails, the controller stops
//!   sending and releases its leases; the edge holds, then goes safe. If its robot or the host
//!   is lost, the run stops with [`RunError::Lost`]. A run on a session that is not armed waits
//!   for it ([`RunEvent::WaitingToArm`], [`Controller::waiting`]).
//! - **Shadow runs** ([`RunMode::Shadow`]) never ask for a lease and never send, whatever the
//!   robot's state. `predict` runs and its actions are packed, so a failing model or a refused
//!   action ends the run as it would while commanding, and [`Predictor::step`] sees them.
//! - **Rebinding.** When a robot the binding uses comes back, restarts, redeclares its parts or
//!   appears, the controller binds the controller again against the current parts and reopens the
//!   inputs. A gone publisher reports [`RunEvent::InputLost`] once and its skipped starts count
//!   as `publisher_gone`; its return reports [`RunEvent::Rebound`]. If a part comes back as
//!   something the controller cannot bind to, the run stops with [`RunError::Rebind`]. It also
//!   stops with that error when the host keeps refusing to let it bind again, or binding again
//!   keeps failing for a reason a retry could get past, for longer than
//!   [`ControllerConfig::bind_timeout`].
//!
//! [`Controller::run`] and [`Controller::send`] block: call them from a plain thread, not from
//! inside the async runtime.

mod bind;
mod config;
mod leases;
mod parking;
mod rebind;
mod run;
mod send;
mod status;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::spec::Binding;
use crate::wire::HostHealth;
use tokio_util::sync::CancellationToken;

#[cfg(doc)]
use crate::cache::Inputs;
use crate::cache::{Observation, ObserveError};
use crate::error::SessionError;
#[cfg(doc)]
use crate::lease::LeaseGroup;
use crate::participant::Participant;
#[cfg(doc)]
use crate::schedule::PhaseAlign;
use crate::schedule::{RunEvent, StartSchedule};

pub use self::bind::ControllerError;
pub(crate) use self::bind::serves_lockstep;
pub use self::config::{ControllerConfig, Resume, RunConfig, RunMode};
pub use self::parking::{HandBack, Parked};
pub use self::run::{Predictor, RunError, Step, StepAction, sleep_until};
pub use self::send::{SendError, Sent};

use self::leases::Leases;
use self::rebind::Rebinder;

/// A bound controller: see the module docs.
pub struct Controller {
    participant: Arc<Participant>,
    rebinder: Arc<Rebinder>,
    leases: Arc<Leases>,
    schedule: Arc<Mutex<StartSchedule>>,
    events: Arc<Mutex<VecDeque<RunEvent>>>,
    runtime: tokio::runtime::Handle,
    wait_timeout: Duration,
    stop: AtomicBool,
    waited: Mutex<Option<String>>,
    phase_offset_ns: AtomicI64,
    runs: AtomicU64,
    cancel: CancellationToken,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl Controller {
    /// The binding table in force (it changes when the controller binds
    /// again).
    pub fn binding(&self) -> Arc<Binding> {
        self.rebinder.bound().binding.clone()
    }

    /// The participant.
    pub fn participant(&self) -> &Arc<Participant> {
        &self.participant
    }

    /// Sets how long [`Self::acquire`] and [`Self::release_to`] wait from now
    /// on (bound, it is the bind timeout): a bind given a timeout of its own
    /// leaves the later waits on the caller's usual one.
    pub fn set_wait_timeout(&mut self, timeout: Duration) {
        self.wait_timeout = timeout;
    }

    /// The session's live link health ([`Participant::health`]).
    pub async fn health(&self, timeout: Duration) -> Result<Arc<HostHealth>, SessionError> {
        self.participant.health(timeout).await
    }

    /// A controller start now: the snapshot (session time), each input through
    /// its plan, and the session time it was taken at.
    pub fn observe(&self) -> Result<(Observation, i64), ObserveError> {
        let now = self.participant.session_now_ns();
        self.rebinder.bound().inputs.observe(now).map(|o| (o, now))
    }
}

impl Drop for Controller {
    fn drop(&mut self) {
        self.participant.set_run_source(None);
        self.cancel.cancel();
    }
}
