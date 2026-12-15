use alloc::collections::VecDeque;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use rlmesh_protocol::auth::{self, Link};
use rlmesh_protocol::crypto::Rng;
use rlmesh_protocol::datagram;
use rlmesh_protocol::wire::codec;
use rlmesh_protocol::wire::version::{
    LINK_DATAGRAM, PROTOCOL_MINOR, VIEW_DEVICE, VIEW_DEVICE_LEAN, VIEW_DEVICE_SEALED,
};
use rlmesh_protocol::wire::{Command, CtlStatus, PriorityClass, Role};

use super::datagram::DatagramLink;
use super::{
    Action, CLASS_CONTROL, Fault, HOST_LOST_MS, LINK_LOST_MS, MAX_BACKOFF_MS, Phase, QUERY_MS,
    RETRY_MS, Robot, SUB_ECHO, SUB_ESTOP, SUB_KEYS, SUB_TICK, SUB_VIEW, SUB_VIEW_SEALED,
};

impl Robot {
    /// The next moment, on this board's clock, the robot has something to do without new
    /// input: actions or a `ctl` request waiting, a retry, a heartbeat, the host's silence
    /// running out, a query's deadline, or a part's next control tick (from when it was last
    /// ticked, by its control period).
    pub fn next_due(&self) -> Option<u64> {
        if !self.out.is_empty() || !self.started {
            return Some(0);
        }
        if self.pending.is_none() && self.link.is_some() && !self.queue.is_empty() {
            return Some(0);
        }
        let mut due: Option<u64> = None;
        let mut at = |t: u64| due = Some(due.map_or(t, |d| d.min(t)));
        match self.phase {
            Phase::Retry => at(self.retry_at),
            Phase::Running => {
                at(self.next_heartbeat);
                at(self.last_heard + u64::from(HOST_LOST_MS) * 1000);
            }
            _ => {}
        }
        if let Some(link) = self.datagram.as_ref().filter(|d| d.active) {
            at(link.next_probe);
        }
        for asked in self
            .waiting
            .iter()
            .chain(self.pending.as_ref().map(|p| &p.query))
        {
            at(asked.deadline);
        }
        for (i, last) in self.ticked.iter().enumerate() {
            if let (Some(last), Some(period), Some(Some(_))) =
                (last, self.tick_periods.get(i), self.edge_of.get(i))
            {
                at(last.saturating_add(*period));
            }
        }
        due
    }

    /// Runs the timers and returns what the transport should do next, in order.
    pub fn poll(&mut self, now_us: u64) -> Vec<Action> {
        self.run(now_us);
        core::mem::take(&mut self.out)
    }

    /// [`Self::poll`] into `out`, appended: neither list allocates once it has held as many
    /// actions before, and without room to take them all they wait for the next call.
    pub fn poll_into(&mut self, now_us: u64, out: &mut VecDeque<Action>) {
        self.run(now_us);
        if out.try_reserve(self.out.len()).is_ok() {
            out.extend(self.out.drain(..));
        }
    }

    fn run(&mut self, now_us: u64) {
        self.expire_queries(now_us);
        if !self.started {
            self.started = true;
            let me = &self.config.name;
            self.out.extend([
                Action::Subscribe {
                    class: CLASS_CONTROL,
                    sub: SUB_VIEW,
                    key: self.keys.host_view(me),
                },
                Action::Subscribe {
                    class: CLASS_CONTROL,
                    sub: SUB_VIEW_SEALED,
                    key: self.routes.sealed_view.clone(),
                },
                Action::Subscribe {
                    class: CLASS_CONTROL,
                    sub: SUB_TICK,
                    key: self.keys.host_tick(),
                },
                Action::Subscribe {
                    class: CLASS_CONTROL,
                    sub: SUB_ECHO,
                    key: self.keys.heartbeat_echo(me),
                },
                Action::Subscribe {
                    class: CLASS_CONTROL,
                    sub: SUB_KEYS,
                    key: self.keys.participant_keys(me),
                },
                Action::Subscribe {
                    class: CLASS_CONTROL,
                    sub: SUB_ESTOP,
                    key: self.keys.estops(),
                },
                Action::Token {
                    class: CLASS_CONTROL,
                    key: self.keys.participant(me),
                },
            ]);
            if self.phase != Phase::Retry {
                self.ask_host(now_us);
            }
        }
        match self.phase {
            Phase::Retry if now_us >= self.retry_at => self.ask_host(now_us),
            Phase::Running if now_us >= self.last_heard + u64::from(HOST_LOST_MS) * 1000 => {
                self.fail(Fault::HostLost, now_us);
            }
            Phase::Running if now_us >= self.next_heartbeat => {
                self.heartbeat(now_us);
            }
            _ => {}
        }
        if self.phase == Phase::Running {
            self.tend_datagram(now_us);
        }
        self.next_ctl(now_us);
    }

    #[inline(never)]
    pub(super) fn handshake_reply(&mut self, payload: &[u8], now_us: u64) {
        let msg2 = match codec::decode_handshake_reply(payload) {
            Ok(Ok(msg2)) => msg2,
            Ok(Err(refusal)) => {
                self.last_heard = now_us;
                self.waiting = None;
                return self.fail(Fault::Refused(refusal.status, refusal.message), now_us);
            }
            Err(_) => return,
        };
        self.last_heard = now_us;
        self.waiting = None;
        let Some(initiator) = self.initiator.take() else {
            return self.fail(Fault::Internal, now_us);
        };
        let Ok(attached) = auth::finish(initiator, &msg2) else {
            return self.fail(Fault::Handshake, now_us);
        };
        if let Some(why) = rlmesh_protocol::wire::version::host_revision_mismatch(
            "the host",
            attached.accept.wire_revision,
        ) {
            return self.fail(Fault::Refused(CtlStatus::Incompatible, why), now_us);
        }
        self.generation = attached.accept.generation;
        self.datagram = attached
            .accept
            .datagram
            .filter(|offer| self.datagram_wanted && offer.version == datagram::VERSION)
            .map(|offer| {
                DatagramLink::offered(offer.port, self.keys.datagram_probe(&self.config.name))
            });
        self.link = Some(Link::new(self.config.name.clone(), attached));
        self.checker_due = true;
        self.sealed_seen = false;
        self.phase = Phase::Attach;
        self.queue
            .retain(|c| !matches!(c, Command::Estop { .. } | Command::Clear));
        self.queue.push_front(Command::Attach {
            name: self.config.name.as_str().to_string(),
            roles: alloc::vec![Role::Embodiment],
            priority: PriorityClass::Scripted,
            protocol_minor: PROTOCOL_MINOR,
            supports: [
                Some(VIEW_DEVICE),
                Some(VIEW_DEVICE_SEALED),
                Some(VIEW_DEVICE_LEAN),
                self.datagram.as_ref().map(|_| LINK_DATAGRAM),
            ]
            .into_iter()
            .flatten()
            .map(String::from)
            .collect(),
            requires: Vec::new(),
            workflow_edition: String::new(),
            estop: self.estop.clone(),
        });
        self.next_ctl(now_us);
    }

    fn ask_host(&mut self, now_us: u64) {
        self.phase = Phase::Host;
        let asked = self.ask(self.keys.host_state(), None, QUERY_MS, now_us);
        self.waiting = Some(asked);
    }

    #[inline(never)]
    pub(super) fn start(&mut self, host_instance: u64, rng: &mut dyn Rng, now_us: u64) {
        let session = self.config.session.to_string();
        let started = self.config.credential.start(
            rng,
            self.config.tenant.as_str(),
            &session,
            host_instance,
            &self.config.name,
        );
        let Ok((initiator, hello)) = started else {
            return self.fail(Fault::Internal, now_us);
        };
        self.initiator = Some(initiator);
        self.phase = Phase::Handshake;
        let payload = codec::encode_handshake_request(&hello);
        let asked = self.ask(self.keys.handshake(), Some(payload), QUERY_MS, now_us);
        self.waiting = Some(asked);
    }

    pub(super) fn fail(&mut self, fault: Fault, now_us: u64) {
        if matches!(fault, Fault::NoReply | Fault::HostLost)
            && now_us.saturating_sub(self.last_heard) >= u64::from(LINK_LOST_MS) * 1000
        {
            self.out.push(Action::Reconnect);
        }
        let unreachable = matches!(fault, Fault::NoReply | Fault::Handshake)
            && matches!(self.phase, Phase::Host | Phase::Handshake);
        let refused = matches!(fault, Fault::Refused(..));
        self.fault = Some(fault);
        self.restart();
        self.phase = Phase::Retry;
        let mut pause = RETRY_MS;
        if refused {
            pause = self.refused_ms;
            self.refused_ms = (self.refused_ms * 2).min(MAX_BACKOFF_MS);
        } else if matches!(self.fault, Some(Fault::Internal | Fault::HostLost)) {
            pause = self.backoff_ms;
            self.backoff_ms = (self.backoff_ms * 2).min(MAX_BACKOFF_MS);
        }
        if unreachable && self.config.homes.len() > 1 {
            self.home_at = (self.home_at + 1) % self.config.homes.len();
            pause = 0;
            if self.home_at == 0 {
                pause = self.backoff_ms;
                self.backoff_ms = (self.backoff_ms * 2).min(MAX_BACKOFF_MS);
            }
            self.retarget_home();
            self.phase = Phase::Retry;
        } else if unreachable {
            pause = self.backoff_ms;
            self.backoff_ms = (self.backoff_ms * 2).min(MAX_BACKOFF_MS);
        }
        self.retry_at = now_us + u64::from(pause) * 1000;
    }

    fn retarget_home(&mut self) {
        let home = self.config.homes[self.home_at % self.config.homes.len()].clone();
        if home != self.target {
            self.target = home;
            self.restart();
            self.phase = Phase::Retry;
        }
    }

    pub(super) fn reached_home(&mut self) {
        self.backoff_ms = RETRY_MS;
    }

    fn reset_session(&mut self) {
        if self.datagram.take().is_some_and(|d| d.open) {
            self.out.push(Action::DatagramClose);
        }
        self.path_time.at = None;
        self.sealed_seen = false;
        self.waiting = None;
        self.initiator = None;
        self.link = None;
        self.pending = None;
        self.queue.clear();
        self.hint = None;
        self.parts.clear();
        self.samples.clear();
        self.applied_streams.clear();
        self.command_keys.clear();
        self.retire_edges();
        self.edges.clear();
        self.edge_of = alloc::vec![None; self.paths.len()];
        self.spare = self.view.take().or_else(|| self.spare.take());
    }

    fn restart(&mut self) {
        self.reset_session();
        self.out.push(Action::Reset);
        self.subscribed = alloc::vec![false; self.paths.len()];
        self.seqs.clear();
        self.started = false;
        self.phase = Phase::Host;
    }
}
