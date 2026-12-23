use alloc::string::String;
use alloc::vec::Vec;

use rlmesh_protocol::auth::keyring::KeyError;
use rlmesh_protocol::auth::{LinkError, ReplyOutcome};
use rlmesh_protocol::crypto::{Rng, signed};
use rlmesh_protocol::wire::version::SPEC_VERSION;
use rlmesh_protocol::wire::{Command, CtlStatus, Epoch, Mode};

use super::{
    Action, CLASS_CONTROL, CTL_QUEUE_MAX, CTL_TRIES, Dropped, Fault, GET_KEYS_MS, MAX_RECEIVED,
    Phase, QUERY_MARGIN_MS, QUERY_MS, RETRY_MS, Received, Robot, copied, ns,
};

#[derive(Debug, Clone, Copy)]
pub(super) struct Asked {
    id: u32,
    timeout_ms: u32,
    pub(super) deadline: u64,
}

impl Asked {
    fn new(id: u32, timeout_ms: u32, now_us: u64) -> Self {
        let wait = u64::from(timeout_ms) + u64::from(QUERY_MARGIN_MS);
        Self {
            id,
            timeout_ms,
            deadline: now_us + wait * 1000,
        }
    }
}

pub(super) struct Pending {
    pub(super) query: Asked,
    request: u64,
    command: Command,
    tries: u8,
}

fn is_stop(command: &Command) -> bool {
    matches!(
        command,
        Command::EnterSafe { .. } | Command::Estop { .. } | Command::Clear
    )
}

impl Robot {
    /// A reply to query `id`.
    pub fn reply(&mut self, id: u32, payload: &[u8], now_us: u64, rng: &mut dyn Rng) {
        if payload.len() > MAX_RECEIVED {
            return self.drop(Received::Reply, Dropped::TooLarge);
        }
        if !crate::heap::room() {
            return self.drop(Received::Reply, Dropped::NoMemory);
        }
        if self.pending.as_ref().is_some_and(|p| p.query.id == id) {
            return self.ctl_reply(payload, now_us);
        }
        if self.waiting.is_none_or(|w| w.id != id) {
            return;
        }
        match self.phase {
            Phase::Host => {
                let Ok(peeked) = signed::peek(payload) else {
                    return;
                };
                self.last_heard = now_us;
                self.start(peeked.header.host_instance, rng, now_us);
            }
            Phase::Handshake => self.handshake_reply(payload, now_us),
            _ => {}
        }
    }

    /// Query `id` is over: every reply has arrived, or it timed out.
    pub fn query_done(&mut self, id: u32, now_us: u64) {
        if self.pending.as_ref().is_some_and(|p| p.query.id == id) {
            return self.ctl_unanswered(now_us);
        }
        if self.waiting.is_none_or(|w| w.id != id) {
            return;
        }
        self.waiting = None;
        if matches!(self.phase, Phase::Host | Phase::Handshake) {
            self.fail(Fault::NoReply, now_us);
        }
    }

    /// Query `id` left for the network at `now_us`, later than [`Self::poll`] handed it out:
    /// its timeout runs from here.
    pub fn query_sent(&mut self, id: u32, now_us: u64) {
        let asked = self
            .waiting
            .iter_mut()
            .chain(self.pending.as_mut().map(|p| &mut p.query))
            .find(|a| a.id == id);
        if let Some(asked) = asked {
            *asked = Asked::new(id, asked.timeout_ms, now_us);
        }
    }

    pub(super) fn expire_queries(&mut self, now_us: u64) {
        let due = |a: Asked| (now_us >= a.deadline).then_some(a.id);
        let expired = [
            self.waiting.and_then(due),
            self.pending.as_ref().and_then(|p| due(p.query)),
        ];
        for id in expired.into_iter().flatten() {
            self.query_done(id, now_us);
        }
    }

    pub(super) fn enqueue(&mut self, command: Command) {
        if self.pending.as_ref().is_some_and(|p| p.command == command)
            || self.queue.contains(&command)
        {
            return;
        }
        let same_kind = |c: &Command| match (c, &command) {
            (Command::EnterSafe { .. }, Command::EnterSafe { .. })
            | (Command::GetKeys, Command::GetKeys) => true,
            (Command::DemandAck { channel: a, .. }, Command::DemandAck { channel: b, .. }) => {
                a == b
            }
            _ => false,
        };
        self.queue.retain(|c| !same_kind(c));
        while self.queue.len() >= CTL_QUEUE_MAX {
            match self.queue.iter().position(|c| !is_stop(c)) {
                Some(at) => {
                    self.queue.remove(at);
                }
                None => break,
            }
        }
        self.queue.push_back(command);
    }

    pub(super) fn missing_key(&mut self, err: &LinkError, now_us: u64) {
        if !matches!(err, LinkError::Key(KeyError::Unknown(_))) {
            return;
        }
        if self
            .last_get_keys
            .is_some_and(|at| now_us < at + GET_KEYS_MS * 1000)
        {
            return;
        }
        self.last_get_keys = Some(now_us);
        self.enqueue(Command::GetKeys);
    }

    fn query_for(
        &mut self,
        class: u8,
        key: String,
        payload: Option<Vec<u8>>,
        timeout_ms: u32,
    ) -> u32 {
        self.next_query = self.next_query.wrapping_add(1);
        let id = self.next_query;
        self.out.push(Action::Query {
            class,
            id,
            timeout_ms,
            key,
            payload,
        });
        id
    }

    pub(super) fn ask(
        &mut self,
        key: String,
        payload: Option<Vec<u8>>,
        timeout: u32,
        now_us: u64,
    ) -> Asked {
        let id = self.query_for(CLASS_CONTROL, key, payload, timeout);
        Asked::new(id, timeout, now_us)
    }

    fn epoch(&self) -> Option<Epoch> {
        self.view.as_ref().map(|s| s.epoch)
    }

    pub(super) fn next_ctl(&mut self, now_us: u64) {
        while self.pending.is_none() && self.link.is_some() {
            let Some(command) = self.queue.pop_front() else {
                return;
            };
            if matches!(command, Command::EnterSafe { .. })
                && self
                    .view
                    .as_ref()
                    .is_some_and(|s| matches!(s.mode, Mode::Safe | Mode::Estop))
            {
                continue;
            }
            let epoch = self.epoch();
            let ctl = self.keys.ctl();
            let Some(link) = self.link.as_mut() else {
                return;
            };
            let Ok((request, sealed)) = link.request(&ctl, epoch, &command) else {
                return self.fail(Fault::Internal, now_us);
            };
            self.hint = None;
            let query = self.ask(ctl, Some(sealed), QUERY_MS, now_us);
            self.pending = Some(Pending {
                query,
                request,
                command,
                tries: 0,
            });
        }
    }

    fn joining(&self) -> bool {
        matches!(self.phase, Phase::Attach | Phase::Declare)
            && self.pending.as_ref().is_some_and(|p| {
                matches!(
                    p.command,
                    Command::Attach { .. } | Command::DeclareParts { .. }
                )
            })
    }

    fn ctl_unanswered(&mut self, now_us: u64) {
        let joining = self.joining();
        let Some(mut pending) = self.pending.take() else {
            return;
        };
        if let Some(hint) = self.hint.take() {
            if joining {
                return self.fail(hint, now_us);
            }
            return self.next_ctl(now_us);
        }
        pending.tries += 1;
        if pending.tries >= CTL_TRIES {
            if joining {
                return self.fail(Fault::NoReply, now_us);
            }
            if is_stop(&pending.command) {
                self.queue.push_front(pending.command);
            }
            return self.next_ctl(now_us);
        }
        let epoch = self.epoch();
        let ctl = self.keys.ctl();
        let Some(link) = self.link.as_mut() else {
            return;
        };
        let Ok(sealed) = link.resend(&ctl, pending.request, epoch, &pending.command) else {
            return self.fail(Fault::Internal, now_us);
        };
        pending.query = self.ask(ctl, Some(sealed), QUERY_MS, now_us);
        self.pending = Some(pending);
    }

    #[inline(never)]
    fn ctl_reply(&mut self, payload: &[u8], now_us: u64) {
        let now = ns(now_us);
        let ctl = self.keys.ctl();
        let Some(mut bytes) = copied(payload) else {
            return self.drop(Received::Reply, Dropped::NoMemory);
        };
        let mut view = self.spare();
        let (Some(link), Some(pending)) = (self.link.as_mut(), self.pending.as_ref()) else {
            self.spare = Some(view);
            return;
        };
        let declaring = matches!(pending.command, Command::DeclareParts { .. });
        let answer =
            link.reply_view_into(&ctl, &mut bytes, pending.request, now, &mut view, declaring);
        let (reply, carried) = match answer {
            Ok(ReplyOutcome::Answer(answer)) => *answer,
            Ok(ReplyOutcome::Hint(refusal)) => {
                self.spare = Some(view);
                self.hint = Some(Fault::Refused(refusal.status, refusal.message));
                return;
            }
            Ok(ReplyOutcome::Other(_)) => {
                self.spare = Some(view);
                return;
            }
            Err(err) => {
                self.spare = Some(view);
                return self.drop(Received::Reply, Dropped::of(&err));
            }
        };
        self.last_heard = now_us;
        let joining = self.joining();
        let Some(pending) = self.pending.take() else {
            self.spare = Some(view);
            return;
        };
        self.hint = None;
        let parts = core::mem::take(&mut view.parts);
        if carried {
            self.observe_link(&view, now);
            self.observe(view, now);
            if self.pending.is_none() && self.link.is_none() {
                return;
            }
        } else {
            self.spare = Some(view);
        }
        match reply.result {
            Err(refusal) if joining => {
                return self.fail(Fault::Refused(refusal.status, refusal.message), now_us);
            }
            Err(refusal) if refusal.status == CtlStatus::Expired && is_stop(&pending.command) => {
                self.queue.push_front(pending.command.clone());
            }
            _ => {}
        }
        if matches!(
            (self.phase, &pending.command),
            (Phase::Attach, Command::Attach { .. })
        ) {
            self.attaches = self.attaches.saturating_add(1);
        }
        match (self.phase, &pending.command) {
            (Phase::Attach, Command::Attach { .. }) => {
                self.phase = Phase::Declare;
                self.queue.push_front(Command::DeclareParts {
                    spec_version: SPEC_VERSION,
                    robot_json: self.config.robot_json.clone(),
                    seal: self.paths.clone(),
                });
            }
            (Phase::Declare, Command::DeclareParts { .. }) => {
                if !self.build_edges(&parts) {
                    return self.fail(Fault::Internal, now_us);
                }
                self.sync_demands();
                self.phase = Phase::Running;
                self.fault = None;
                self.refused_ms = RETRY_MS;
                self.backoff_ms = RETRY_MS;
                self.next_heartbeat = now_us;
                self.last_heard = now_us;
            }
            _ => {}
        }
        self.next_ctl(now_us);
    }
}
