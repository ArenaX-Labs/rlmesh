use alloc::string::ToString;

use rlmesh_protocol::auth::LinkError;
use rlmesh_protocol::auth::keyring::KeyError;
use rlmesh_protocol::crypto::OpenError;
use rlmesh_protocol::wire::{Command, DeviceView, Reason, ReasonCode, Unread};

use super::{
    MAX_RECEIVED, Robot, SUB_COMMANDS, SUB_ECHO, SUB_ESTOP, SUB_KEYS, SUB_VIEW, copied, ns,
};

/// What a robot received and dropped ([`Robot::dropped`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Received {
    View,
    Reply,
    Chunk,
    Other,
}

impl Received {
    fn row(self) -> usize {
        match self {
            Self::View => 0,
            Self::Reply => 1,
            Self::Chunk => 2,
            Self::Other => 3,
        }
    }
}

/// Why a robot dropped what it received ([`Robot::dropped`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dropped {
    Unopened,
    Replayed,
    Malformed,
    TooLarge,
    NoMemory,
    Stale,
}

impl Dropped {
    /// Every reason, in code order (a code is its index plus one).
    pub const ALL: [Self; 6] = [
        Self::Unopened,
        Self::Replayed,
        Self::Malformed,
        Self::TooLarge,
        Self::NoMemory,
        Self::Stale,
    ];

    pub(super) fn of(err: &LinkError) -> Self {
        let wire = match err {
            LinkError::Wire(wire) | LinkError::Key(KeyError::Wire(wire)) => wire,
            LinkError::Open(OpenError::Replayed(_))
            | LinkError::Key(KeyError::Open(OpenError::Replayed(_))) => return Self::Replayed,
            LinkError::Key(KeyError::Scope(_)) => return Self::Malformed,
            LinkError::Open(_) | LinkError::Signed(_) | LinkError::Key(_) => {
                return Self::Unopened;
            }
            _ => return Self::Malformed,
        };
        match wire.why_unread() {
            Some(Unread::TooLarge(_)) => Self::TooLarge,
            Some(Unread::NoMemory) => Self::NoMemory,
            _ => Self::Malformed,
        }
    }
}

impl Robot {
    /// Device views received, over every attach.
    pub fn views(&self) -> u64 {
        self.views
    }

    /// The newest verified device view.
    pub fn view(&self) -> Option<&DeviceView> {
        self.view.as_ref()
    }

    /// Heartbeat echoes received, over every attach.
    pub fn echoes(&self) -> u64 {
        self.echoes
    }

    /// A sample on subscription `sub`, received on `key`.
    pub fn sample(&mut self, sub: u8, key: &str, payload: &mut [u8], now_us: u64) {
        let now = ns(now_us);
        if self.link.is_none() {
            return;
        }
        if payload.len() > MAX_RECEIVED {
            return self.drop_received(sub, Dropped::TooLarge);
        }
        if !crate::heap::room() {
            return self.drop_received(sub, Dropped::NoMemory);
        }
        match sub {
            SUB_VIEW => self.sample_view(payload, now_us),
            SUB_ECHO => self.sample_echo(payload, now_us),
            SUB_ESTOP => self.sample_estop(key, payload, now),
            SUB_KEYS => self.sample_keys(payload, now),
            _ => {
                if let Some(index) = sub.checked_sub(SUB_COMMANDS) {
                    let Some(msg) = copied(payload) else {
                        return self.drop_received(sub, Dropped::NoMemory);
                    };
                    let _ = self.chunk(usize::from(index), msg, now);
                }
            }
        }
    }

    /// What the robot received on subscription `sub` and dropped unread, counted: a transport
    /// that could not even copy it (no memory) says so here.
    pub fn drop_received(&mut self, sub: u8, why: Dropped) {
        let what = match sub {
            SUB_VIEW => Received::View,
            SUB_ECHO | SUB_KEYS | SUB_ESTOP => Received::Other,
            _ => Received::Chunk,
        };
        self.drop(what, why);
    }

    pub(super) fn drop(&mut self, what: Received, why: Dropped) {
        if let Some(n) = Dropped::ALL
            .iter()
            .position(|d| *d == why)
            .and_then(|at| self.dropped[what.row()].get_mut(at))
        {
            *n += 1;
        }
    }

    /// How many of `what` the robot dropped for `why`, over every attach.
    pub fn dropped(&self, what: Received, why: Dropped) -> u64 {
        Dropped::ALL
            .iter()
            .position(|d| *d == why)
            .map_or(0, |at| self.dropped[what.row()][at])
    }

    pub(super) fn spare(&mut self) -> DeviceView {
        self.spare
            .take()
            .unwrap_or_else(|| DeviceView::empty(self.config.name.clone()))
    }

    #[inline(never)]
    fn sample_view(&mut self, payload: &mut [u8], now_us: u64) {
        let mut view = self.spare();
        let Some(link) = self.link.as_mut() else {
            self.spare = Some(view);
            return;
        };
        let opened = link.open_sealed_view_into(&self.routes.view, payload, &mut view);
        self.took_view(opened, view, now_us);
    }

    fn took_view(&mut self, opened: Result<(), LinkError>, view: DeviceView, now_us: u64) {
        if let Err(err) = opened {
            self.spare = Some(view);
            self.drop(Received::View, Dropped::of(&err));
            return;
        }
        let now = ns(now_us);
        if !self.observe(view, now) {
            self.drop(Received::View, Dropped::Stale);
            return;
        }
        if let (Some(link), Some(view)) = (self.link.as_mut(), self.view.as_ref()) {
            link.observe(view, now);
        }
        self.views += 1;
        self.last_heard = now_us;
    }

    #[inline(never)]
    fn sample_echo(&mut self, payload: &mut [u8], now_us: u64) {
        let Some(link) = self.link.as_mut() else {
            return;
        };
        if let Ok(echo) = link.echo(&self.routes.echo, payload) {
            self.previous = Some(echo.complete(ns(now_us)));
            self.last_heard = now_us;
            self.echoes += 1;
        }
    }

    #[inline(never)]
    fn sample_estop(&mut self, key: &str, payload: &[u8], now: i64) {
        let Some(link) = self.link.as_mut() else {
            return;
        };
        let Some(msg) = copied(payload) else {
            return self.drop(Received::Other, Dropped::NoMemory);
        };
        if let Ok((by, signal)) = link.open_estop_signal(key, msg) {
            self.latch(Reason {
                code: ReasonCode::EstopSignal,
                by: by.to_string(),
                detail: signal.reason,
                at_ns: now,
                ..Reason::default()
            });
        }
    }

    #[inline(never)]
    fn sample_keys(&mut self, payload: &mut [u8], now: i64) {
        let key = self.keys.participant_keys(&self.config.name);
        let Some(link) = self.link.as_mut() else {
            return;
        };
        match link.keys(&key, payload, now) {
            Ok(ack) if !ack.is_empty() => self.enqueue(Command::KeysAck(ack)),
            Ok(_) => {}
            Err(err) => self.drop(Received::Other, Dropped::of(&err)),
        }
    }

    #[inline(never)]
    pub(super) fn observe_link(&mut self, view: &DeviceView, now: i64) {
        if let Some(link) = self.link.as_mut() {
            link.observe(view, now);
        }
    }

    pub(super) fn observe(&mut self, view: DeviceView, now: i64) -> bool {
        let order = |v: &DeviceView| (v.revision, v.host_ns);
        if self
            .view
            .as_ref()
            .is_some_and(|held| order(held) > order(&view))
        {
            self.spare = Some(view);
            return false;
        }
        self.spare = self.view.replace(view);
        self.observed_ns = now;
        self.sync_demands();
        self.follow_routes();
        true
    }
}
