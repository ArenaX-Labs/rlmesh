use alloc::string::ToString;

use rlmesh_protocol::auth::keyring::KeyError;
use rlmesh_protocol::auth::{Link, LinkError};
use rlmesh_protocol::crypto::{Checked, OpenError, SignedChecker, SignedError};
use rlmesh_protocol::wire::{Command, DeviceView, Reason, ReasonCode, Unread};

use super::{
    MAX_RECEIVED, Robot, SUB_COMMANDS, SUB_ECHO, SUB_ESTOP, SUB_KEYS, SUB_TICK, SUB_VIEW,
    SUB_VIEW_SEALED, copied, ns,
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
            | LinkError::Key(KeyError::Open(OpenError::Replayed(_)))
            | LinkError::Signed(SignedError::Stale(_)) => return Self::Replayed,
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
    /// Signed device views received, over every attach.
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
            SUB_VIEW_SEALED => self.sample_sealed_view(payload, now_us),
            SUB_TICK => self.sample_tick(payload),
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
            SUB_VIEW | SUB_VIEW_SEALED => Received::View,
            SUB_TICK | SUB_ECHO | SUB_KEYS | SUB_ESTOP => Received::Other,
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
        if self.sealed_seen {
            return;
        }
        let mut view = self.spare();
        let Some(link) = self.link.as_mut() else {
            self.spare = Some(view);
            return;
        };
        let opened = link.open_view_into(&self.routes.view, payload, &mut view);
        if self.took_view(opened, view, now_us) {
            self.signed_views += 1;
        }
    }

    #[inline(never)]
    fn sample_sealed_view(&mut self, payload: &mut [u8], now_us: u64) {
        let mut view = self.spare();
        let Some(link) = self.link.as_mut() else {
            self.spare = Some(view);
            return;
        };
        let opened = link.open_sealed_view_into(&self.routes.sealed_view, payload, &mut view);
        if self.took_view(opened, view, now_us) {
            self.sealed_seen = true;
            self.sealed_views += 1;
        }
    }

    /// Whether a transport should still check signed views for this robot: not once this link
    /// has taken a sealed one, which saves a signature check per view.
    pub fn wants_signed_views(&self) -> bool {
        !self.sealed_seen
    }

    /// Sealed views taken, signed views taken, and views dropped (for any [`Dropped`]
    /// reason), over every attach.
    pub fn view_counts(&self) -> (u64, u64, u64) {
        (
            self.sealed_views,
            self.signed_views,
            self.dropped[0].iter().sum(),
        )
    }

    fn took_view(&mut self, opened: Result<(), LinkError>, view: DeviceView, now_us: u64) -> bool {
        if let Err(err) = opened {
            self.spare = Some(view);
            self.drop(Received::View, Dropped::of(&err));
            return false;
        }
        let now = ns(now_us);
        if !self.observe(view, now) {
            self.drop(Received::View, Dropped::Stale);
            return false;
        }
        if let (Some(link), Some(view)) = (self.link.as_mut(), self.view.as_ref()) {
            link.observe(view, now);
        }
        self.views += 1;
        self.last_heard = now_us;
        true
    }

    /// A verifier for this link's signed broadcasts, once per link: a transport with another
    /// task to spare checks them there, off the control loop, and hands them to
    /// [`Self::sample_checked`].
    pub fn take_checker(&mut self) -> Option<SignedChecker> {
        if !core::mem::take(&mut self.checker_due) {
            return None;
        }
        self.link.as_ref().map(Link::checker)
    }

    /// A signed view on [`SUB_VIEW`] that a [`Self::take_checker`] checker verified.
    pub fn sample_checked(&mut self, sub: u8, checked: &Checked, now_us: u64) {
        if sub != SUB_VIEW || self.sealed_seen {
            return;
        }
        if !crate::heap::room() {
            return self.drop(Received::View, Dropped::NoMemory);
        }
        let mut view = self.spare();
        let Some(link) = self.link.as_mut() else {
            self.spare = Some(view);
            return;
        };
        let opened = link.take_view_into(&self.routes.view, checked, &mut view);
        if self.took_view(opened, view, now_us) {
            self.signed_views += 1;
        }
    }

    #[inline(never)]
    fn sample_tick(&mut self, payload: &mut [u8]) {
        let key = self.keys.host_tick();
        if let Some(link) = self.link.as_mut() {
            let _ = link.verify_tick(&key, payload);
        }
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
