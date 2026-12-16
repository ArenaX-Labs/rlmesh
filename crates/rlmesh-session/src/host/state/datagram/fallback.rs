//! When a robot's realtime parts leave the datagram path and when they go back:
//! the judgment alone, on the host clock's nanoseconds.

use core::time::Duration;

use crate::clock::{elapsed, nanos};
use crate::host::datagram::PathCounts;
use crate::metrics::PathTime;
use crate::wire::DatagramStats;

const BROKEN_AFTER: Duration = Duration::from_secs(2);
const BROKEN_SENT: u64 = 3;
const RETRY_FIRST: Duration = Duration::from_secs(5);
const RETRY_MAX: Duration = Duration::from_secs(120);
const STABLE: Duration = Duration::from_secs(60);
const PROBING: Duration = Duration::from_secs(3);

/// What the host sees of one robot's path at a check.
#[derive(Clone, Copy, Debug)]
pub(super) struct Seen {
    /// The path carries its realtime parts.
    pub(super) active: bool,
    /// Its heartbeats arrive.
    pub(super) healthy: bool,
    pub(super) host: PathCounts,
    /// The board's end, as its latest heartbeat said.
    pub(super) board: Option<DatagramStats>,
    /// How long ago its newest probe arrived.
    pub(super) probe_age: Option<Duration>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    Stay,
    /// Its probes arrive again: back on the path.
    Return(PathTime),
    /// Its parts ride the session's links.
    FallBack(Fall),
    /// Broken, but a strict session keeps it on the path.
    Strict(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Fall {
    pub(super) why: &'static str,
    /// The board gave the path up itself.
    pub(super) by_board: bool,
    /// When the path is tried again, from now.
    pub(super) retry: Duration,
    pub(super) time: PathTime,
}

pub(super) struct Fallback {
    /// The board's own fallbacks, as its heartbeats last said (a board
    /// built before the host judged the path gives it up itself).
    board_fallbacks: u32,
    /// Each way's judgment: the counts when the receiving end last opened
    /// one, and since when.
    down: Mark,
    up: Mark,
    time: Times,
    /// When the path is tried again, after the parts were moved back.
    retry_at: Option<i64>,
    retry_after: Duration,
}

impl Fallback {
    pub(super) fn new(now_ns: i64) -> Self {
        Self {
            board_fallbacks: 0,
            down: Mark::new(now_ns, 0, 0, 0),
            up: Mark::new(now_ns, 0, 0, 0),
            time: Times::new(now_ns),
            retry_at: None,
            retry_after: RETRY_FIRST,
        }
    }

    /// Its routes were made again: judging starts over, and with any route
    /// its parts are on the path.
    pub(super) fn routed(
        &mut self,
        now_ns: i64,
        host: PathCounts,
        board: Option<DatagramStats>,
        on_datagram: bool,
    ) {
        self.remark(now_ns, host, board);
        if on_datagram {
            self.time.switch(now_ns, true, false);
        }
    }

    pub(super) fn time(&self, now_ns: i64) -> PathTime {
        self.time.at(now_ns)
    }

    pub(super) fn judge(&mut self, seen: &Seen, strict: bool, now_ns: i64) -> Verdict {
        if !seen.active {
            let probing = seen.probe_age.is_some_and(|age| age <= PROBING);
            if seen.healthy && probing && self.retry_at.is_some_and(|at| now_ns >= at) {
                self.retry_at = None;
                self.time.switch(now_ns, true, true);
                return Verdict::Return(self.time.at(now_ns));
            }
            return Verdict::Stay;
        }
        if elapsed(now_ns, self.time.since) >= STABLE {
            self.retry_after = RETRY_FIRST;
        }
        let board_fallbacks = seen.board.map_or(0, |d| d.fallbacks);
        if board_fallbacks > self.board_fallbacks {
            self.board_fallbacks = board_fallbacks;
            return Verdict::FallBack(self.fall_back(now_ns, "the board gave it up", true));
        }
        let (Some(board), true) = (seen.board, seen.healthy) else {
            self.remark(now_ns, seen.host, seen.board);
            return Verdict::Stay;
        };
        let Some(why) = self.broken(now_ns, seen.host, board) else {
            return Verdict::Stay;
        };
        if strict {
            self.remark(now_ns, seen.host, Some(board));
            return Verdict::Strict(why);
        }
        Verdict::FallBack(self.fall_back(now_ns, why, false))
    }

    fn fall_back(&mut self, now_ns: i64, why: &'static str, by_board: bool) -> Fall {
        self.time.switch(now_ns, false, true);
        self.retry_at = Some(now_ns.saturating_add(nanos(self.retry_after)));
        let retry = self.retry_after;
        self.retry_after = (self.retry_after * 2).min(RETRY_MAX);
        Fall {
            why,
            by_board,
            retry,
            time: self.time.at(now_ns),
        }
    }

    fn remark(&mut self, now_ns: i64, host: PathCounts, board: Option<DatagramStats>) {
        let board = board.unwrap_or_default();
        self.down = Mark::new(now_ns, host.sent, board.received, 0);
        self.up = Mark::new(now_ns, board.sent, host.samples, host.probes);
    }

    fn broken(
        &mut self,
        now_ns: i64,
        host: PathCounts,
        board: DatagramStats,
    ) -> Option<&'static str> {
        let down = self.down.broken(now_ns, host.sent, board.received, 0);
        let up = self
            .up
            .broken(now_ns, board.sent, host.samples, host.probes);
        if down {
            Some("its chunks sent over UDP reach the board no more")
        } else if up {
            Some("its samples sent over UDP reach the host no more")
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Mark {
    at: i64,
    sent: u64,
    opened: u64,
    /// Probes that opened then (up: the board's sends count its probes).
    probes: u64,
}

impl Mark {
    fn new(at: i64, sent: u64, opened: u64, probes: u64) -> Self {
        Self {
            at,
            sent,
            opened,
            probes,
        }
    }

    fn broken(&mut self, now_ns: i64, sent: u64, opened: u64, probes: u64) -> bool {
        if opened > self.opened || sent < self.sent {
            *self = Self::new(now_ns, sent, opened, probes);
            return false;
        }
        let unanswered = (sent - self.sent).saturating_sub(probes.saturating_sub(self.probes));
        unanswered >= BROKEN_SENT && elapsed(now_ns, self.at) >= BROKEN_AFTER
    }
}

/// Its parts' time on each path and the moves between them.
#[derive(Clone, Copy, Debug)]
struct Times {
    on_datagram: bool,
    since: i64,
    datagram: Duration,
    session: Duration,
    fallbacks: u32,
    returns: u32,
}

impl Times {
    fn new(now_ns: i64) -> Self {
        Self {
            on_datagram: false,
            since: now_ns,
            datagram: Duration::ZERO,
            session: Duration::ZERO,
            fallbacks: 0,
            returns: 0,
        }
    }

    fn switch(&mut self, now_ns: i64, on_datagram: bool, counted: bool) {
        if on_datagram == self.on_datagram {
            return;
        }
        let spent = elapsed(now_ns, self.since);
        if self.on_datagram {
            self.datagram += spent;
        } else {
            self.session += spent;
        }
        self.since = now_ns;
        self.on_datagram = on_datagram;
        if counted && on_datagram {
            self.returns += 1;
        } else if counted {
            self.fallbacks += 1;
        }
    }

    fn at(&self, now_ns: i64) -> PathTime {
        let spent = elapsed(now_ns, self.since);
        let (datagram, session) = if self.on_datagram {
            (self.datagram + spent, self.session)
        } else {
            (self.datagram, self.session + spent)
        };
        PathTime {
            datagram,
            session,
            fallbacks: self.fallbacks,
            returns: self.returns,
        }
    }
}

#[cfg(test)]
mod tests;
