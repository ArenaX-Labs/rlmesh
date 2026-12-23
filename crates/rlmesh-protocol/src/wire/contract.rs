//! A lease is granted only once every stream of the requester's binding acknowledged a revision
//! that includes its contract, and a contract is never renegotiated.

#[allow(unused_imports)]
use crate::prelude::*;

use core::time::Duration;

use crate::wire::ids::ChannelId;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContractMode {
    /// The newest sample, at most `delivery_hz` times per second.
    Latest,
    /// Every sample; the subscriber's cache keeps the window.
    History,
    /// Every sample, as soon as it is published.
    Every,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreamContract {
    pub channel: ChannelId,
    pub mode: ContractMode,
    pub delivery_hz: f64,
    /// 1: none.
    pub history: u32,
    /// `None` for events, which are never stale.
    pub max_age: Option<Duration>,
    /// Declared rather than derived: a bound the contract cannot meet is then refused.
    pub max_age_explicit: bool,
}

/// A chunk with `dt_ns = 0` takes this `dt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ActionGrid {
    pub channel: ChannelId,
    pub dt: Duration,
    /// The most actions one of its chunks carries (0: not declared).
    pub chunk: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Plan {
    /// Some contract is `every` or `history`.
    Every,
    /// Only `latest` contracts: older samples are coalesced.
    Latest {
        /// Within the `send` ceiling.
        hz: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Demand {
    pub channel: ChannelId,
    /// Bumps whenever the plan changes; from 1.
    pub revision: u64,
    pub plan: Plan,
    /// How long the publisher's ring keeps samples: window plus recovery delay.
    pub retain: Duration,
    /// 0: none.
    pub acked: u64,
}

impl Demand {
    /// That one or a later one.
    pub fn installed(&self, revision: u64) -> bool {
        self.acked >= revision
    }
}
