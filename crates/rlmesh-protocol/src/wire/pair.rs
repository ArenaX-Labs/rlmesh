#[allow(unused_imports)]
use crate::prelude::*;

use crate::wire::authority::CtlError;

/// Also the key expression its `Sealed` messages are bound to.
pub const PAIR_KEY: &str = "rlmeshd/pair";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairRequest {
    /// 16 random bytes the laptop drew.
    pub exchange: [u8; 16],
    pub step: PairStep,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PairStep {
    Xx1(Vec<u8>),
    Xx3(Vec<u8>),
    /// `PairNonce` or `PairWait`.
    Sealed(Vec<u8>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PairReply {
    Xx2(Vec<u8>),
    /// `PairCommit`, `PairReveal` or `PairResult`.
    Sealed(Vec<u8>),
    /// Unauthenticated: busy, expired or unknown.
    Error(CtlError),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairNonce {
    pub ni: [u8; 32],
    /// Its host name, from which rlmeshd makes its device id.
    pub name: String,
    pub kind: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairInfo {
    pub device: String,
    pub host_key: [u8; 32],
    pub host_id: String,
    /// `host:port`.
    pub addresses: Vec<String>,
}
