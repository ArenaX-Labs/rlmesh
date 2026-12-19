use std::sync::Mutex;

use napi::bindgen_prelude::BigInt;
use napi_derive::napi;
use rlmesh_session::{Observation, Snapshot};

use crate::seq;
use crate::values::{EntryValue, value_out};

#[napi(object)]
pub struct InputAge {
    pub entry: String,
    pub age_ns: Option<BigInt>,
}

#[napi(object)]
pub struct InputPadding {
    pub entry: String,
    pub slots: u32,
}

#[napi(object)]
pub struct EntrySeqs {
    pub entry: String,
    pub seq_first: i64,
    pub seq_last: i64,
}

#[napi(object)]
pub struct StreamSeqs {
    pub stream: u32,
    pub seq_first: i64,
    pub seq_last: i64,
}

#[napi]
pub struct NativeObservation {
    values: Mutex<Vec<EntryValue>>,
    pub(super) meta: Snapshot,
    pub(super) time_ns: i64,
}

impl NativeObservation {
    pub(super) fn new(observation: Observation, time_ns: i64) -> Self {
        Self {
            values: Mutex::new(
                observation
                    .values
                    .into_iter()
                    .map(|(entry, value)| value_out(entry, value))
                    .collect(),
            ),
            meta: observation.meta,
            time_ns,
        }
    }
}

#[napi]
impl NativeObservation {
    /// Takes the inputs by entry (the arrays move to JS: a second call
    /// returns none).
    #[napi]
    pub fn take_values(&self) -> Vec<EntryValue> {
        self.values
            .lock()
            .map(|mut v| std::mem::take(&mut *v))
            .unwrap_or_default()
    }

    #[napi(getter)]
    pub fn time_ns(&self) -> BigInt {
        BigInt::from(self.time_ns)
    }

    #[napi(getter)]
    pub fn ages(&self) -> Vec<InputAge> {
        self.meta
            .inputs
            .iter()
            .map(|i| InputAge {
                entry: i.entry.clone(),
                age_ns: i.age_ns.map(BigInt::from),
            })
            .collect()
    }

    #[napi(getter)]
    pub fn stale(&self) -> Vec<String> {
        self.meta
            .inputs
            .iter()
            .filter(|i| i.stale)
            .map(|i| i.entry.clone())
            .collect()
    }

    #[napi(getter)]
    pub fn padded(&self) -> Vec<InputPadding> {
        self.meta
            .inputs
            .iter()
            .filter(|i| i.padded > 0)
            .map(|i| InputPadding {
                entry: i.entry.clone(),
                slots: i.padded,
            })
            .collect()
    }

    #[napi(getter)]
    pub fn blank(&self) -> Vec<String> {
        self.meta
            .inputs
            .iter()
            .filter(|i| i.blank)
            .map(|i| i.entry.clone())
            .collect()
    }

    #[napi(getter)]
    pub fn skew_ns(&self) -> BigInt {
        BigInt::from(self.meta.skew_ns)
    }

    #[napi(getter)]
    pub fn seqs(&self) -> Vec<EntrySeqs> {
        self.meta
            .inputs
            .iter()
            .filter_map(|i| {
                Some(EntrySeqs {
                    entry: i.entry.clone(),
                    seq_first: seq(i.samples.first()?.seq),
                    seq_last: seq(i.samples.last()?.seq),
                })
            })
            .collect()
    }

    #[napi(getter)]
    pub fn based_on(&self) -> Vec<StreamSeqs> {
        self.meta
            .based_on
            .iter()
            .map(|r| StreamSeqs {
                stream: r.channel.0,
                seq_first: seq(r.seq_first),
                seq_last: seq(r.seq_last),
            })
            .collect()
    }
}
