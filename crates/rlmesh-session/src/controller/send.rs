use crate::spec::Binding;
use crate::spec::apply::{ApplyError, Value};
use crate::spec::controller::ChunkStart;
use crate::wire::{ChannelId, Epoch, FieldSpec, InputRange, LeaseToken};
use bytes::Bytes;

use crate::chunk::{ChunkDraft, ChunkPublisher};
use crate::error::SessionError;

use super::Controller;

/// Why a chunk was not sent.
#[derive(Debug, thiserror::Error)]
pub enum SendError {
    /// `predict`'s output does not fit the binding.
    #[error("{0}")]
    Value(String),
    /// The session refused it.
    #[error(transparent)]
    Session(#[from] SessionError),
}

impl From<ApplyError> for SendError {
    fn from(err: ApplyError) -> Self {
        Self::Value(err.0)
    }
}

/// What happened to one action entry's chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sent {
    /// Sent with this seq.
    Seq(u64),
    /// Not sent: this controller does not hold the part's lease.
    NoLease,
    /// Not sent: the entry is dropped (`allow: drop`).
    Dropped,
}

/// The leases on every part a controller commands, as it held them at one moment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Under {
    epoch: Epoch,
    tokens: Vec<(ChannelId, LeaseToken)>,
}

#[cfg(test)]
impl Under {
    pub(super) fn test(token: u64) -> Self {
        Self {
            epoch: Epoch(1),
            tokens: vec![(ChannelId(1), LeaseToken(token))],
        }
    }
}

pub(super) struct Packed {
    pub(super) entry: String,
    pub(super) part: Option<(ChannelId, String)>,
    pub(super) draft: ChunkDraft,
    pub(super) fields: Vec<FieldSpec>,
}

impl Packed {
    /// Whether every number the robot would play is finite, once converted to its units.
    pub(super) fn finite(&self) -> bool {
        let played = || crate::spec::apply::unpack_actions(&self.fields, &self.draft.actions);
        self.part.is_none() || played().is_ok_and(|value| super::run::finite(&value))
    }
}

impl Controller {
    /// The leases it commands every one of its parts with now; `None` while one is missing, a
    /// higher class has one of its parts, or one is not declared as it was settled.
    pub(super) fn under(&self) -> Option<Under> {
        let tokens: Vec<(ChannelId, LeaseToken)> = self
            .leases()
            .iter()
            .map(|lease| (lease.channel, lease.token))
            .collect();
        let binding = self.binding();
        if tokens.len() < binding.channels().len() {
            return None;
        }
        let epoch = self.participant.authority_view().with(|view| {
            view.filter(|view| self.rebinder.as_settled(view, &binding))
                .map(|view| view.epoch)
        })?;
        Some(Under { epoch, tokens })
    }

    /// Packs `values` (one per action entry) and sends one chunk per
    /// commanded part, computed from the snapshot taken at `snapshot_ns`
    /// (session time) from the inputs `based_on`.
    pub fn send(
        &self,
        values: &[(String, Value)],
        based_on: &[InputRange],
        snapshot_ns: i64,
    ) -> Result<Vec<(String, Sent)>, SendError> {
        let packed = self.pack(values, based_on, snapshot_ns)?;
        let sent = self.publish(&packed, None)?;
        Ok(packed.into_iter().map(|p| p.entry).zip(sent).collect())
    }

    pub(super) fn pack(
        &self,
        values: &[(String, Value)],
        based_on: &[InputRange],
        snapshot_ns: i64,
    ) -> Result<Vec<Packed>, SendError> {
        let binding = self.binding();
        if let Some((entry, _)) = values
            .iter()
            .find(|(entry, _)| binding.action(entry).is_none())
        {
            return Err(SendError::Value(format!(
                "{entry:?} is not an action of this controller (its actions: {})",
                action_names(&binding)
            )));
        }
        let mut packed = Vec::with_capacity(binding.actions.len());
        for row in &binding.actions {
            let Some(part) = &row.part else {
                packed.push(Packed {
                    entry: row.entry.clone(),
                    part: None,
                    draft: ChunkDraft::default(),
                    fields: Vec::new(),
                });
                continue;
            };
            let value = values
                .iter()
                .find(|(entry, _)| *entry == row.entry)
                .map(|(_, v)| v)
                .ok_or_else(|| {
                    SendError::Value(format!(
                        "no value for action {:?} (expected {})",
                        row.entry, row.delivers
                    ))
                })?;
            let actions = Bytes::from(row.pack(value)?);
            let t0_ns = match row.t0 {
                ChunkStart::Snapshot => snapshot_ns,
                ChunkStart::Send => self.participant.session_now_ns(),
            };
            packed.push(Packed {
                entry: row.entry.clone(),
                part: Some((part.channel, part.qualified())),
                draft: ChunkDraft {
                    based_on: based_on.to_vec(),
                    t0_ns,
                    dt_ns: u64::try_from(row.dt.as_nanos()).unwrap_or(u64::MAX),
                    replace_from_ns: t0_ns,
                    valid_until_ns: t0_ns
                        .saturating_add(i64::try_from(row.valid.as_nanos()).unwrap_or(i64::MAX)),
                    actions,
                    tick: 0,
                },
                fields: part
                    .command
                    .as_ref()
                    .map(|c| c.fields.clone())
                    .unwrap_or_default(),
            });
        }
        Ok(packed)
    }

    /// Sends each part's chunk under its lease, which must be the one `under` names, when given.
    pub(super) fn publish(
        &self,
        packed: &[Packed],
        under: Option<&Under>,
    ) -> Result<Vec<Sent>, SendError> {
        let publishers = self.leases.publishers();
        let now = self.participant.clock().now_ns();
        let live: Vec<Option<&ChunkPublisher>> = packed
            .iter()
            .map(|p| {
                let (channel, _) = p.part.as_ref()?;
                let token = self.leases.group().lease(*channel, now)?.token;
                under
                    .is_none_or(|u| u.tokens.contains(&(*channel, token)))
                    .then(|| publishers.get(channel).filter(|p| p.token() == token))?
            })
            .collect();
        // Every part gets its chunk or none does, so none is sent before all are found.
        let lost = packed
            .iter()
            .zip(&live)
            .any(|(p, l)| p.part.is_some() && l.is_none());
        let whole = under.is_none() || !lost;
        let mut sent = Vec::with_capacity(packed.len());
        for (p, publisher) in packed.iter().zip(live) {
            sent.push(match publisher.filter(|_| whole) {
                Some(publisher) => match publisher.send(p.draft.clone()) {
                    Ok(seq) => Sent::Seq(seq),
                    Err(SessionError::Key(_)) => Sent::NoLease,
                    Err(err) => return Err(err.into()),
                },
                None if p.part.is_none() => Sent::Dropped,
                None => Sent::NoLease,
            });
        }
        Ok(sent)
    }
}

fn action_names(binding: &Binding) -> String {
    let names: Vec<String> = binding
        .actions
        .iter()
        .map(|a| format!("{:?}", a.entry))
        .collect();
    if names.is_empty() {
        "none".into()
    } else {
        names.join(", ")
    }
}
