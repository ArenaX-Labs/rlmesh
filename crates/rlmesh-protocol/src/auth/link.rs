use super::credential::Attached;
use super::window::REQUEST_WINDOW;
use super::{KeyError, Keyring};
use crate::crypto::sealed::{HEADER_LEN, Header, TAG_LEN};
use crate::crypto::{
    Kind, OpenError, SealError, SealReceiver, SealSender, SignedError, SignedKind, SignedReceiver,
};
use crate::prelude::*;
use crate::wire::codec;
use crate::wire::error::{Unread, WireError};
use crate::wire::heartbeat::{Heartbeat, HeartbeatEcho};
use crate::wire::{
    ActionChunk, AuthoritySnapshot, AuthorityView, Command, CtlError, CtlReply, CtlStatus,
    DeviceView, Epoch, EstopSignal, HandshakeAccept, HistoryQuery, HostHealth, KeysAck,
    ParticipantId, Request, Sample, SampleBatch, SampleMeta, ViewReply,
};
use bytes::Bytes;

#[derive(Debug, thiserror::Error)]
pub enum LinkError {
    #[error(transparent)]
    Seal(#[from] SealError),
    #[error(transparent)]
    Open(#[from] OpenError),
    #[error(transparent)]
    Signed(#[from] SignedError),
    #[error(transparent)]
    Wire(#[from] WireError),
    #[error(transparent)]
    Key(#[from] KeyError),
    #[error("a page for history query {0}, not this one")]
    OtherQuery(u64),
    /// A new id would put the unanswered one below the host's window.
    #[error("request {0} is still unanswered: {REQUEST_WINDOW} requests are outstanding")]
    Outstanding(u64),
}

#[derive(Debug, Clone, PartialEq)]
pub enum ReplyOutcome<R = CtlReply> {
    Answer(Box<R>),
    /// An earlier attempt's answer.
    Other(u64),
    /// Unsealed, and anyone can answer `ctl`: worth reporting only when no answer comes.
    Hint(CtlError),
}

pub fn open_state(
    host: &mut SignedReceiver,
    keyexpr: &str,
    msg: &[u8],
) -> Result<AuthoritySnapshot, LinkError> {
    Ok(codec::decode_state(host.verify(keyexpr, msg)?.body)?)
}

pub fn open_view(
    host: &mut SignedReceiver,
    keyexpr: &str,
    msg: &[u8],
) -> Result<DeviceView, LinkError> {
    let verified = host.verify(keyexpr, msg)?;
    if verified.header.kind != SignedKind::DeviceView {
        return Err(SignedError::UnknownKind(verified.header.kind.as_u8()).into());
    }
    decode_view_of(keyexpr, verified.body)
}

#[inline(never)]
fn decode_view_of(keyexpr: &str, body: &[u8]) -> Result<DeviceView, LinkError> {
    let view = codec::decode_view(body)?;
    if keyexpr.rsplit('/').next() != Some(view.robot.as_str()) {
        return Err(WireError::malformed("device view", "another robot's").into());
    }
    Ok(view)
}

pub fn open_health(
    host: &mut SignedReceiver,
    keyexpr: &str,
    msg: &[u8],
) -> Result<HostHealth, LinkError> {
    let verified = host.verify(keyexpr, msg)?;
    if verified.header.kind != SignedKind::HostHealth {
        return Err(SignedError::UnknownKind(verified.header.kind.as_u8()).into());
    }
    Ok(codec::decode_health(verified.body)?)
}

#[inline(never)]
fn unauthenticated_refusal(msg: &[u8]) -> Option<CtlError> {
    codec::decode_unauthenticated(msg)
}

#[derive(Debug)]
pub struct Link {
    participant: ParticipantId,
    accept: HandshakeAccept,
    up: SealSender,
    down: SealReceiver,
    host: SignedReceiver,
    last_request: u64,
    unanswered: alloc::collections::BTreeSet<u64>,
    last_history: u64,
    keyring: Keyring,
}

impl Link {
    pub fn new(participant: ParticipantId, attached: Attached) -> Self {
        Self {
            keyring: Keyring::new(Some(participant.clone()), attached.accept.generation),
            participant,
            accept: attached.accept,
            up: attached.up,
            down: attached.down,
            host: attached.host,
            last_request: 0,
            unanswered: alloc::collections::BTreeSet::new(),
            last_history: 0,
        }
    }

    pub fn keyring(&self) -> &Keyring {
        &self.keyring
    }

    pub fn keyring_mut(&mut self) -> &mut Keyring {
        &mut self.keyring
    }

    pub fn keys(
        &mut self,
        keyexpr: &str,
        msg: &mut [u8],
        now_ns: i64,
    ) -> Result<KeysAck, LinkError> {
        let opened = self.down.open(keyexpr, msg)?;
        if opened.header.kind != Kind::KeyDelivery {
            return Err(OpenError::WrongKind(opened.header.kind).into());
        }
        let delivery = codec::decode_key_delivery(opened.body)?;
        Ok(self.keyring.apply(&delivery, now_ns))
    }

    pub fn observe(&mut self, snapshot: &impl AuthorityView, now_ns: i64) {
        self.keyring.observe(snapshot, now_ns);
    }

    pub fn seal_chunk(
        &mut self,
        keyexpr: &str,
        robot: &ParticipantId,
        chunk: &ActionChunk,
    ) -> Result<Vec<u8>, LinkError> {
        Ok(self.keyring.seal_chunk(keyexpr, robot, chunk)?)
    }

    pub fn open_chunk(&mut self, keyexpr: &str, msg: Vec<u8>) -> Result<ActionChunk, LinkError> {
        Ok(self.keyring.open_chunk(keyexpr, msg)?)
    }

    pub fn seal_sample(
        &mut self,
        keyexpr: &str,
        sample: &Sample,
        applied: bool,
    ) -> Result<Vec<u8>, LinkError> {
        Ok(self.keyring.seal_sample(keyexpr, sample, applied)?)
    }

    pub fn open_sample(
        &mut self,
        keyexpr: &str,
        msg: Vec<u8>,
        robot: &ParticipantId,
        applied: bool,
    ) -> Result<Sample, LinkError> {
        Ok(self.keyring.open_sample(keyexpr, msg, robot, applied)?)
    }

    pub fn history_query(
        &mut self,
        keyexpr: &str,
        query: HistoryQuery,
    ) -> Result<(u64, Vec<u8>), LinkError> {
        let request_id = self.last_history + 1;
        let query = HistoryQuery {
            request_id,
            ..query
        };
        let sealed = self.up.seal(
            Kind::HistoryQuery,
            keyexpr,
            &codec::encode_history_query(&query),
        )?;
        self.last_history = request_id;
        Ok((request_id, sealed))
    }

    /// The host's page under `k_down`, or an event stream's last sample under the stream's key.
    pub fn history_page(
        &mut self,
        history_key: &str,
        data_key: &str,
        mut msg: Vec<u8>,
        request_id: u64,
        robot: &ParticipantId,
    ) -> Result<SampleBatch, LinkError> {
        let kind = Header::parse(&msg)?.kind;
        if matches!(kind, Kind::Sample | Kind::Applied) {
            let sample = self.open_sample(data_key, msg, robot, kind == Kind::Applied)?;
            return Ok(SampleBatch {
                channel: sample.channel,
                epoch: sample.epoch,
                publish_ns: sample.publish_ns,
                samples: vec![SampleMeta {
                    seq: sample.seq,
                    capture_ns: sample.capture_ns,
                    tick: sample.tick,
                    applied: sample.applied,
                }],
                payload: sample.payload,
                truncated: false,
                gaps: Vec::new(),
                request_id,
            });
        }
        let opened = self.down.open(history_key, &mut msg)?;
        if opened.header.kind != Kind::HistoryPage {
            return Err(OpenError::WrongKind(opened.header.kind).into());
        }
        let end = msg.len() - TAG_LEN;
        let page = codec::decode_batch(Bytes::from(msg).slice(HEADER_LEN..end))?;
        if page.request_id != request_id {
            return Err(LinkError::OtherQuery(page.request_id));
        }
        Ok(page)
    }

    /// Integrity only. Without the key this generation isn't attached any more, and only the
    /// robot's own stop is left.
    pub fn estop_signal(
        &mut self,
        keyexpr: &str,
        signal: &EstopSignal,
    ) -> Result<Vec<u8>, LinkError> {
        Ok(self.keyring.seal_estop(keyexpr, signal)?)
    }

    /// The sender is named by the key path and checked against its `k_estop`.
    pub fn open_estop_signal(
        &mut self,
        keyexpr: &str,
        msg: Vec<u8>,
    ) -> Result<(ParticipantId, EstopSignal), LinkError> {
        let by = keyexpr
            .rsplit_once("/estop/")
            .and_then(|(_, id)| ParticipantId::new(id).ok())
            .ok_or(KeyError::Scope("not an e-stop key path"))?;
        let signal = self.keyring.open_estop(keyexpr, msg, &by)?;
        Ok((by, signal))
    }

    pub fn accept(&self) -> &HandshakeAccept {
        &self.accept
    }

    /// Each subscriber keeps its own last `seq`.
    pub fn host_verifier(&self) -> SignedReceiver {
        self.host.clone()
    }

    pub fn request(
        &mut self,
        keyexpr: &str,
        epoch: Option<Epoch>,
        command: &Command,
    ) -> Result<(u64, Vec<u8>), LinkError> {
        let id = self.last_request + 1;
        if let Some(&oldest) = self.unanswered.first()
            && id >= oldest + REQUEST_WINDOW
        {
            return Err(LinkError::Outstanding(oldest));
        }
        let sealed = self.resend(keyexpr, id, epoch, command)?;
        self.last_request = id;
        self.unanswered.insert(id);
        Ok((id, sealed))
    }

    pub fn unanswered(&self, request_id: u64) -> bool {
        self.unanswered.contains(&request_id)
    }

    /// Under a fresh `seq`: the host answers a retry from its reply cache.
    pub fn resend(
        &mut self,
        keyexpr: &str,
        request_id: u64,
        epoch: Option<Epoch>,
        command: &Command,
    ) -> Result<Vec<u8>, LinkError> {
        let request = Request {
            from: self.participant.clone(),
            epoch,
            request_id,
            command: command.clone(),
        };
        Ok(self
            .up
            .seal(Kind::CtlRequest, keyexpr, &codec::encode_request(&request))?)
    }

    pub fn reply(
        &mut self,
        keyexpr: &str,
        msg: &mut [u8],
        request_id: u64,
        now_ns: i64,
    ) -> Result<ReplyOutcome, LinkError> {
        let plain = codec::decode_reply(msg);
        match self.down.open(keyexpr, msg) {
            Ok(opened) => {
                let reply = codec::decode_reply(opened.body)?;
                self.unanswered.remove(&reply.request_id);
                Ok(if reply.request_id == request_id {
                    for key in &reply.keys {
                        self.keyring.install(key, now_ns);
                    }
                    self.keyring.observe(&reply.state, now_ns);
                    ReplyOutcome::Answer(Box::new(reply))
                } else {
                    ReplyOutcome::Other(reply.request_id)
                })
            }
            Err(err) => match plain {
                Ok(CtlReply {
                    result: Err(refusal),
                    ..
                }) if refusal.status == CtlStatus::Unauthenticated => {
                    Ok(ReplyOutcome::Hint(refusal))
                }
                _ => Err(err.into()),
            },
        }
    }

    /// Never calls the state's decoder, so a board that only takes views doesn't link it.
    pub fn reply_view(
        &mut self,
        keyexpr: &str,
        msg: &mut [u8],
        request_id: u64,
        now_ns: i64,
    ) -> Result<ReplyOutcome<ViewReply>, LinkError> {
        let mut view = DeviceView::empty(self.participant.clone());
        Ok(
            match self.reply_view_into(keyexpr, msg, request_id, now_ns, &mut view, true)? {
                ReplyOutcome::Answer(answer) => {
                    let (mut reply, carried) = *answer;
                    if carried {
                        self.keyring.observe(&view, now_ns);
                    }
                    reply.view = carried.then_some(view);
                    ReplyOutcome::Answer(Box::new(reply))
                }
                ReplyOutcome::Other(id) => ReplyOutcome::Other(id),
                ReplyOutcome::Hint(refusal) => ReplyOutcome::Hint(refusal),
            },
        )
    }

    /// Installs the answer's keys; observing the view is the caller's to do. After an error `into`
    /// is unspecified.
    pub fn reply_view_into(
        &mut self,
        keyexpr: &str,
        msg: &mut [u8],
        request_id: u64,
        now_ns: i64,
        into: &mut DeviceView,
        parts: bool,
    ) -> Result<ReplyOutcome<(ViewReply, bool)>, LinkError> {
        let refused = unauthenticated_refusal(msg);
        match self.down.open(keyexpr, msg) {
            Ok(opened) => {
                let (reply, carried) = codec::decode_view_reply_into(opened.body, into, parts)?;
                self.unanswered.remove(&reply.request_id);
                Ok(if reply.request_id == request_id {
                    for key in &reply.keys {
                        self.keyring.install(key, now_ns);
                    }
                    ReplyOutcome::Answer(Box::new((reply, carried)))
                } else {
                    ReplyOutcome::Other(reply.request_id)
                })
            }
            Err(err) => refused.map_or(Err(err.into()), |r| Ok(ReplyOutcome::Hint(r))),
        }
    }

    pub fn heartbeat(
        &mut self,
        keyexpr: &str,
        heartbeat: &Heartbeat,
    ) -> Result<Vec<u8>, LinkError> {
        Ok(self.up.seal(
            Kind::Heartbeat,
            keyexpr,
            &codec::encode_heartbeat(heartbeat),
        )?)
    }

    /// Only the robot and the host hold `k_up`: the host sends its datagrams to wherever a probe
    /// that opened came from.
    pub fn datagram_probe(&mut self, keyexpr: &str) -> Result<Vec<u8>, LinkError> {
        Ok(self.up.seal(Kind::DatagramProbe, keyexpr, &[])?)
    }

    pub fn report(
        &mut self,
        keyexpr: &str,
        report: &crate::wire::ParticipantReport,
    ) -> Result<Vec<u8>, LinkError> {
        Ok(self.up.seal(
            Kind::ParticipantReport,
            keyexpr,
            &codec::encode_report(report),
        )?)
    }

    pub fn echo(&mut self, keyexpr: &str, msg: &mut [u8]) -> Result<HeartbeatEcho, LinkError> {
        Ok(codec::decode_echo(self.down.open(keyexpr, msg)?.body)?)
    }

    pub fn state(&mut self, keyexpr: &str, msg: &[u8]) -> Result<AuthoritySnapshot, LinkError> {
        open_state(&mut self.host, keyexpr, msg)
    }

    pub fn open_view(&mut self, keyexpr: &str, msg: &[u8]) -> Result<DeviceView, LinkError> {
        open_view(&mut self.host, keyexpr, msg)
    }

    /// Allocates nothing once `into` has held a view of the same members. Checking that it is newer
    /// than the view held is the caller's; after an error `into` is unspecified.
    pub fn open_sealed_view_into(
        &mut self,
        keyexpr: &str,
        msg: &mut [u8],
        into: &mut DeviceView,
    ) -> Result<(), LinkError> {
        let opened = self.down.open(keyexpr, msg)?;
        if opened.header.kind != Kind::DeviceView {
            return Err(OpenError::WrongKind(opened.header.kind).into());
        }
        codec::decode_view_into(opened.body, into, false)?;
        self.own_view(into)
    }

    fn own_view(&self, view: &DeviceView) -> Result<(), LinkError> {
        if view.robot != self.participant || view.generation != self.accept.generation {
            return Err(WireError::unread(
                "device view",
                Unread::Malformed("another robot's or generation's"),
            )
            .into());
        }
        Ok(())
    }
}
