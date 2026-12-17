//! The driver side's way to a served model ([`ModelLink`]), a served model's
//! placed address ([`ModelBinding`]), and a driver's connection to it.

use std::sync::Arc;
use std::time::Duration;

use rlmesh_session::address::{Address, LEASE_GRACE, Placed, SessionAddress, place};
use rlmesh_session::segments::Segments;
use rlmesh_session::transport::{Transport, payload_bytes, segmented_payload};
use rlmesh_session::wire::codec::{decode_model_reply, encode_model_request_into};
use rlmesh_session::wire::{
    EndpointTiming, ModelReply, ModelRequest, ParticipantId, PriorityClass, Role,
};
use rlmesh_session::{Participant, SessionError};
use tokio_util::sync::CancellationToken;
use zenoh::qos::{CongestionControl, Priority};
use zenoh::query::ConsolidationMode;

use super::joins::{Joins, answer_in};
use super::{ModelService, PROBE};
use crate::lockstep::error::GymError;
use crate::lockstep::session::{lockstep_transport, serve_while_hosted};
use crate::model::handler::ModelHandler;

/// How long a model query waits when the request sets no deadline.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);

/// The driver side's way to a served model: queries on `m/{model}`.
#[derive(Clone)]
pub struct ModelLink {
    session: Transport,
    key: String,
}

impl ModelLink {
    /// Waits until the model answers, probing every 20 ms for up to
    /// `timeout`.
    pub async fn wait_ready(&self, timeout: Duration) -> Result<(), GymError> {
        let deadline = tokio::time::Instant::now() + timeout;
        let selector = format!("{}?{PROBE}", self.key);
        loop {
            let replies = self
                .session
                .control()
                .get(&selector)
                .consolidation(ConsolidationMode::None)
                .timeout(Duration::from_millis(500))
                .await
                .map_err(|e| GymError::Closed(e.to_string()))?;
            if let Ok(reply) = replies.recv_async().await
                && reply.result().is_ok()
            {
                return Ok(());
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(GymError::Timeout(timeout));
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    /// Sends one request and waits for its reply and what the model
    /// measured answering it.
    pub async fn call(
        &self,
        request: &ModelRequest,
        timeout: Option<Duration>,
    ) -> Result<(ModelReply, Option<EndpointTiming>), GymError> {
        let timeout = timeout.unwrap_or(DEFAULT_TIMEOUT);
        let started = tokio::time::Instant::now();
        let mut encoded = Segments::new();
        encode_model_request_into(request, &mut encoded);
        let replies = self
            .session
            .control()
            .get(&self.key)
            .payload(segmented_payload(encoded.finish()))
            .consolidation(ConsolidationMode::None)
            .priority(Priority::RealTime)
            .congestion_control(CongestionControl::Block)
            .express(true)
            .timeout(timeout)
            .await
            .map_err(|e| GymError::Closed(e.to_string()))?;
        // Replies ending before the timeout mean the server went away mid-request; at the timeout Zenoh answers its own error.
        let ended = || {
            if started.elapsed() + crate::lockstep::exchange::ENDED_EARLY < timeout {
                GymError::Closed(
                    "the served model went away before it answered: its server exited, left \
                     the session, or the link to it was lost"
                        .to_owned(),
                )
            } else {
                GymError::Timeout(timeout)
            }
        };
        let reply = replies.recv_async().await.map_err(|_| ended())?;
        match reply.result() {
            Ok(sample) => Ok(decode_model_reply(payload_bytes(sample.payload()))?),
            Err(_) => Err(ended()),
        }
    }
}

/// A served model's participant address, its session placed.
pub struct ModelBinding {
    session: SessionAddress,
    name: ParticipantId,
    placed: Placed,
    requested: String,
}

impl std::fmt::Display for ModelBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.session, self.name)
    }
}

impl ModelBinding {
    /// Places the session of the participant address `address` (the
    /// model's name is its participant) by the hosting rule.
    pub async fn bind(address: &str) -> Result<Self, GymError> {
        let parsed = Address::participant(address).map_err(|e| GymError::Config(e.to_string()))?;
        let name = ParticipantId::new(parsed.participant.clone().unwrap_or_default())
            .map_err(|e| GymError::Config(e.to_string()))?;
        let placed = place(&parsed, LEASE_GRACE).await?;
        Ok(Self {
            session: placed.address.clone(),
            name,
            placed,
            requested: address.to_owned(),
        })
    }

    /// The full address drivers reach the model at: an invite, key
    /// included ([`SessionAddress::invite`]).
    pub fn address(&self) -> String {
        self.session.participant_invite(self.name.as_str())
    }

    /// Joins the session as the model and answers `service` until
    /// `shutdown` fires, then closes it, waiting up to `timeout` (also the
    /// join's) for its accepted requests. The session's host stops either
    /// way.
    pub async fn serve<H: ModelHandler + 'static>(
        self,
        service: Arc<ModelService<H>>,
        timeout: Duration,
        shutdown: CancellationToken,
    ) -> Result<(), GymError> {
        let result = self.serve_inner(&service, timeout, shutdown).await;
        let closed = service.close(timeout).await;
        let mut placed = self.placed;
        let _ = placed.close().await;
        result?;
        closed.map_err(|e| GymError::Config(e.to_string()))
    }

    async fn serve_inner<H: ModelHandler + 'static>(
        &self,
        service: &Arc<ModelService<H>>,
        timeout: Duration,
        shutdown: CancellationToken,
    ) -> Result<(), GymError> {
        let participant: Participant = self
            .session
            .join_declaring(
                self.name.as_str(),
                vec![Role::Controller],
                PriorityClass::Model,
                timeout,
                service.workflow_edition.clone(),
            )
            .await?;
        service.serving_as(self.name.as_str(), self.address());
        let ready = crate::binding::Announce::from_env(&self.requested);
        let host = (!self.placed.hosts()).then(|| (participant.host_present(), self.session.base));
        serve_while_hosted(host, &shutdown, |stop| {
            let joins = Arc::new(Joins {
                name: self.name.clone(),
                service: Arc::clone(service),
                timeout,
                shutdown: stop.clone(),
                sessions: std::sync::Mutex::default(),
            });
            answer_in(joins, participant, self.session.clone(), stop, Some(ready))
        })
        .await
    }
}

/// A driver's connection to a served model: its participant in the
/// model's session (or the session it invited the model into), and the
/// link.
pub struct ModelConnection {
    /// The link to the model.
    pub link: ModelLink,
    model: ParticipantId,
    participant: Participant,
    lockstep: Option<Transport>,
    own: Option<SessionAddress>,
    invited: Option<String>,
}

impl ModelConnection {
    /// Connects to the model at the participant address `address`: joins
    /// its session as `id` (never hosting it: the model's process does)
    pub async fn connect(address: &str, id: &str, timeout: Duration) -> Result<Self, GymError> {
        let parsed = Address::participant(address).map_err(|e| GymError::Config(e.to_string()))?;
        let model = ParticipantId::new(parsed.participant.clone().unwrap_or_default())
            .map_err(|e| GymError::Config(e.to_string()))?;
        let own = parsed.joining()?;
        let mut connection = Self::join(&own, &model, id, timeout).await?;
        connection.own = Some(own);
        Ok(connection)
    }

    /// Invites the model this connects to into `session` (a session
    /// address, which this driver runs in) and connects to it there,
    /// leaving the model's own session, so predicts stay in `session`. It is
    /// refused when the model can't reach `session`.
    pub async fn invite(
        self,
        session: &str,
        id: &str,
        timeout: Duration,
    ) -> Result<Self, GymError> {
        let model = self.model.clone();
        let request = ModelRequest::Join {
            session: session.to_string(),
        };
        let invited = self.link.call(&request, Some(timeout)).await;
        self.close().await;
        match invited? {
            (ModelReply::Done, _) => {}
            (ModelReply::Fault(fault), _) if fault.code == "UNAVAILABLE" => {
                return Err(GymError::Unreachable(fault.message));
            }
            (ModelReply::Fault(fault), _) => return Err(GymError::Config(fault.message)),
            (other, _) => {
                return Err(GymError::Malformed(format!(
                    "a model answered an invitation with {other:?}"
                )));
            }
        }
        let address: SessionAddress = session.parse()?;
        let mut connection = Self::join(&address, &model, id, timeout).await?;
        connection.invited = Some(session.to_string());
        Ok(connection)
    }

    async fn join(
        session: &SessionAddress,
        model: &ParticipantId,
        id: &str,
        timeout: Duration,
    ) -> Result<Self, GymError> {
        let participant = session
            .join(id, vec![Role::Controller], PriorityClass::Model, timeout)
            .await?;
        let link = ModelLink {
            session: lockstep_transport(participant.transport(), session).await?,
            key: participant.keys().model(model),
        };
        link.wait_ready(timeout).await.map_err(|err| match err {
            GymError::Timeout(_) => GymError::Session(SessionError::Timeout(
                timeout,
                format!("model {model} to answer at {session}/{model}"),
            )),
            other => other,
        })?;
        let mut roster = participant.watch();
        tokio::time::timeout(
            timeout,
            roster.wait_for(|snapshot| {
                snapshot
                    .as_ref()
                    .is_some_and(|s| s.roster.iter().any(|p| p.id == *model))
            }),
        )
        .await
        .map_err(|_| {
            GymError::Session(SessionError::Timeout(
                timeout,
                format!("model {model} to appear in the roster at {session}"),
            ))
        })?
        .map_err(|_| GymError::Closed("the session closed before the model appeared".into()))?;
        drop(roster);
        let lockstep = crate::lockstep::session::owns_links(participant.transport())
            .then(|| link.session.clone());
        Ok(Self {
            link,
            model: model.clone(),
            participant,
            lockstep,
            own: None,
            invited: None,
        })
    }

    /// Whether the model answers in `session` (a session address): its own
    /// session, which it needs no invitation into.
    pub fn answers_in(&self, session: &str) -> bool {
        let Some(own) = &self.own else {
            return false;
        };
        session
            .parse::<SessionAddress>()
            .is_ok_and(|session| session.base == own.base && session.session == own.session)
    }

    /// The workflow edition the model declared in its session, from the
    /// roster; `None` when it declared none.
    pub fn workflow_edition(&self) -> Option<String> {
        let snapshot = self.participant.watch().borrow().clone()?;
        let model = snapshot.roster.into_iter().find(|p| p.id == self.model)?;
        Some(model.workflow_edition).filter(|edition| !edition.is_empty())
    }

    /// Leaves the model's session (asking an invited model to leave it).
    pub async fn close(self) {
        if let Some(session) = &self.invited {
            let leave = ModelRequest::Leave {
                session: session.clone(),
            };
            if let Err(err) = self.link.call(&leave, Some(Duration::from_secs(5))).await {
                tracing::debug!(%err, "model client: leave");
            }
        }
        if let Err(err) = self.participant.detach().await {
            tracing::debug!(%err, "model client: detach");
        }
        if let Some(lockstep) = self.lockstep {
            let _ = lockstep.close().await;
        }
    }
}
