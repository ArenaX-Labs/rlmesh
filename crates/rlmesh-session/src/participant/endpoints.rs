use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::wire::{Epoch, HistoryQuery, HostHealth, Lease, ParticipantId, SampleBatch, StreamSpec};
use rlmesh_protocol::auth;
use tokio::sync::watch;
use tracing::debug;

use crate::chunk::ChunkPublisher;
use crate::error::SessionError;
use crate::media::ImagePublisher;
use crate::participant::sealer::Sealer;
use crate::participant::{Participant, lock};
use crate::sample::{
    SamplePublisher, SampleSubscriber, SubscribeContext, SubscribeOptions, fetch_history,
};

impl Participant {
    pub fn sealer(&self) -> Sealer {
        self.shared.sealer()
    }

    pub async fn publisher(&self, path: &str) -> Result<SamplePublisher, SessionError> {
        let part = self.own_part(path)?;
        let stream = part.stream().map_err(|reason| SessionError::WrongChannel {
            part: part.qualified(),
            reason,
        })?;
        self.stream_publisher(stream).await
    }

    pub async fn stream_publisher(
        &self,
        stream: StreamSpec,
    ) -> Result<SamplePublisher, SessionError> {
        if stream.owner != self.shared.id {
            return Err(SessionError::WrongChannel {
                part: stream.qualified(),
                reason: format!("published by {}, not {}", stream.owner, self.shared.id),
            });
        }
        let key = self.shared.keys.data(&stream.owner, &stream.path);
        let history_key = self.shared.keys.history(&stream.owner, &stream.path);
        let ceiling_hz = if stream.applied {
            None
        } else {
            self.shared
                .view
                .borrow()
                .as_ref()
                .and_then(|v| v.part(stream.channel))
                .and_then(|p| p.send_policy().hz)
        };
        let channel = stream.channel;
        let publisher = SamplePublisher::declare(
            &self.shared.transport,
            key,
            history_key,
            stream,
            self.shared.clock_mode(),
            ceiling_hz,
            self.shared.epoch.clone(),
            self.shared.clock.clone(),
            self.shared.sealer(),
        )
        .await?;
        if let Ok(mut outlets) = self.shared.outlets.lock() {
            outlets
                .entry(channel)
                .or_default()
                .push(Arc::downgrade(publisher.outlet()));
        }
        self.shared.demand_wake.notify_one();
        Ok(publisher)
    }

    pub async fn image_publisher(&self, path: &str) -> Result<ImagePublisher, SessionError> {
        let part = self.own_part(path)?;
        let budget = part.send_policy().max_mbps.map(|mbps| (mbps * 1e6) as u64);
        ImagePublisher::new(self.publisher(path).await?, budget)
    }

    pub async fn subscribe(
        &self,
        robot: &ParticipantId,
        path: &str,
        options: SubscribeOptions,
    ) -> Result<SampleSubscriber, SessionError> {
        let part = self.part(robot, path)?;
        let stream = part.stream().map_err(|reason| SessionError::WrongChannel {
            part: part.qualified(),
            reason,
        })?;
        self.subscribe_stream(stream, options).await
    }

    pub async fn subscribe_applied(
        &self,
        robot: &ParticipantId,
        path: &str,
        options: SubscribeOptions,
    ) -> Result<SampleSubscriber, SessionError> {
        let part = self.part(robot, path)?;
        let stream = part
            .applied_stream()
            .ok_or_else(|| SessionError::WrongChannel {
                part: part.qualified(),
                reason: "not a commandable part".into(),
            })?
            .map_err(|reason| SessionError::WrongChannel {
                part: part.qualified(),
                reason,
            })?;
        self.subscribe_stream(stream, options).await
    }

    pub async fn subscribe_stream(
        &self,
        stream: StreamSpec,
        options: SubscribeOptions,
    ) -> Result<SampleSubscriber, SessionError> {
        let ctx = SubscribeContext {
            key: self.shared.keys.data(&stream.owner, &stream.path),
            keys: self.shared.keys.clone(),
            seen: self.shared.seen(stream.channel),
            spec: stream,
            me: self.shared.id.clone(),
            clock: self.shared.clock.clone(),
            view: self.shared.view.subscribe(),
            history_timeout: self.shared.history_timeout,
            sealer: self.shared.sealer(),
        };
        SampleSubscriber::declare(&self.shared.transport, ctx, options).await
    }

    pub async fn query_history(
        &self,
        stream: &StreamSpec,
        query: HistoryQuery,
    ) -> Result<Vec<SampleBatch>, SessionError> {
        fetch_history(
            &self.shared.transport,
            &self.shared.sealer(),
            stream,
            &self.shared.keys,
            query,
            self.shared.history_timeout,
        )
        .await
    }

    /// Fenced to the view's current epoch.
    pub async fn chunk_publisher(&self, lease: &Lease) -> Result<ChunkPublisher, SessionError> {
        let part = self.part_by_id(lease.channel)?;
        let key = self.shared.keys.commands(&part.owner, part.path.as_str());
        let epoch = Epoch(self.shared.epoch.load(Ordering::Relaxed));
        ChunkPublisher::declare(
            &self.shared.transport,
            key,
            part,
            self.shared.id.clone(),
            lease,
            epoch,
            self.shared.clock_mode(),
            self.shared.clock.clone(),
            self.shared.sealer(),
        )
        .await
    }

    /// On the transport's callback thread. What the host did not sign is dropped.
    pub async fn host_health(
        &self,
        on_health: impl Fn(HostHealth) + Send + Sync + 'static,
    ) -> Result<HealthSubscription, SessionError> {
        let verifier = Mutex::new(self.host_verifier().ok_or(SessionError::Closed)?);
        let key = self.shared.keys.host_health();
        let subscriber = self
            .shared
            .transport
            .control()
            .declare_subscriber(key.clone())
            .callback(move |sample| {
                let bytes = sample.payload().to_bytes();
                // `on_health` runs under the lock, so that it gets the messages in order.
                match auth::open_health(&mut lock(&verifier), &key, &bytes) {
                    Ok(health) => on_health(health),
                    Err(err) => debug!(%err, "host health dropped"),
                }
            })
            .await?;
        Ok(HealthSubscription {
            _subscriber: subscriber,
        })
    }
}

pub struct HealthSubscription {
    _subscriber: zenoh::pubsub::Subscriber<()>,
}

pub(crate) struct HealthWatch {
    latest: watch::Receiver<Option<Arc<HostHealth>>>,
    _subscription: HealthSubscription,
}

impl Participant {
    /// The first call subscribes, and waits for the host's first publication.
    pub async fn health(&self, timeout: Duration) -> Result<Arc<HostHealth>, SessionError> {
        let mut latest = self.health_watch().await?.latest.clone();
        let current = latest.borrow_and_update().clone();
        if let Some(health) = current {
            return Ok(health);
        }
        self.wait_health(&mut latest, timeout).await
    }

    pub async fn next_health(&self, timeout: Duration) -> Result<Arc<HostHealth>, SessionError> {
        let mut latest = self.health_watch().await?.latest.clone();
        latest.mark_unchanged();
        self.wait_health(&mut latest, timeout).await
    }

    async fn health_watch(&self) -> Result<&HealthWatch, SessionError> {
        self.health_watch
            .get_or_try_init(|| async {
                let (tx, latest) = watch::channel(None);
                let subscription = self
                    .host_health(move |health| {
                        tx.send_replace(Some(Arc::new(health)));
                    })
                    .await?;
                Ok(HealthWatch {
                    latest,
                    _subscription: subscription,
                })
            })
            .await
    }

    async fn wait_health(
        &self,
        latest: &mut watch::Receiver<Option<Arc<HostHealth>>>,
        timeout: Duration,
    ) -> Result<Arc<HostHealth>, SessionError> {
        let waited = tokio::time::timeout(timeout, async {
            loop {
                if latest.changed().await.is_err() {
                    return Err(SessionError::Closed);
                }
                if let Some(health) = latest.borrow_and_update().clone() {
                    return Ok(health);
                }
            }
        })
        .await;
        waited.unwrap_or_else(|_| {
            Err(SessionError::Timeout(
                timeout,
                "the session host's health (published once a second)".into(),
            ))
        })
    }
}
