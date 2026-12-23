use std::sync::atomic::{AtomicU64, Ordering};

use rlmesh_session::channel::core::{
    Address as ChannelAddress, ChannelClient, ClientConfig, ClientHandshake, Clients, Incoming,
    ServerConfig,
};
use rlmesh_session::crypto::{Security, StaticKeypair};
use rlmesh_session::host::OsRng;
use rlmesh_session::transport::{
    Transport, TransportConfig, TransportTuning, free_local_tcp_endpoints,
};
use rlmesh_session::wire::channel::{ChannelOp, ChannelRequest};
use rlmesh_session::wire::codec::encode_channel_request;
use rlmesh_session::wire::{
    ModelEpisode, ModelGroup, ModelResolve, ParticipantId, SessionId, TenantId,
};
use rlmesh_spaces::leaves::encode_leaf_slab;
use rlmesh_spaces::{
    AutoresetMode, BoxBounds, BoxSpec, DType, EnvContract, SpaceKind, SpaceSpec, SpaceValue,
    Tensor, UniformBounds,
};
use zenoh::query::ConsolidationMode;

use super::*;
use crate::model::types::ModelObservation;

const MARKER: &[u8; 32] = b"plain-model-request-marker-0042!";

fn space() -> SpaceSpec {
    SpaceSpec {
        shape: vec![32],
        dtype: DType::Uint8,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::Uniform(UniformBounds {
                low: 0.0,
                high: 255.0,
            })),
        })),
    }
}

fn contract() -> EnvContract {
    EnvContract {
        id: "Marker-v0".into(),
        action_space: Some(space()),
        observation_space: Some(space()),
        metadata: None,
        render_mode: String::new(),
        num_envs: 1,
        autoreset_mode: AutoresetMode::Disabled,
    }
}

#[derive(Clone, Default)]
struct Echo {
    predicts: Arc<AtomicU64>,
}

#[async_trait::async_trait]
impl ModelHandler for Echo {
    async fn predict(
        &mut self,
        observation: ModelObservation,
    ) -> crate::Result<Vec<rlmesh_spaces::SpaceValue>> {
        self.predicts.fetch_add(1, Ordering::SeqCst);
        observation.decoded_lanes()
    }
}

fn resolve() -> Operation {
    Operation::Model(ModelRequest::Resolve(ModelResolve {
        route: "a".into(),
        contract_json: crate::lockstep::map::contract_to_json(&contract()).to_string(),
        replan_every: 1,
        delivers_history: false,
        reads_advisories: false,
    }))
}

fn predict() -> Operation {
    let row = SpaceValue::Box(Tensor::from_vec(MARKER.to_vec(), vec![32], DType::Uint8).unwrap());
    Operation::Model(ModelRequest::Predict(vec![ModelGroup {
        route: "a".into(),
        episodes: vec![ModelEpisode {
            id: "a-0".into(),
            seed: Some(0),
        }],
        observation: encode_leaf_slab(&[row], &space()).unwrap(),
        history: Vec::new(),
        step: Some(0),
        starts: Vec::new(),
    }]))
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

struct Wire {
    session: zenoh::Session,
    core: ChannelClient,
    key: String,
    started: std::time::Instant,
    model: Arc<PairModel>,
    predicts: Arc<AtomicU64>,
    _ready: watch::Sender<Phase>,
    _serving: Serving,
    _transports: (Transport, Transport),
}

impl Wire {
    async fn open(security: Security) -> Self {
        let name = ParticipantId::new("policy").unwrap();
        let address = ChannelAddress {
            tenant: TenantId::new("local").unwrap(),
            session: SessionId::named("wire"),
            server: name,
            kind: ServerKind::Model,
        };
        let handler = Echo::default();
        let predicts = handler.predicts.clone();
        let service = Arc::new(ModelService::new(handler, String::new()));
        let answering: Answering = Arc::new(move |request| {
            let service = Arc::clone(&service);
            Box::pin(async move { service.answer(request).await })
        });
        let (ready, rx) = watch::channel(Phase::Serving(answering));
        let model = Arc::new(PairModel {
            ready: rx,
            order: tokio::sync::RwLock::new(()),
            requests: AtomicU64::new(0),
            routes: std::sync::Mutex::default(),
            resolved: tokio::sync::Notify::new(),
            abandoned: watch::Sender::new(0),
        });

        let endpoint = free_local_tcp_endpoints(1).unwrap().remove(0);
        let server = Transport::open(&TransportConfig::shared(&[&endpoint], &[]))
            .await
            .unwrap();
        let server_key = StaticKeypair::generate(&mut OsRng).unwrap();
        let client_key = StaticKeypair::generate(&mut OsRng).unwrap();
        let mut config =
            ServerConfig::new(address.clone(), Clients::Only(vec![*client_key.public()]));
        config.security = security;
        let serving = Serving::start(
            &server,
            server_key.clone(),
            config,
            PairHandler(Arc::clone(&model)),
        )
        .await
        .unwrap();
        let client = Transport::open(&TransportConfig::shared(&[], &[&endpoint]).with_tuning(
            TransportTuning {
                client: true,
                ..TransportTuning::default()
            },
        ))
        .await
        .unwrap();
        let session = client.control().clone();
        let started = std::time::Instant::now();
        let (handshake, msg1) = ClientHandshake::start(
            &mut OsRng,
            &client_key,
            server_key.public(),
            ClientConfig::new(address.clone(), ParticipantId::new("driver").unwrap()),
        )
        .unwrap();
        let accepted = ask(&session, &address.handshake_key(), msg1, LONG).await;
        let now = u64::try_from(started.elapsed().as_nanos()).unwrap();
        let core = handshake.finish(&accepted[0], now).unwrap();
        let key = core.request_key().to_string();
        let mut wire = Self {
            session,
            core,
            key,
            started,
            model,
            predicts,
            _ready: ready,
            _serving: serving,
            _transports: (server, client),
        };
        let hello = wire.core.hello(wire.now()).unwrap();
        for reply in wire.ask(hello.message, LONG).await {
            wire.core.open(reply, wire.now()).unwrap();
        }
        assert!(wire.core.is_open());
        wire
    }

    fn now(&self) -> u64 {
        u64::try_from(self.started.elapsed().as_nanos()).unwrap()
    }

    async fn ask(&self, message: Vec<u8>, within: Duration) -> Vec<Vec<u8>> {
        ask(&self.session, &self.key, message, within).await
    }

    fn last(&mut self, replies: Vec<Vec<u8>>) -> Option<Result<Answer, CtlError>> {
        let mut answered = None;
        for reply in replies {
            if let Incoming::Reply {
                result, last: true, ..
            } = self.core.open(reply, self.now()).unwrap()
            {
                answered = Some(result);
            }
        }
        answered
    }
}

const LONG: Duration = Duration::from_secs(10);
const SHORT: Duration = Duration::from_millis(500);

async fn ask(
    session: &zenoh::Session,
    key: &str,
    message: Vec<u8>,
    within: Duration,
) -> Vec<Vec<u8>> {
    let replies = session
        .get(key)
        .payload(message)
        .consolidation(ConsolidationMode::None)
        .timeout(within)
        .await
        .unwrap();
    let mut out = Vec::new();
    while let Ok(reply) = replies.recv_async().await {
        if let Ok(sample) = reply.result() {
            out.push(sample.payload().to_bytes().into_owned());
        }
    }
    out
}

fn predicted(answer: Option<Result<Answer, CtlError>>) -> Vec<u8> {
    let Some(Ok(Answer::Model(reply, timing))) = answer else {
        panic!("a model answer: {answer:?}");
    };
    assert!(timing.is_some_and(|t| t.total_ns.is_some()));
    let ModelReply::Predicted(outcomes) = *reply else {
        panic!("a predict reply: {reply:?}");
    };
    let frames = outcomes.into_iter().next().unwrap().unwrap();
    frames[0].iter().flat_map(|b| b.to_vec()).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_request_and_its_reply_are_sealed_on_the_wire() {
    for security in [Security::Mac, Security::Seal] {
        let mut wire = Wire::open(security).await;
        let resolve = wire.core.request(resolve(), wire.now()).unwrap();
        let replies = wire.ask(resolve.message, LONG).await;
        assert!(matches!(wire.last(replies), Some(Ok(Answer::Model(..)))));

        let plain = encode_channel_request(&ChannelRequest::new(2, ChannelOp::Call(predict())));
        assert!(contains(&plain, MARKER));
        let ran = wire.model.requests.load(Ordering::SeqCst);
        assert!(
            wire.ask(plain.clone(), SHORT).await.is_empty(),
            "{security:?}: a plain model request on m/{{model}} is answered"
        );
        assert_eq!(wire.model.requests.load(Ordering::SeqCst), ran);

        let request = wire.core.request(predict(), wire.now()).unwrap();
        assert_ne!(request.message, plain, "{security:?}");
        assert!(!request.message.starts_with(&plain), "{security:?}");
        let mut forged = request.message.clone();
        let flip = forged
            .windows(MARKER.len())
            .position(|window| window == MARKER)
            .map_or(forged.len() / 2, |at| at + 3);
        forged[flip] ^= 0x01;
        assert!(
            wire.ask(forged, SHORT).await.is_empty(),
            "{security:?}: a request altered on the wire is answered"
        );
        assert_eq!(wire.predicts.load(Ordering::SeqCst), 0, "{security:?}");

        let replies = wire.ask(request.message.clone(), LONG).await;
        assert_eq!(wire.predicts.load(Ordering::SeqCst), 1, "{security:?}");
        let sealed_reply = replies.last().unwrap().clone();
        match security {
            Security::Mac => {
                assert!(contains(&request.message, MARKER), "integrity only");
                assert!(contains(&sealed_reply, MARKER), "integrity only");
            }
            Security::Seal => {
                assert!(
                    !contains(&request.message, MARKER),
                    "the request is encrypted"
                );
                assert!(!contains(&sealed_reply, MARKER), "the reply is encrypted");
            }
        }
        let mut altered = sealed_reply.clone();
        let at = altered.len() - 20;
        altered[at] ^= 0x01;
        assert!(
            wire.core.open(altered, wire.now()).is_err(),
            "{security:?}: an altered reply opens"
        );
        assert_eq!(predicted(wire.last(replies)), MARKER, "{security:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_retried_predict_runs_the_model_once_and_gets_the_first_answer() {
    let mut wire = Wire::open(Security::Mac).await;
    let resolve = wire.core.request(resolve(), wire.now()).unwrap();
    let replies = wire.ask(resolve.message, LONG).await;
    wire.last(replies);

    let request = wire.core.request(predict(), wire.now()).unwrap();
    let lost = wire.ask(request.message, LONG).await;
    assert!(!lost.is_empty(), "the first predict was answered");
    assert_eq!(wire.predicts.load(Ordering::SeqCst), 1);

    let retried = wire.core.retry(request.request_id, wire.now()).unwrap();
    let replies = wire.ask(retried, LONG).await;
    assert_eq!(
        wire.predicts.load(Ordering::SeqCst),
        1,
        "the retry ran nothing"
    );
    assert_eq!(predicted(wire.last(replies)), MARKER, "the first answer");
}

fn absent_model() -> String {
    let endpoint = free_local_tcp_endpoints(1).unwrap().remove(0);
    let port = endpoint.rsplit(':').next().unwrap().to_owned();
    format!("127.0.0.1:{port}/absent")
}

fn dialling(address: &str, policy: &PairPolicy) -> watch::Receiver<Option<Dialled>> {
    match cache().get(&SharedKey::of(address, policy).unwrap()) {
        Some(Cached::Dialling(_, outcome)) => outcome.clone(),
        _ => panic!("no dial to {address} in the cache"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dialler_whose_dial_runs_out_gets_its_timeout_though_it_sees_the_outcome_first() {
    let address = absent_model();
    let policy = PairPolicy::resolve(None, false).unwrap();
    let limit = Duration::from_millis(200);
    let mut dialler = Box::pin(shared(&address, limit, &policy));
    assert!(
        futures::poll!(dialler.as_mut()).is_pending(),
        "the caller starts the dial"
    );
    let mut outcome = dialling(&address, &policy);
    tokio::time::timeout(Duration::from_secs(10), outcome.wait_for(Option::is_some))
        .await
        .expect("the dial ends")
        .map(|_| ())
        .unwrap();
    assert!(
        matches!(&*outcome.borrow(), Some(Err(failed)) if failed.expired),
        "the dial ran out of its limit"
    );

    let failed = dialler.await.err().expect("no model listens there");
    assert!(
        matches!(failed, crate::Error::Timeout(waited, _) if waited == limit),
        "{failed:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_waiter_whose_limit_passed_gets_its_timeout_unless_the_dial_failed_for_a_reason() {
    let policy = PairPolicy::resolve(None, false).unwrap();
    let short = Duration::from_millis(100);
    let ended = |address: &str, failed: Failed| {
        let key = SharedKey::of(address, &policy).unwrap();
        let (done, pending) = watch::channel(None);
        cache().insert(key.clone(), Cached::Dialling(0, pending));
        (done, failed, key)
    };

    let address = "127.0.0.1:9/ran-out";
    let (ran_out, failed, key) = ended(
        address,
        Failed {
            error: crate::Error::Connection("the dial ran out of its dialler's limit".into()),
            expired: true,
        },
    );
    let mut late = Box::pin(shared(address, short, &policy));
    let mut patient = Box::pin(shared(address, Duration::from_secs(60), &policy));
    assert!(futures::poll!(late.as_mut()).is_pending());
    assert!(futures::poll!(patient.as_mut()).is_pending());
    tokio::time::advance(short * 2).await;
    ran_out.send_replace(Some(Err(failed)));
    let late = late.await.err().unwrap();
    assert!(
        matches!(late, crate::Error::Timeout(waited, _) if waited == short),
        "{late:?}"
    );
    let patient = patient.await.err().unwrap();
    assert!(
        matches!(&patient, crate::Error::Connection(why) if why.contains("ran out")),
        "a caller with time left shares the dial's failure: {patient:?}"
    );
    cache().remove(&key);

    let address = "127.0.0.1:9/refused";
    let (refused, failed, key) = ended(
        address,
        Failed {
            error: crate::Error::Protocol("refused by the host".into()),
            expired: false,
        },
    );
    let mut late = Box::pin(shared(address, short, &policy));
    assert!(futures::poll!(late.as_mut()).is_pending());
    tokio::time::advance(short * 2).await;
    refused.send_replace(Some(Err(failed)));
    let late = late.await.err().unwrap();
    assert!(
        matches!(&late, crate::Error::Protocol(why) if why.contains("refused")),
        "a dial's own failure is the better answer: {late:?}"
    );
    cache().remove(&key);
}

#[test]
fn a_dial_tries_again_when_the_route_is_missing_and_not_when_this_process_lacks_something() {
    let io = |why: std::io::Error| channel::Error::Session(SessionError::Io(why));
    // ENETUNREACH, as the system reports it.
    assert!(may_pass(&io(std::io::Error::from_raw_os_error(101))));
    assert!(!may_pass(&io(std::io::Error::other("too many open files"))));
    assert!(!may_pass(&channel::Error::Closed));
}
