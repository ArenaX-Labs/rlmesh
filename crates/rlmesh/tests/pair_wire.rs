//! What a served env and model state on the pair channel, and what a driver refuses there.
//! Some tests set process environment variables, so every test that serves takes one lock.

#![allow(clippy::unwrap_used, clippy::expect_used, unsafe_code)]

mod common;

use std::sync::Arc;

use common::CatalogEnv;
use rlmesh::lockstep::map::{GymEnvInfo, GymMap};
use rlmesh::lockstep::session::GYM_HZ;
use rlmesh::lockstep::{ConnectOptions, GymError, ServeOptions};
use rlmesh_session::channel::{self, Call, DialOptions, ListenOptions, Serving, handler_fn};
use rlmesh_session::wire::{Answer, ClockMode, LockstepDescription, Operation, ServerKind};
use rlmesh_spaces::AutoresetMode;
use tokio_util::sync::CancellationToken;

async fn serve_env(name: &str) -> (String, CancellationToken) {
    let binding = rlmesh::lockstep::bind_env(&format!("127.0.0.1:0/{name}"), false)
        .await
        .unwrap();
    assert!(!binding.is_session());
    let address = binding.address();
    let cancel = CancellationToken::new();
    tokio::spawn(binding.serve(
        Arc::new(CatalogEnv::new(1, AutoresetMode::Disabled, false)),
        ServeOptions::default(),
        cancel.clone(),
    ));
    (address, cancel)
}

fn over_the_wire() -> ConnectOptions {
    ConnectOptions {
        direct: false,
        ..ConnectOptions::default()
    }
}

fn dial() -> DialOptions {
    DialOptions {
        ride: false,
        ..DialOptions::default()
    }
}

/// A pair server that answers a describe with `description` and nothing else.
async fn describing(description: LockstepDescription) -> Serving {
    describing_with(
        description,
        rlmesh_session::wire::version::pair_server_features(ServerKind::Env),
    )
    .await
}

/// [`describing`], stating `supports` in its accept.
async fn describing_with(description: LockstepDescription, supports: Vec<String>) -> Serving {
    describing_as(
        description,
        ListenOptions {
            supports,
            ..ListenOptions::default()
        },
    )
    .await
}

/// [`describing`], listening with `options`.
async fn describing_as(description: LockstepDescription, options: ListenOptions) -> Serving {
    let description = Arc::new(description);
    channel::listen(
        "127.0.0.1:0/eval/odd",
        ServerKind::Env,
        handler_fn(move |call: Call| {
            let description = description.clone();
            async move {
                match call.operation {
                    Operation::EnvDescribe => {
                        Ok(Answer::EnvDescription(Box::new((*description).clone())))
                    }
                    _ => Err(rlmesh_session::wire::CtlError::new(
                        rlmesh_session::wire::CtlStatus::Unsupported,
                        "a describe only",
                    )),
                }
            }
        }),
        options,
    )
    .await
    .unwrap()
}

/// What an env of `lanes` lanes, each observing `bytes` bytes, describes.
fn observing(bytes: i64, lanes: u32) -> LockstepDescription {
    let mut contract = common::echo_contract();
    contract.observation_space = Some(common::boxed(rlmesh_spaces::DType::Uint8, &[bytes]));
    contract.num_envs = lanes;
    let info = GymEnvInfo {
        contract,
        workflow_edition: "2026.12".into(),
        capabilities: Vec::new(),
        driver_defaults: None,
    };
    let robot = rlmesh_session::wire::ParticipantId::new("odd").unwrap();
    let mut map = GymMap::new(info, GYM_HZ).unwrap();
    rlmesh::lockstep::pair::describe(&robot, &mut map).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_driver_takes_the_request_limit_the_server_states() {
    use rlmesh_session::channel::core::DEFAULT_LIMITS;
    let mut limits = DEFAULT_LIMITS;
    limits.max_message_bytes = 1 << 20;
    let options = ListenOptions {
        supports: rlmesh_session::wire::version::pair_server_features(ServerKind::Env),
        limits: Some(limits),
        ..ListenOptions::default()
    };
    let serving = describing_as(observing(4, 1), options).await;
    let env = rlmesh::lockstep::connect(&serving.invite().unwrap(), over_the_wire())
        .await
        .unwrap();
    assert_eq!(env.request_limit(), 1 << 20);
    env.close().await;
    serving.close().await;
}

/// The most memory this process has held, in MiB.
#[cfg(target_os = "linux")]
fn peak_mib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmHWM:")).unwrap();
    line.split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u64>()
        .unwrap()
        / 1024
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_driver_reserves_nothing_for_what_an_env_only_declares() {
    let serving = describing(observing((1 << 30) - 64, 1 << 20)).await;
    let before = peak_mib();
    let env = rlmesh::lockstep::connect(&serving.invite().unwrap(), over_the_wire())
        .await
        .unwrap();
    let held = peak_mib() - before;
    assert!(held < 256, "{held} MiB for 1 PiB declared");
    env.close().await;
    serving.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_env_describes_itself_as_stepped_one_tick_per_request() {
    let (address, cancel) = serve_env("stepped").await;
    let connection = channel::connect(&address, ServerKind::Env, dial())
        .await
        .unwrap();
    let Answer::EnvDescription(description) =
        connection.call(Operation::EnvDescribe).await.unwrap()
    else {
        panic!("not a description");
    };
    assert_eq!(description.clocks, vec![ClockMode::Stepped]);
    assert_eq!(description.chunk_ticks, 1);
    connection.close().await;
    cancel.cancel();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_driver_refuses_an_env_without_the_stepped_clock_naming_both() {
    let serving = describing(LockstepDescription {
        clocks: vec![ClockMode::Wall],
        lanes: 1,
        ..LockstepDescription::default()
    })
    .await;
    let err = rlmesh::lockstep::connect(&serving.invite().unwrap(), over_the_wire())
        .await
        .err()
        .expect("refused");
    let why = err.to_string();
    assert!(matches!(err, GymError::Config(_)), "{err:?}");
    assert!(why.contains("[wall]") && why.contains("stepped"), "{why}");
    serving.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_driver_refuses_by_name_what_a_later_env_needs() {
    let _env = ENV.lock().await;
    let env = LockstepDescription {
        spec_version: 1,
        clocks: vec![ClockMode::Stepped],
        lanes: 1,
        ..LockstepDescription::default()
    };
    let mut part = rlmesh_session::spec::normalise(
        &rlmesh_session::wire::ParticipantId::new("odd").unwrap(),
        1,
        r#"{"wrist/cam": {"kind": "camera", "height": 4, "width": 4, "hz": 10}}"#,
    )
    .unwrap()
    .remove(0);
    part.requires = vec!["replies.several".into(), "frames.zstd".into()];
    for (description, named) in [
        (
            LockstepDescription {
                spec_version: 2,
                ..env.clone()
            },
            "by spec version 2, newer than this driver's 1",
        ),
        (
            LockstepDescription {
                requires: vec!["frames.zstd".into()],
                ..env.clone()
            },
            "requires frames.zstd, which",
        ),
        (
            LockstepDescription {
                parts: vec![part],
                ..env
            },
            "requires frames.zstd for part wrist/cam, which",
        ),
    ] {
        let serving = describing(description).await;
        let err = rlmesh::lockstep::connect(&serving.invite().unwrap(), over_the_wire())
            .await
            .err()
            .expect("refused");
        assert!(matches!(err, GymError::Config(_)), "{err:?}");
        for named in [named, "\"odd\""] {
            assert!(err.to_string().contains(named), "{err}");
        }
        serving.close().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_driver_refuses_an_env_whose_chunk_its_server_cannot_hand_over() {
    let earlier_build = ["env.describe", "replies.several"]
        .map(String::from)
        .to_vec();
    let serving = describing_with(
        LockstepDescription {
            clocks: vec![ClockMode::Stepped],
            chunk_ticks: 16,
            lanes: 1,
            ..LockstepDescription::default()
        },
        earlier_build,
    )
    .await;
    let err = rlmesh::lockstep::connect(&serving.invite().unwrap(), over_the_wire())
        .await
        .err()
        .expect("refused");
    let why = err.to_string();
    assert!(matches!(err, GymError::Config(_)), "{err:?}");
    assert!(
        why.contains("16 at a time") && why.contains("cannot hand them over"),
        "{why}"
    );
    serving.close().await;
}

struct Echo;

#[rlmesh::binding::async_trait]
impl rlmesh::binding::model::ModelHandler for Echo {
    async fn predict(
        &mut self,
        observation: rlmesh::binding::model::ModelObservation,
    ) -> rlmesh::Result<Vec<rlmesh_spaces::SpaceValue>> {
        observation.decoded_lanes()
    }
}

async fn serve_model(name: &str) -> (String, CancellationToken) {
    let binding = rlmesh::lockstep::ModelBinding::bind(&format!("127.0.0.1:0/{name}"))
        .await
        .unwrap();
    let address = binding.address();
    let cancel = CancellationToken::new();
    let service = Arc::new(rlmesh::lockstep::ModelService::new(Echo, String::new()));
    tokio::spawn(binding.serve(service, std::time::Duration::from_secs(10), cancel.clone()));
    (address, cancel)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_env_and_model_state_their_features_and_a_driver_requires_the_env_describe() {
    use rlmesh_session::wire::version::{PAIR_ENV_FEATURES, PAIR_MODEL_FEATURES};
    let (env, stop_env) = serve_env("featured").await;
    let (model, stop_model) = serve_model("policy").await;
    for (address, kind, features) in [
        (&env, ServerKind::Env, PAIR_ENV_FEATURES),
        (&model, ServerKind::Model, PAIR_MODEL_FEATURES),
    ] {
        let connection = channel::connect(address, kind, dial()).await.unwrap();
        assert_eq!(connection.accept().supports, features, "{kind}");
        connection.close().await;
    }
    let Err(lacking) = channel::connect(
        &env,
        ServerKind::Env,
        DialOptions {
            requires: vec!["stream.exchange".into()],
            ..dial()
        },
    )
    .await
    else {
        panic!("a server lacking a required feature was admitted");
    };
    assert!(lacking.to_string().contains("stream.exchange"), "{lacking}");
    rlmesh::lockstep::connect(&env, over_the_wire())
        .await
        .unwrap()
        .close()
        .await;
    stop_env.cancel();
    stop_model.cancel();
}

static ENV: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// A TCP proxy that keeps every byte it carries, both ways.
struct Tap {
    address: std::net::SocketAddr,
    seen: Arc<std::sync::Mutex<Vec<u8>>>,
}

impl Tap {
    async fn start(target: std::net::SocketAddr) -> Self {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let kept = seen.clone();
        tokio::spawn(async move {
            while let Ok((inbound, _)) = listener.accept().await {
                let Ok(outbound) = tokio::net::TcpStream::connect(target).await else {
                    continue;
                };
                let (from_client, to_client) = inbound.into_split();
                let (from_server, to_server) = outbound.into_split();
                for (mut from, mut to) in [(from_client, to_server), (from_server, to_client)] {
                    let kept = kept.clone();
                    tokio::spawn(async move {
                        let mut buf = vec![0_u8; 64 << 10];
                        while let Ok(n) = from.read(&mut buf).await {
                            if n == 0 {
                                return;
                            }
                            kept.lock().unwrap().extend_from_slice(&buf[..n]);
                            if to.write_all(&buf[..n]).await.is_err() {
                                return;
                            }
                        }
                    });
                }
            }
        });
        Self { address, seen }
    }

    /// `invite` with its host and port replaced by the tap's.
    fn route(&self, invite: &str) -> String {
        let base = rlmesh_session::address::Address::participant(invite)
            .unwrap()
            .joining()
            .unwrap()
            .base
            .to_string();
        invite.replacen(&base, &self.address.to_string(), 1)
    }

    fn saw(&self, marker: &[u8]) -> bool {
        self.seen
            .lock()
            .unwrap()
            .windows(marker.len())
            .any(|w| w == marker)
    }
}

const MARKER: &[u8] = b"observation-marker-7f3a9c";

fn step_carrying(marker: &[u8]) -> Operation {
    use rlmesh_session::wire::{ChannelId, LockstepOp, LockstepRequest, LockstepStep, PartValues};
    Operation::Env(LockstepRequest {
        request_id: 0,
        op: LockstepOp::Step(LockstepStep {
            step: 1,
            commands: vec![PartValues {
                channel: ChannelId(1),
                payload: bytes::Bytes::copy_from_slice(marker),
            }],
            ..LockstepStep::default()
        }),
    })
}

fn resolve_carrying(marker: &[u8]) -> Operation {
    use rlmesh_session::wire::{ModelRequest, ModelResolve};
    Operation::Model(ModelRequest::Resolve(ModelResolve {
        route: String::from_utf8(marker.to_vec()).unwrap(),
        contract_json: "{}".into(),
        replan_every: 1,
        ..ModelResolve::default()
    }))
}

fn protected(protection: Option<rlmesh::Protection>) -> rlmesh::ServeOptions {
    rlmesh::ServeOptions {
        protection,
        ..rlmesh::ServeOptions::default()
    }
}

async fn served(
    kind: ServerKind,
    protection: Option<rlmesh::Protection>,
) -> (String, CancellationToken) {
    served_at("127.0.0.1", kind, protection).await
}

async fn served_at(
    host: &str,
    kind: ServerKind,
    protection: Option<rlmesh::Protection>,
) -> (String, CancellationToken) {
    let cancel = CancellationToken::new();
    let address = match kind {
        ServerKind::Env => {
            let binding = rlmesh::lockstep::pair::bind_env_with(
                &format!("{host}:0/tapped"),
                false,
                &protected(protection),
            )
            .await
            .unwrap();
            let address = binding.address();
            tokio::spawn(binding.serve(
                Arc::new(CatalogEnv::new(1, AutoresetMode::Disabled, false)),
                ServeOptions::default(),
                cancel.clone(),
            ));
            address
        }
        ServerKind::Model => {
            let binding = rlmesh::lockstep::ModelBinding::bind_with(
                &format!("{host}:0/tapped"),
                &protected(protection),
            )
            .await
            .unwrap();
            let address = binding.address();
            let service = Arc::new(rlmesh::lockstep::ModelService::new(Echo, String::new()));
            tokio::spawn(binding.serve(
                service,
                std::time::Duration::from_secs(10),
                cancel.clone(),
            ));
            address
        }
    };
    (address, cancel)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_tap_reads_a_payload_at_integrity_and_not_once_it_is_encrypted() {
    let _env = ENV.lock().await;
    for kind in [ServerKind::Env, ServerKind::Model] {
        for (protection, readable) in [
            (rlmesh::Protection::Integrity, true),
            (rlmesh::Protection::Encrypted, false),
        ] {
            let (address, cancel) = served(kind, Some(protection)).await;
            let base = rlmesh_session::address::Address::participant(&address)
                .unwrap()
                .joining()
                .unwrap()
                .base;
            let tap = Tap::start(base).await;
            let connection = channel::connect(&tap.route(&address), kind, dial())
                .await
                .unwrap();
            assert_eq!(
                connection.security(),
                Some(match protection {
                    rlmesh::Protection::Integrity => rlmesh_session::crypto::Security::Mac,
                    rlmesh::Protection::Encrypted => rlmesh_session::crypto::Security::Seal,
                })
            );
            let call = match kind {
                ServerKind::Env => step_carrying(MARKER),
                ServerKind::Model => resolve_carrying(MARKER),
            };
            let _ = connection.call(call).await;
            connection.close().await;
            assert_eq!(
                tap.saw(MARKER),
                readable,
                "{kind} at {protection}: the marker was {}seen on the wire",
                if readable { "not " } else { "" }
            );
            cancel.cancel();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_driver_refuses_a_server_under_its_minimum_naming_both_levels() {
    let _env = ENV.lock().await;
    let (address, cancel) = served(ServerKind::Env, Some(rlmesh::Protection::Integrity)).await;
    let err = rlmesh::lockstep::connect(
        &address,
        ConnectOptions {
            min_protection: Some(rlmesh::Protection::Encrypted),
            ..over_the_wire()
        },
    )
    .await
    .err()
    .expect("refused");
    let why = err.to_string();
    assert!(matches!(err, GymError::Config(_)), "{err:?}");
    assert!(
        why.contains("integrity") && why.contains("encrypted"),
        "{why}"
    );

    // SAFETY: every test in this binary that reads the environment holds `ENV`.
    unsafe { std::env::set_var("RLMESH_PAIR_MIN_PROTECTION", "encrypted") };
    let by_env = rlmesh::lockstep::connect(&address, over_the_wire()).await;
    unsafe { std::env::remove_var("RLMESH_PAIR_MIN_PROTECTION") };
    assert!(
        matches!(&by_env, Err(GymError::Config(why)) if why.contains("encrypted")),
        "{:?}",
        by_env.err()
    );
    rlmesh::lockstep::connect(&address, over_the_wire())
        .await
        .unwrap()
        .close()
        .await;
    cancel.cancel();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_server_takes_its_default_level_from_the_environment() {
    let _env = ENV.lock().await;
    // SAFETY: every test in this binary that reads the environment holds `ENV`.
    unsafe { std::env::set_var("RLMESH_PAIR_PROTECTION", "encrypted") };
    let (env, stop_env) = served(ServerKind::Env, None).await;
    let (model, stop_model) = served(ServerKind::Model, None).await;
    let (explicit, stop_explicit) =
        served(ServerKind::Env, Some(rlmesh::Protection::Integrity)).await;
    unsafe { std::env::set_var("RLMESH_PAIR_PROTECTION", "sealed") };
    let refused =
        rlmesh::lockstep::pair::bind_env_with("127.0.0.1:0/bad", false, &protected(None)).await;
    unsafe { std::env::remove_var("RLMESH_PAIR_PROTECTION") };
    assert!(
        matches!(&refused, Err(err) if err.to_string().contains("RLMESH_PAIR_PROTECTION")),
        "{:?}",
        refused.err().map(|e| e.to_string())
    );
    for (address, kind, level) in [
        (
            &env,
            ServerKind::Env,
            rlmesh_session::crypto::Security::Seal,
        ),
        (
            &model,
            ServerKind::Model,
            rlmesh_session::crypto::Security::Seal,
        ),
        (
            &explicit,
            ServerKind::Env,
            rlmesh_session::crypto::Security::Mac,
        ),
    ] {
        let connection = channel::connect(address, kind, dial()).await.unwrap();
        assert_eq!(connection.security(), Some(level), "{kind}");
        connection.close().await;
    }
    stop_env.cancel();
    stop_model.cancel();
    stop_explicit.cancel();
}

/// Runs `body` as a launched server would, so a server may listen beyond loopback.
/// The caller holds `ENV`.
async fn launched<F: std::future::Future<Output = ()>>(body: F) {
    let (identity, _) = rlmesh_session::address::launch_identity().unwrap();
    // SAFETY: every test in this binary that reads the environment holds `ENV`.
    unsafe {
        std::env::set_var(
            rlmesh_session::address::HOST_IDENTITY_VAR,
            identity.as_str(),
        )
    };
    body.await;
    unsafe { std::env::remove_var(rlmesh_session::address::HOST_IDENTITY_VAR) };
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_server_defaults_to_integrity_on_loopback_and_encrypted_elsewhere_unless_told() {
    use rlmesh::Protection::{Encrypted, Integrity};
    use rlmesh_session::crypto::Security::{Mac, Seal};
    let _env = ENV.lock().await;
    launched(async {
        for kind in [ServerKind::Env, ServerKind::Model] {
            for (host, option, variable, level) in [
                ("127.0.0.1", None, None, Mac),
                ("localhost", None, None, Mac),
                ("0.0.0.0", None, None, Seal),
                ("0.0.0.0", Some(Integrity), None, Mac),
                ("0.0.0.0", None, Some("integrity"), Mac),
                ("0.0.0.0", Some(Integrity), Some("encrypted"), Mac),
                ("127.0.0.1", Some(Encrypted), None, Seal),
                ("127.0.0.1", None, Some("encrypted"), Seal),
            ] {
                // SAFETY: every test in this binary that reads the environment holds `ENV`.
                match variable {
                    Some(level) => unsafe { std::env::set_var("RLMESH_PAIR_PROTECTION", level) },
                    None => unsafe { std::env::remove_var("RLMESH_PAIR_PROTECTION") },
                }
                let (address, cancel) = served_at(host, kind, option).await;
                unsafe { std::env::remove_var("RLMESH_PAIR_PROTECTION") };
                let connection = channel::connect(&address, kind, dial()).await.unwrap();
                assert_eq!(
                    connection.accept().security,
                    Some(level),
                    "{kind} at {host}, option {option:?}, variable {variable:?}"
                );
                connection.close().await;
                cancel.cancel();
            }
        }
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_tap_cannot_read_a_wildcard_bound_envs_payload_by_default() {
    let _env = ENV.lock().await;
    // SAFETY: every test in this binary that reads the environment holds `ENV`.
    unsafe { std::env::remove_var("RLMESH_PAIR_PROTECTION") };
    launched(async {
        let (address, cancel) = served_at("0.0.0.0", ServerKind::Env, None).await;
        let base = rlmesh_session::address::Address::participant(&address)
            .unwrap()
            .joining()
            .unwrap()
            .base;
        let tap = Tap::start(base).await;
        let connection = channel::connect(&tap.route(&address), ServerKind::Env, dial())
            .await
            .unwrap();
        let _ = connection.call(step_carrying(MARKER)).await;
        connection.close().await;
        assert!(!tap.saw(MARKER), "the marker was seen on the wire");
        cancel.cancel();
    })
    .await;
}
