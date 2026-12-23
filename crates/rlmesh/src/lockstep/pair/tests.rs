use super::*;

fn parsed(text: &str) -> Address {
    Address::participant(text).unwrap()
}

#[test]
fn a_reserved_session_binds_once_and_only_its_env_is_in_process() {
    let session = reserve_in_process();
    let address = parsed(&format!("{session}/env"));
    assert!(take_reserved(&address).is_some());
    assert!(take_reserved(&address).is_none());
    assert!(in_process_slot(&format!("{session}/env")).is_none());
}

#[test]
fn an_answer_no_longer_kept_is_no_refusal_of_the_call() {
    let refused = |status| {
        let refusal = CtlError::new(status, "why");
        let request_id = 3;
        call_error(
            channel::Error::Refused {
                request_id,
                refusal,
            },
            &ParticipantId::new("env").unwrap(),
        )
    };
    let expired = refused(CtlStatus::Expired);
    assert!(matches!(expired, GymError::Closed(_)), "{expired:?}");
    let denied = refused(CtlStatus::InvalidRequest);
    assert!(matches!(denied, GymError::Refused(_)), "{denied:?}");
}

#[test]
fn a_lost_part_of_an_answer_is_a_lost_connection_not_the_envs_error() {
    let gap = channel::Error::Channel(channel::core::ChannelError::Gap {
        request_id: 3,
        expected: 1,
        got: 2,
    });
    let lost = call_error(gap, &ParticipantId::new("env").unwrap());
    assert!(matches!(lost, GymError::Closed(_)), "{lost:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pair_bindings_debug_shows_its_address_without_the_key() {
    let binding = bind_env("127.0.0.1:0/shown", false).await.unwrap();
    let invite = binding.address();
    let key = invite.split_once('#').unwrap().1.split('/').next().unwrap();
    assert!(key.len() > 16, "{invite}");
    let shown = format!("{binding:?}");
    assert!(!shown.contains(key), "{shown}");
    assert!(shown.contains("/shown"), "{shown}");
    binding.close().await;
}

/// A loopback port nobody listens on, below the range the kernel hands to `:0` binds, so no
/// other test is given it while this one checks that it stays unbound.
fn unbound_port() -> u16 {
    let first = 20_000 + u16::try_from(std::process::id() % 10_000).unwrap_or(0);
    (first..30_000)
        .chain(20_000..first)
        .find(|port| std::net::TcpListener::bind(("127.0.0.1", *port)).is_ok())
        .expect("a free port below the kernel's range")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_driver_that_finds_no_env_by_its_deadline_times_out_and_hosts_nothing() {
    let port = unbound_port();
    let address = format!("127.0.0.1:{port}/absent");
    let reached = reach(&address, None, Duration::from_millis(300), false, None).await;
    let Err(err) = reached else {
        panic!("nothing serves there");
    };
    assert!(
        matches!(&err, GymError::Session(SessionError::Timeout(..))),
        "{err:?}"
    );
    assert!(err.is_transient(), "{err}");
    assert!(err.to_string().contains("to start"), "{err}");
    std::net::TcpListener::bind(("127.0.0.1", port)).expect("the port is still free");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_driver_waits_for_a_starting_envs_key_while_another_program_holds_its_port() {
    let squatter = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = squatter.local_addr().unwrap().port();
    let address = format!("127.0.0.1:{port}/late");
    let driving = tokio::spawn({
        let address = address.clone();
        async move { reach(&address, None, Duration::from_secs(10), false, None).await }
    });
    drop(squatter);
    let binding = bind_env(&address, false).await.unwrap();
    let shutdown = CancellationToken::new();
    tokio::spawn(binding.serve(
        Arc::new(retry::Counting::default()),
        ServeOptions::default(),
        shutdown.clone(),
    ));
    let reached = driving.await.unwrap().expect("the driver reaches the env");
    assert!(reached.is_some(), "over the pair");
    shutdown.cancel();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_the_exact_in_process_address_reaches_a_runs_env() {
    let session = reserve_in_process();
    let address = format!("{session}/env");
    let binding = bind_env(&address, false).await.unwrap();
    assert!(served_here(&address));
    let run = session.rsplit('/').next().unwrap();
    assert!(
        !served_here(&format!("10.0.0.5:7447/{run}/env")),
        "another host"
    );
    let keyed = bind_env("127.0.0.1:0/keyed", false).await.unwrap();
    let key = keyed
        .address()
        .split_once('#')
        .unwrap()
        .1
        .split('/')
        .next()
        .unwrap()
        .to_string();
    assert!(
        !served_here(&format!("127.0.0.1:0/{run}#{key}/env")),
        "an address with a key"
    );
    keyed.close().await;
    binding.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pair_env_server_of_this_process_is_known_by_its_address_while_it_listens() {
    let binding = bind_env("127.0.0.1:0/listed", false).await.unwrap();
    let invite = binding.address();
    let session = invite.rsplit_once('/').unwrap().0.to_string();
    assert!(listening_here(&session), "{session}");
    assert!(env_here(&session, "listed"));
    assert!(!listening_here("127.0.0.1:1/listed"));
    binding.close().await;
    assert!(!listening_here(&session), "it listens no more");
}

#[test]
fn a_switch_is_off_unless_its_variable_says_yes() {
    assert!(!flag("RLMESH_TEST_UNSET_SWITCH"));
}

mod retry {
    use std::sync::atomic::{AtomicU64, Ordering};

    use async_trait::async_trait;
    use rlmesh_session::channel::Serving;
    use rlmesh_session::channel::core::{
        Address as ChannelAddress, ClientConfig, ClientHandshake, Clients, Incoming, ServerConfig,
    };
    use rlmesh_session::crypto::StaticKeypair;
    use rlmesh_session::host::OsRng;
    use rlmesh_session::transport::{
        Transport, TransportConfig, TransportTuning, free_local_tcp_endpoints,
    };
    use rlmesh_session::wire::{
        Epoch, LeaseToken, LockstepReset, LockstepStep, SessionId, TenantId,
    };
    use rlmesh_spaces::leaves::encode_leaf_slab;
    use rlmesh_spaces::{
        AutoresetMode, BoxBounds, BoxSpec, DType, EnvContract, SpaceKind, SpaceSpec, SpaceValue,
        Tensor, UniformBounds,
    };
    use zenoh::query::ConsolidationMode;

    use super::super::*;
    use crate::lockstep::map::{self, GymEnvInfo};
    use crate::lockstep::served::{Reset, Step, tagged};

    pub(super) fn space() -> SpaceSpec {
        SpaceSpec {
            shape: vec![2],
            dtype: DType::Float32,
            spec: Some(SpaceKind::Box(BoxSpec {
                bounds: Some(BoxBounds::Uniform(UniformBounds {
                    low: -10.0,
                    high: 10.0,
                })),
            })),
        }
    }

    pub(super) fn value(v: f32) -> SpaceValue {
        let bytes = [v, -v].iter().flat_map(|x| x.to_le_bytes()).collect();
        SpaceValue::Box(Tensor::from_vec(bytes, vec![2], DType::Float32).unwrap())
    }

    pub(super) fn contract() -> EnvContract {
        EnvContract {
            id: "Counting-v0".into(),
            action_space: Some(space()),
            observation_space: Some(space()),
            metadata: None,
            render_mode: String::new(),
            num_envs: 1,
            autoreset_mode: AutoresetMode::Disabled,
        }
    }

    #[derive(Default)]
    pub(super) struct Counting {
        steps: AtomicU64,
    }

    #[async_trait]
    impl Served for Counting {
        fn contract(&self) -> EnvContract {
            contract()
        }

        fn subset_step(&self) -> bool {
            false
        }

        async fn reset(
            &self,
            _lanes: &[u32],
            _seeds: Vec<i64>,
            _options: Option<rlmesh_spaces::MetaMap>,
        ) -> Result<Reset, crate::EnvironmentError> {
            Ok(Reset {
                observations: vec![value(0.0)],
                info: None,
            })
        }

        async fn step(
            &self,
            _lanes: &[u32],
            _actions: Vec<SpaceValue>,
        ) -> Result<Step, crate::EnvironmentError> {
            let n = self.steps.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(Step {
                observations: vec![value(n as f32)],
                rewards: vec![n as f64],
                terminated: vec![false],
                truncated: vec![false],
                info: None,
            })
        }

        async fn render(&self, _lane: u32) -> Result<Option<Vec<u8>>, crate::EnvironmentError> {
            Ok(None)
        }

        async fn close(&self) -> Result<(), crate::EnvironmentError> {
            Ok(())
        }
    }

    pub(super) fn mapped(robot: &ParticipantId) -> (GymMap, LockstepDescription) {
        let info = GymEnvInfo {
            contract: contract(),
            workflow_edition: String::new(),
            capabilities: Vec::new(),
            driver_defaults: None,
        };
        let mut map = GymMap::new(info, GYM_HZ).unwrap();
        let description = describe(robot, &mut map).unwrap();
        (map, description)
    }

    async fn ask(session: &zenoh::Session, key: &str, message: Vec<u8>) -> Vec<Vec<u8>> {
        let replies = session
            .get(key)
            .payload(message)
            .consolidation(ConsolidationMode::None)
            .timeout(Duration::from_secs(10))
            .await
            .unwrap();
        let mut out = Vec::new();
        while let Ok(reply) = replies.recv_async().await {
            out.push(reply.result().unwrap().payload().to_bytes().into_owned());
        }
        out
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_retried_step_steps_the_env_once_and_gets_the_first_steps_answer() {
        let robot = ParticipantId::new("counting").unwrap();
        let address = ChannelAddress {
            tenant: TenantId::new("local").unwrap(),
            session: SessionId::named("retry"),
            server: robot.clone(),
            kind: ServerKind::Env,
        };
        let env = Arc::new(Counting::default());
        let (served_map, description) = mapped(&robot);
        let (map, _) = mapped(&robot);
        let handler: Arc<dyn LockstepHandler> = Arc::new(GymEnv::new(env.clone(), served_map));
        let (_ready, rx) = watch::channel(Phase::Serving(Ready {
            handler: Arc::downgrade(&handler),
            description: Arc::new(description),
        }));
        let shared = Arc::new(PairShared {
            ready: rx,
            admission: Arc::default(),
            describes: AtomicU64::new(0),
            abandoned: watch::Sender::new(0),
            resets: Mutex::default(),
        });

        let endpoint = free_local_tcp_endpoints(1).unwrap().remove(0);
        let server = Transport::open(&TransportConfig::shared(&[&endpoint], &[]))
            .await
            .unwrap();
        let server_key = StaticKeypair::generate(&mut OsRng).unwrap();
        let client_key = StaticKeypair::generate(&mut OsRng).unwrap();
        let config = ServerConfig::new(address.clone(), Clients::Only(vec![*client_key.public()]));
        let _serving = Serving::start(&server, server_key.clone(), config, PairEnv(shared))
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
        let now = || u64::try_from(started.elapsed().as_nanos()).unwrap();
        let (handshake, msg1) = ClientHandshake::start(
            &mut OsRng,
            &client_key,
            server_key.public(),
            ClientConfig::new(address.clone(), ParticipantId::new("driver").unwrap()),
        )
        .unwrap();
        let accepted = ask(&session, &address.handshake_key(), msg1).await;
        let mut core = handshake.finish(&accepted[0], now()).unwrap();
        let key = core.request_key().to_string();
        let hello = core.hello(now()).unwrap();
        for reply in ask(&session, &key, hello.message).await {
            core.open(reply, now()).unwrap();
        }
        assert!(core.is_open());

        let reset = core
            .request(
                Operation::Env(LockstepRequest {
                    request_id: 0,
                    op: LockstepOp::Reset(LockstepReset {
                        epoch: Epoch(0),
                        lanes: Vec::new(),
                        seeds: vec![1],
                        options_json: String::new(),
                        episode_ids: vec![1],
                        lease_token: LeaseToken(0),
                    }),
                }),
                now(),
            )
            .unwrap();
        for reply in ask(&session, &key, reset.message).await {
            core.open(reply, now()).unwrap();
        }

        let leaves = encode_leaf_slab(&[value(0.5)], &space()).unwrap();
        let commands = tagged(&map.action, map::pack(&map.action, &leaves, 1).unwrap());
        let step = core
            .request(
                Operation::Env(LockstepRequest {
                    request_id: 0,
                    op: LockstepOp::Step(LockstepStep {
                        epoch: Epoch(0),
                        step: 1,
                        lease_token: LeaseToken(0),
                        lanes: Vec::new(),
                        commands,
                    }),
                }),
                now(),
            )
            .unwrap();
        let lost = ask(&session, &key, step.message).await;
        assert!(!lost.is_empty(), "the first step was answered");
        assert_eq!(env.steps.load(Ordering::SeqCst), 1);

        let retried = core.retry(step.request_id, now()).unwrap();
        let mut answered = None;
        for reply in ask(&session, &key, retried).await {
            if let Incoming::Reply {
                result, last: true, ..
            } = core.open(reply, now()).unwrap()
            {
                answered = Some(result.unwrap());
            }
        }
        assert_eq!(env.steps.load(Ordering::SeqCst), 1, "the retry ran nothing");
        let Some(Answer::Env(LockstepResponse {
            result: LockstepResult::Obs(reply),
            ..
        })) = answered
        else {
            panic!("an observation: {answered:?}");
        };
        assert_eq!(
            reply.reward.as_ref(),
            1.0_f64.to_le_bytes(),
            "the first step's answer"
        );
    }

    #[test]
    fn a_pair_env_describes_its_declared_step_rate_and_zero_for_none() {
        let robot = ParticipantId::new("counting").unwrap();
        assert_eq!(mapped(&robot).1.tick_hz, 0.0);
        let declared = EnvContract {
            metadata: Some(
                [(
                    crate::ENV_TICK_HZ_KEY.to_string(),
                    rlmesh_spaces::meta::MetaValue::Int(20),
                )]
                .into_iter()
                .collect(),
            ),
            ..contract()
        };
        let info = GymEnvInfo {
            contract: declared,
            workflow_edition: String::new(),
            capabilities: Vec::new(),
            driver_defaults: None,
        };
        let mut map = GymMap::new(info, GYM_HZ).unwrap();
        assert_eq!(describe(&robot, &mut map).unwrap().tick_hz, 20.0);
    }
}

mod queued {
    use async_trait::async_trait;
    use rlmesh_session::wire::{Epoch, LeaseToken, LockstepReset, LockstepStep};
    use rlmesh_spaces::leaves::encode_leaf_slab;
    use rlmesh_spaces::{EnvContract, SpaceValue};
    use tokio::sync::{Semaphore, watch};

    use super::super::*;
    use super::retry::{contract, mapped, space, value};
    use crate::lockstep::map;
    use crate::lockstep::served::{Reset, Step, tagged};

    /// An env whose steps each wait for a permit.
    struct Gated {
        entered: watch::Sender<u64>,
        gate: Semaphore,
    }

    impl Gated {
        fn new(permits: usize) -> Self {
            Self {
                entered: watch::Sender::new(0),
                gate: Semaphore::new(permits),
            }
        }

        fn entered(&self) -> u64 {
            *self.entered.borrow()
        }

        async fn until_entered(&self, count: u64) {
            let mut entered = self.entered.subscribe();
            within(entered.wait_for(|n| *n >= count)).await.unwrap();
        }
    }

    /// Bounds a wait in a test.
    async fn within<T>(wait: impl std::future::Future<Output = T>) -> T {
        tokio::time::timeout(Duration::from_secs(10), wait)
            .await
            .expect("the wait ends")
    }

    #[async_trait]
    impl Served for Gated {
        fn contract(&self) -> EnvContract {
            contract()
        }

        fn subset_step(&self) -> bool {
            false
        }

        async fn reset(
            &self,
            _lanes: &[u32],
            _seeds: Vec<i64>,
            _options: Option<rlmesh_spaces::MetaMap>,
        ) -> Result<Reset, crate::EnvironmentError> {
            Ok(Reset {
                observations: vec![value(0.0)],
                info: None,
            })
        }

        async fn step(
            &self,
            _lanes: &[u32],
            _actions: Vec<SpaceValue>,
        ) -> Result<Step, crate::EnvironmentError> {
            let mut n = 0;
            self.entered.send_modify(|entered| {
                *entered += 1;
                n = *entered;
            });
            self.gate.acquire().await.unwrap().forget();
            Ok(Step {
                observations: vec![value(n as f32)],
                rewards: vec![n as f64],
                terminated: vec![false],
                truncated: vec![false],
                info: None,
            })
        }

        async fn render(&self, _lane: u32) -> Result<Option<Vec<u8>>, crate::EnvironmentError> {
            Ok(None)
        }

        async fn close(&self) -> Result<(), crate::EnvironmentError> {
            Ok(())
        }
    }

    struct Serving_ {
        address: String,
        probe: PairProbe,
        env: Arc<Gated>,
        shutdown: CancellationToken,
        serve: tokio::task::JoinHandle<Result<(), GymError>>,
    }

    async fn serve(name: &str, stop_timeout: Option<Duration>) -> Serving_ {
        let binding = bind_env(&format!("127.0.0.1:0/{name}"), false)
            .await
            .unwrap();
        let probe = binding.pair_probe().unwrap();
        let address = binding.address();
        let env = Arc::new(Gated::new(0));
        let shutdown = CancellationToken::new();
        let options = ServeOptions {
            stop_timeout,
            ..ServeOptions::default()
        };
        let serve = tokio::spawn(binding.serve(env.clone(), options, shutdown.clone()));
        Serving_ {
            address,
            probe,
            env,
            shutdown,
            serve,
        }
    }

    fn reset() -> Request {
        Request::Reset(LockstepReset {
            epoch: Epoch(0),
            lanes: Vec::new(),
            seeds: vec![1],
            options_json: String::new(),
            episode_ids: vec![1],
            lease_token: LeaseToken(0),
        })
    }

    fn step(n: u64) -> Request {
        let robot = ParticipantId::new("gated").unwrap();
        let (map, _) = mapped(&robot);
        let leaves = encode_leaf_slab(&[value(0.5)], &space()).unwrap();
        Request::Step(LockstepStep {
            epoch: Epoch(0),
            step: n,
            lease_token: LeaseToken(0),
            lanes: Vec::new(),
            commands: tagged(&map.action, map::pack(&map.action, &leaves, 1).unwrap()),
        })
    }

    /// A driver's link, and its hold, which closes the link once dropped.
    async fn driver(
        address: &str,
        id: Option<&str>,
    ) -> (
        Arc<dyn LockstepLink>,
        Option<Box<dyn crate::lockstep::client::Keep>>,
    ) {
        let paired = reach(address, id, Duration::from_secs(10), false, None)
            .await
            .unwrap()
            .expect("a pair server");
        (paired.link, paired.keep)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_step_its_caller_gave_up_on_while_it_queued_never_reaches_the_env() {
        let served = serve("gave-up", None).await;
        let (link, _held) = driver(&served.address, None).await;
        link.call(reset(), None).await.unwrap();
        let first = tokio::spawn({
            let link = link.clone();
            async move { link.call(step(1), None).await }
        });
        served.env.until_entered(1).await;

        let second = link.call(step(2), Some(Duration::from_millis(300))).await;
        assert!(matches!(second, Err(GymError::Timeout(_))), "{second:?}");
        within(served.probe.until_abandoned(1)).await;
        served.env.gate.add_permits(8);
        first.await.unwrap().unwrap();
        assert_eq!(served.env.entered(), 1);
        link.call(step(3), None).await.unwrap();
        assert_eq!(served.env.entered(), 2);
        served.shutdown.cancel();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_superseded_drivers_queued_step_never_reaches_the_env() {
        let served = serve("superseded", None).await;
        let (old, _old_held) = driver(&served.address, Some("evaluator")).await;
        old.call(reset(), None).await.unwrap();
        let running = tokio::spawn({
            let old = old.clone();
            async move { old.call(step(1), None).await }
        });
        served.env.until_entered(1).await;
        let queued = tokio::spawn({
            let old = old.clone();
            async move { old.call(step(2), None).await }
        });
        within(served.probe.until_calls(2)).await;

        let (new, _new_held) = driver(&served.address, Some("evaluator")).await;
        within(served.probe.until_abandoned(1)).await;
        let next = tokio::spawn({
            let new = new.clone();
            async move {
                new.call(reset(), None).await?;
                new.call(step(1), None).await
            }
        });
        served.env.gate.add_permits(8);
        next.await.unwrap().expect("the new driver steps");
        assert!(
            queued.await.unwrap().is_err(),
            "the old driver's queued step fails"
        );
        let _ = running.await;
        assert_eq!(served.env.entered(), 2);
        served.shutdown.cancel();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_env_server_with_a_step_that_never_ends_stops_within_its_timeout() {
        let served = serve("hung", Some(Duration::from_millis(300))).await;
        let (link, _held) = driver(&served.address, None).await;
        link.call(reset(), None).await.unwrap();
        let hung = tokio::spawn({
            let link = link.clone();
            async move { link.call(step(1), None).await }
        });
        served.env.until_entered(1).await;
        served.shutdown.cancel();
        let stopped = tokio::time::timeout(Duration::from_secs(10), served.serve)
            .await
            .expect("the serve returns though its step never ends")
            .unwrap();
        assert!(matches!(stopped, Err(GymError::Timeout(_))), "{stopped:?}");
        assert!(served.probe.port().is_none(), "it no longer listens");
        hung.abort();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_close_ends_a_hung_call_and_closes_the_link_even_when_it_is_cancelled() {
        let served = serve("close-hung", None).await;
        let paired = reach(&served.address, None, Duration::from_secs(10), false, None)
            .await
            .unwrap()
            .unwrap();
        let link = paired.link.clone();
        link.call(reset(), None).await.unwrap();
        let hung = tokio::spawn({
            let link = link.clone();
            async move { link.call(step(1), None).await }
        });
        served.env.until_entered(1).await;

        let mut release = Box::pin(paired.keep.unwrap().release());
        assert!(
            futures::poll!(release.as_mut()).is_pending(),
            "the close is under way"
        );
        drop(release);
        let ended = tokio::time::timeout(Duration::from_secs(10), hung)
            .await
            .expect("the hung call ends once the link closes")
            .unwrap();
        assert!(matches!(ended, Err(GymError::Closed(_))), "{ended:?}");
        let _next = reach(&served.address, None, Duration::from_secs(10), false, None)
            .await
            .unwrap()
            .expect("the env is free for another driver");
        assert!(matches!(
            link.call(reset(), None).await,
            Err(GymError::Closed(_))
        ));
        served.env.gate.add_permits(8);
        served.shutdown.cancel();
    }

    #[test]
    fn a_remote_env_call_without_a_deadline_gets_the_remote_exchanges() {
        assert_eq!(bound(None), crate::lockstep::exchange::DEFAULT_TIMEOUT);
        assert_eq!(bound(Some(Duration::from_secs(3))), Duration::from_secs(3));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_closed_direct_clients_clones_cannot_step_the_next_drivers_env() {
        let address = format!("{}/direct", reserve_in_process());
        let binding = bind_env(&address, false).await.unwrap();
        let env = Arc::new(Gated::new(64));
        let shutdown = CancellationToken::new();
        tokio::spawn(binding.serve(env.clone(), ServeOptions::default(), shutdown.clone()));

        let first = reach(&address, None, Duration::from_secs(10), true, None)
            .await
            .unwrap()
            .unwrap();
        let clone = first.link.clone();
        clone.call(reset(), None).await.unwrap();
        first.keep.unwrap().release().await;
        let second = reach(&address, None, Duration::from_secs(10), true, None)
            .await
            .unwrap()
            .expect("the env is free once the first driver closed");
        assert!(
            matches!(clone.call(step(1), None).await, Err(GymError::Closed(_))),
            "a clone of a closed client is closed"
        );
        assert_eq!(env.entered(), 0);
        second.link.call(reset(), None).await.unwrap();
        second.link.call(step(1), None).await.unwrap();
        assert_eq!(env.entered(), 1);
        shutdown.cancel();
    }
}

mod play {
    use std::sync::atomic::Ordering;

    use futures::{FutureExt as _, StreamExt as _};
    use rlmesh_session::channel::Serving;
    use rlmesh_session::channel::core::{
        Address as ChannelAddress, ChannelClient, ClientConfig, ClientHandshake, Clients, Incoming,
        ServerConfig,
    };
    use rlmesh_session::crypto::StaticKeypair;
    use rlmesh_session::host::OsRng;
    use rlmesh_session::transport::{
        Transport, TransportConfig, TransportTuning, free_local_tcp_endpoints,
    };
    use rlmesh_session::wire::{
        LockstepPlay, LockstepReset, LockstepStep, LockstepTicks, PlayStop, SessionId, TenantId,
    };
    use zenoh::query::ConsolidationMode;

    use super::super::*;
    use crate::lockstep::served::tests::{Ticker, commands, served};

    #[derive(Default)]
    struct Collect {
        ticks: Vec<LockstepTicks>,
        refuse_after: Option<usize>,
    }

    impl TickOut for Collect {
        fn send(&mut self, ticks: LockstepTicks) -> Result<(), GymError> {
            if self.refuse_after == Some(self.ticks.len()) {
                return Err(GymError::Closed("the reader went away".into()));
            }
            self.ticks.push(ticks);
            Ok(())
        }
    }

    fn played(ticks: &[LockstepTicks]) -> Vec<u32> {
        ticks
            .iter()
            .flat_map(|t| t.first..t.first + t.count)
            .collect()
    }

    fn play(gym: &GymEnv, lanes: Vec<u32>, start: u64, count: u32) -> LockstepPlay {
        let rows = count as usize * lanes.len().max(1);
        LockstepPlay {
            lanes: lanes.clone(),
            start,
            count,
            commands: commands(gym, &vec![1.0; rows], lanes.len().max(1)),
            observe_every: true,
            max_reply_bytes: 1,
            ..LockstepPlay::default()
        }
    }

    async fn served_over_pair(env: Arc<Ticker>, name: &str) -> (Paired, CancellationToken) {
        let (paired, shutdown, _) = probed_over_pair(env, name).await;
        (paired, shutdown)
    }

    async fn probed_over_pair(
        env: Arc<Ticker>,
        name: &str,
    ) -> (Paired, CancellationToken, PairProbe) {
        let binding = bind_env(&format!("127.0.0.1:0/{name}"), false)
            .await
            .unwrap();
        let (address, probe) = (binding.address(), binding.pair_probe().unwrap());
        let shutdown = CancellationToken::new();
        tokio::spawn(binding.serve(env, ServeOptions::default(), shutdown.clone()));
        let paired = reach(&address, None, Duration::from_secs(10), false, None)
            .await
            .unwrap()
            .expect("over the pair");
        (paired, shutdown, probe)
    }

    async fn reset(link: &Arc<dyn LockstepLink>, lanes: Vec<u32>) {
        link.call(
            Request::Reset(LockstepReset {
                lanes,
                ..LockstepReset::default()
            }),
            None,
        )
        .await
        .unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_play_streams_every_tick_once_and_ends_with_how_it_stopped() {
        let env = Arc::new(Ticker::new(1, 100));
        let gym = served(Arc::new(Ticker::new(1, 100)));
        let (paired, shutdown) = served_over_pair(Arc::clone(&env), "streams").await;
        assert!(paired.link.plays(), "this build's env server plays");
        assert_eq!(paired.description.chunk_ticks, 1);
        reset(&paired.link, Vec::new()).await;
        let mut out = Collect::default();
        let last = paired
            .link
            .play(play(&gym, Vec::new(), 0, 5), &mut out)
            .await
            .unwrap();
        assert_eq!(out.ticks.len(), 4, "each tick on its own");
        out.ticks.push(last.clone());
        assert_eq!(played(&out.ticks), vec![0, 1, 2, 3, 4]);
        assert_eq!(last.end.unwrap().stop, PlayStop::Count);
        assert_eq!(env.steps.load(Ordering::SeqCst), 5);
        shutdown.cancel();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stop_ends_a_play_after_the_step_in_progress_and_every_played_tick_arrives() {
        let go = Arc::new(tokio::sync::Semaphore::new(0));
        let mut toy = Ticker::new(1, 100);
        toy.chunk = Some(3);
        toy.held_at = Some((3, Arc::clone(&go)));
        let env = Arc::new(toy);
        let gym = served(Arc::new(Ticker::new(1, 100)));
        let (paired, shutdown) = served_over_pair(Arc::clone(&env), "stopped").await;
        reset(&paired.link, Vec::new()).await;
        let (link, whole) = (Arc::clone(&paired.link), play(&gym, Vec::new(), 0, 9));
        let playing = tokio::spawn(async move {
            let unsent = LockstepPlay {
                observe_every: false,
                max_reply_bytes: 0,
                max_hold_us: u32::MAX,
                ..whole
            };
            let mut out = Collect::default();
            let ended = link.play(unsent, &mut out).await;
            (ended, played(&out.ticks))
        });
        env.until_steps(3).await;
        shutdown.cancel();
        go.add_permits(1);

        let (ended, ticks) = playing.await.unwrap();
        let why = ended.expect_err("the env was stopped").to_string();
        assert!(why.contains("went away before it answered"), "{why}");
        assert_eq!(ticks, [0, 1, 2]);
        assert_eq!(env.steps.load(Ordering::SeqCst), 3);
        assert_eq!(env.plans.lock().unwrap().len(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stop_ends_the_plays_of_every_lane_and_no_tick_is_missing_or_made_up() {
        let go = Arc::new(tokio::sync::Semaphore::new(0));
        let mut toy = Ticker::new(3, 1000);
        toy.held_at = Some((3, Arc::clone(&go)));
        let env = Arc::new(toy);
        let gym = served(Arc::new(Ticker::new(3, 1000)));
        let (paired, shutdown) = served_over_pair(Arc::clone(&env), "stoppedlanes").await;
        reset(&paired.link, vec![0, 1, 2]).await;
        let plays: Vec<_> = (0..3)
            .map(|lane| {
                let (link, play) = (Arc::clone(&paired.link), play(&gym, vec![lane], 0, 8));
                tokio::spawn(async move {
                    let mut out = Collect::default();
                    let ended = link.play(play, &mut out).await;
                    assert!(ended.is_err(), "{ended:?}");
                    played(&out.ticks)
                })
            })
            .collect();
        env.until_steps(9).await;
        shutdown.cancel();
        go.add_permits(3);
        for play in plays {
            assert_eq!(play.await.unwrap(), [0, 1, 2]);
        }
        assert_eq!(env.steps.load(Ordering::SeqCst), 9);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stopped_env_refuses_a_lane_only_once_the_steps_of_the_others_are_answered() {
        let go = Arc::new(tokio::sync::Semaphore::new(0));
        let mut toy = Ticker::new(2, 1000);
        toy.held_at = Some((1, Arc::clone(&go)));
        let env = Arc::new(toy);
        let gym = served(Arc::new(Ticker::new(2, 1000)));
        let (paired, shutdown, probe) = probed_over_pair(Arc::clone(&env), "refusedlast").await;
        reset(&paired.link, vec![0, 1]).await;
        let step = |lane: u32| {
            let request = Request::Step(LockstepStep {
                lanes: vec![lane],
                commands: commands(&gym, &[1.0], 1),
                ..LockstepStep::default()
            });
            let link = Arc::clone(&paired.link);
            async move { (lane, link.call(request, None).await.is_ok()) }
        };
        let (stopped, once_stopped) = tokio::sync::oneshot::channel::<()>();
        let refused = step(1);
        let calls = [
            step(0).boxed(),
            async move {
                once_stopped.await.unwrap();
                refused.await
            }
            .boxed(),
        ];
        let calls = calls
            .into_iter()
            .collect::<futures::stream::FuturesUnordered<_>>();
        let ended = tokio::spawn(calls.collect::<Vec<_>>());
        env.until_steps(1).await;
        shutdown.cancel();
        stopped.send(()).unwrap();
        probe.until_abandoned(1).await;
        go.add_permits(1);
        assert_eq!(ended.await.unwrap(), [(0, true), (1, false)]);
        assert_eq!(env.steps.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_cancelled_play_starts_no_tick_after_the_cancel_and_a_reset_follows_it() {
        let mut toy = Ticker::new(1, 1000);
        toy.pause = Duration::from_millis(40);
        let env = Arc::new(toy);
        let gym = served(Arc::new(Ticker::new(1, 1000)));
        let (paired, shutdown) = served_over_pair(Arc::clone(&env), "cancelled").await;
        reset(&paired.link, Vec::new()).await;
        let mut out = Collect {
            refuse_after: Some(2),
            ..Collect::default()
        };
        let stopped = paired
            .link
            .play(play(&gym, Vec::new(), 0, 50), &mut out)
            .await;
        assert!(matches!(stopped, Err(GymError::Closed(_))), "{stopped:?}");
        reset(&paired.link, Vec::new()).await;
        let after_reset = env.steps.load(Ordering::SeqCst);
        assert!(
            (3..50).contains(&after_reset),
            "the play stopped between ticks, before its count and before the reset ran: \
             {after_reset} steps"
        );
        assert_eq!(env.state.lock().unwrap()[0].0, 0, "the reset came last");
        let later =
            tokio::time::timeout(Duration::from_millis(200), env.until_steps(after_reset + 1));
        assert!(later.await.is_err(), "no tick after it");
        assert_eq!(
            env.steps.load(Ordering::SeqCst),
            after_reset,
            "no tick after it"
        );
        let mut out = Collect::default();
        let last = paired
            .link
            .play(play(&gym, Vec::new(), 0, 2), &mut out)
            .await
            .unwrap();
        assert_eq!(last.end.unwrap().stop, PlayStop::Count);
        shutdown.cancel();
    }

    fn step(gym: &GymEnv, lane: u32) -> Request {
        Request::Step(rlmesh_session::wire::LockstepStep {
            lanes: vec![lane],
            commands: commands(gym, &[1.0], 1),
            ..rlmesh_session::wire::LockstepStep::default()
        })
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_single_tick_step_that_panics_fails_its_lanes_for_every_later_connection() {
        let mut toy = Ticker::new(2, 1000);
        toy.panics_at = Some(1);
        let gym = served(Arc::new(Ticker::new(2, 1000)));
        let binding = bind_env("127.0.0.1:0/step-panics", false).await.unwrap();
        let address = binding.address();
        let shutdown = CancellationToken::new();
        tokio::spawn(binding.serve(Arc::new(toy), ServeOptions::default(), shutdown.clone()));
        let driver = || async {
            reach(&address, None, Duration::from_secs(10), false, None)
                .await
                .unwrap()
                .expect("over the pair")
        };

        let first = driver().await;
        reset(&first.link, vec![0]).await;
        reset(&first.link, vec![1]).await;
        let err = first
            .link
            .call(step(&gym, 0), None)
            .await
            .expect_err("the step panicked");
        assert!(err.to_string().contains("panicked"), "{err}");
        first.keep.expect("a hold").release().await;

        let fresh = driver().await;
        let again = Request::Reset(LockstepReset {
            lanes: vec![0],
            ..LockstepReset::default()
        });
        let refused = fresh
            .link
            .call(again, None)
            .await
            .expect_err("lane 0's state is unknown");
        assert!(
            refused.to_string().contains("state is unknown"),
            "{refused}"
        );
        reset(&fresh.link, vec![1]).await;
        fresh
            .link
            .call(step(&gym, 1), None)
            .await
            .expect("lane 1 is served");
        shutdown.cancel();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_reset_that_fails_takes_back_the_right_to_step_its_lanes() {
        let env = Arc::new(Ticker::new(3, 1000));
        let gym = served(Arc::new(Ticker::new(3, 1000)));
        let (paired, shutdown) = served_over_pair(Arc::clone(&env), "fails").await;
        let link = &paired.link;
        let steps = async |lane: u32| match link.call(step(&gym, lane), None).await {
            Ok(_) => true,
            Err(err) => {
                assert!(err.to_string().contains("needs a reset"), "{err}");
                false
            }
        };
        let fails = async |lanes: Vec<u32>| {
            env.reset_fails.store(true, Ordering::SeqCst);
            let reset = LockstepReset {
                lanes,
                ..LockstepReset::default()
            };
            link.call(Request::Reset(reset), None).await.unwrap_err();
        };
        reset(link, Vec::new()).await;
        assert!(steps(0).await && steps(1).await && steps(2).await);
        fails(vec![0, 1]).await;
        assert!(!steps(0).await && !steps(1).await && steps(2).await);
        reset(link, vec![1]).await;
        assert!(!steps(0).await && steps(1).await && steps(2).await);
        fails(Vec::new()).await;
        assert!(!steps(0).await && !steps(1).await && !steps(2).await);
        reset(link, Vec::new()).await;
        assert!(steps(0).await && steps(1).await && steps(2).await);
        shutdown.cancel();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_render_of_a_lane_waits_for_its_play_and_other_lanes_do_not() {
        let mut toy = Ticker::new(2, 1000);
        toy.pause = Duration::from_millis(20);
        let env = Arc::new(toy);
        let gym = served(Arc::new(Ticker::new(2, 1000)));
        let (paired, shutdown) = served_over_pair(Arc::clone(&env), "renders").await;
        reset(&paired.link, vec![0]).await;
        reset(&paired.link, vec![1]).await;
        let link = Arc::clone(&paired.link);
        let lane0 = play(&gym, vec![0], 0, 6);
        let playing = tokio::spawn(async move {
            let mut out = Collect::default();
            link.play(lane0, &mut out).await.map(|_| ())
        });
        env.until_steps(1).await;
        let other = paired.link.render(1, None).await.unwrap().unwrap();
        assert_eq!(&other[..], b"frame 1 0");
        let same = paired.link.render(0, None).await.unwrap().unwrap();
        assert_eq!(&same[..], b"frame 0 6", "rendered after the play");
        playing.await.unwrap().unwrap();
        shutdown.cancel();
    }

    struct Raw {
        session: zenoh::Session,
        key: String,
        core: ChannelClient,
        started: std::time::Instant,
        _serving: Serving,
        _transports: (Transport, Transport),
    }

    impl Raw {
        fn now(&self) -> u64 {
            u64::try_from(self.started.elapsed().as_nanos()).unwrap()
        }

        async fn ask(&self, message: Vec<u8>) -> Vec<Vec<u8>> {
            let replies = self
                .session
                .get(&self.key)
                .payload(message)
                .consolidation(ConsolidationMode::None)
                .timeout(Duration::from_secs(10))
                .await
                .unwrap();
            let mut out = Vec::new();
            while let Ok(reply) = replies.recv_async().await {
                out.push(reply.result().unwrap().payload().to_bytes().into_owned());
            }
            out
        }

        /// Opens `replies`, returning the indices of new answers and of duplicates.
        fn open(&mut self, replies: Vec<Vec<u8>>) -> (Vec<u32>, Vec<u32>, Option<CtlError>) {
            let (mut fresh, mut again, mut refused) = (Vec::new(), Vec::new(), None);
            for reply in replies {
                let now = self.now();
                match self.core.open(reply, now).unwrap() {
                    Incoming::Reply {
                        index,
                        result: Ok(_),
                        ..
                    } => fresh.push(index),
                    Incoming::Reply {
                        result: Err(err), ..
                    } => refused = Some(err),
                    Incoming::Duplicate { index, .. } => again.push(index),
                    _ => {}
                }
            }
            (fresh, again, refused)
        }
    }

    async fn raw(env: Arc<Ticker>, reply_window_bytes: usize) -> Raw {
        let robot = ParticipantId::new("ticker").unwrap();
        let address = ChannelAddress {
            tenant: TenantId::new("local").unwrap(),
            session: SessionId::named("play"),
            server: robot.clone(),
            kind: ServerKind::Env,
        };
        let gym = served(env);
        let description = describe(&robot, &mut gym.map().clone()).unwrap();
        let handler: Arc<dyn LockstepHandler> = Arc::new(gym);
        let (ready, rx) = watch::channel(Phase::Serving(Ready {
            handler: Arc::downgrade(&handler),
            description: Arc::new(description),
        }));
        std::mem::forget((ready, handler));
        let shared = Arc::new(PairShared {
            ready: rx,
            admission: Arc::default(),
            describes: AtomicU64::new(0),
            abandoned: watch::Sender::new(0),
            resets: Mutex::default(),
        });
        let endpoint = free_local_tcp_endpoints(1).unwrap().remove(0);
        let server = Transport::open(&TransportConfig::shared(&[&endpoint], &[]))
            .await
            .unwrap();
        let server_key = StaticKeypair::generate(&mut OsRng).unwrap();
        let client_key = StaticKeypair::generate(&mut OsRng).unwrap();
        let mut config =
            ServerConfig::new(address.clone(), Clients::Only(vec![*client_key.public()]));
        config.reply_window_bytes = reply_window_bytes;
        let serving = Serving::start(&server, server_key.clone(), config, PairEnv(shared))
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
        let mut raw = Raw {
            session,
            key: String::new(),
            core: {
                let accepted = {
                    let replies = client
                        .control()
                        .get(address.handshake_key())
                        .payload(msg1)
                        .consolidation(ConsolidationMode::None)
                        .timeout(Duration::from_secs(10))
                        .await
                        .unwrap();
                    replies.recv_async().await.unwrap()
                };
                let message = accepted.result().unwrap().payload().to_bytes().into_owned();
                handshake.finish(&message, 0).unwrap()
            },
            started,
            _serving: serving,
            _transports: (server, client),
        };
        raw.key = raw.core.request_key().to_string();
        let hello = raw.core.hello(raw.now()).unwrap();
        let replies = raw.ask(hello.message).await;
        raw.open(replies);
        assert!(raw.core.is_open());
        let now = raw.now();
        let reset = raw
            .core
            .request(
                Operation::Env(LockstepRequest {
                    request_id: 0,
                    op: LockstepOp::Reset(LockstepReset::default()),
                }),
                now,
            )
            .unwrap();
        let replies = raw.ask(reset.message).await;
        raw.open(replies);
        raw
    }

    fn play_op(count: u32) -> Operation {
        let gym = served(Arc::new(Ticker::new(1, 1000)));
        Operation::Env(LockstepRequest {
            request_id: 0,
            op: LockstepOp::Play(Box::new(play(&gym, Vec::new(), 0, count))),
        })
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_play_retried_after_its_replies_were_lost_plays_nothing_again() {
        let env = Arc::new(Ticker::new(1, 1000));
        let mut raw = raw(Arc::clone(&env), 64 << 20).await;
        let now = raw.now();
        let sent = raw.core.request(play_op(6), now).unwrap();
        let lost = raw.ask(sent.message).await;
        assert_eq!(lost.len(), 6);
        let now = raw.now();
        let retried = raw.core.retry(sent.request_id, now).unwrap();
        let replies = raw.ask(retried).await;
        let (fresh, again, refused) = raw.open(replies);
        assert_eq!(refused, None);
        assert_eq!(
            fresh,
            vec![0, 1, 2, 3, 4, 5],
            "every tick, once, from the window"
        );
        assert!(again.is_empty());
        assert_eq!(env.steps.load(Ordering::SeqCst), 6, "the retry ran nothing");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_play_retried_while_it_runs_gets_each_tick_once_and_runs_once() {
        let mut toy = Ticker::new(1, 1000);
        toy.pause = Duration::from_millis(30);
        let env = Arc::new(toy);
        let mut raw = raw(Arc::clone(&env), 64 << 20).await;
        let now = raw.now();
        let sent = raw.core.request(play_op(8), now).unwrap();
        let first = {
            let session = raw.session.clone();
            let key = raw.key.clone();
            let message = sent.message.clone();
            tokio::spawn(async move {
                let replies = session
                    .get(&key)
                    .payload(message)
                    .consolidation(ConsolidationMode::None)
                    .timeout(Duration::from_secs(10))
                    .await
                    .unwrap();
                let mut out = Vec::new();
                while let Ok(reply) = replies.recv_async().await {
                    out.push(reply.result().unwrap().payload().to_bytes().into_owned());
                }
                out
            })
        };
        env.until_steps(3).await;
        let now = raw.now();
        let retried = raw.core.retry(sent.request_id, now).unwrap();
        let replies = raw.ask(retried).await;
        let (mut fresh, mut again, _) = raw.open(replies);
        let (more, dup, _) = raw.open(first.await.unwrap());
        fresh.extend(more);
        again.extend(dup);
        fresh.sort_unstable();
        assert_eq!(fresh, (0..8).collect::<Vec<u32>>(), "each tick once");
        assert_eq!(env.steps.load(Ordering::SeqCst), 8, "the play ran once");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_play_whose_replies_outgrow_the_window_is_refused_expired_on_a_retry() {
        let env = Arc::new(Ticker::new(1, 1000));
        let mut raw = raw(Arc::clone(&env), 512).await;
        let now = raw.now();
        let sent = raw.core.request(play_op(12), now).unwrap();
        let lost = raw.ask(sent.message).await;
        assert_eq!(lost.len(), 12, "the play itself runs and answers");
        let now = raw.now();
        let retried = raw.core.retry(sent.request_id, now).unwrap();
        let replies = raw.ask(retried).await;
        let (fresh, _, refused) = raw.open(replies);
        assert!(fresh.is_empty());
        let refused = refused.expect("a refusal");
        assert_eq!(refused.status, CtlStatus::Expired, "{refused:?}");
        assert_eq!(env.steps.load(Ordering::SeqCst), 12);
    }

    #[test]
    fn a_chunking_env_runs_only_from_a_server_that_hands_its_chunks_over() {
        let robot = ParticipantId::new("ticker").unwrap();
        let mut description = describe(
            &robot,
            &mut served(Arc::new(Ticker::new(1, 9))).map().clone(),
        )
        .unwrap();
        description.chunk_ticks = 16;
        let old = vec![version::PAIR_ENV_DESCRIBE.to_string()];
        let why = runnable(&description, &robot, &old).unwrap_err();
        assert!(why.contains("16 at a time"), "{why}");
        let this = version::pair_server_features(ServerKind::Env);
        assert!(runnable(&description, &robot, &this).is_ok());
        let plays_only = vec![version::PAIR_ENV_PLAY.to_string()];
        assert!(runnable(&description, &robot, &plays_only).is_err());
        let plans_only = vec![version::PAIR_ENV_CHUNK.to_string()];
        assert!(
            runnable(&description, &robot, &plans_only).is_ok(),
            "a server that takes plans runs a chunking env one tick per request"
        );
    }

    /// A model answering every row with a chunk of four of one action.
    struct Fours;

    #[async_trait::async_trait]
    impl crate::model::ModelHandler for Fours {
        async fn predict(
            &mut self,
            observation: crate::model::ModelObservation,
        ) -> crate::Result<Vec<rlmesh_spaces::SpaceValue>> {
            Ok(self.predict_chunked(observation).await?.actions)
        }

        async fn predict_chunked(
            &mut self,
            observation: crate::model::ModelObservation,
        ) -> crate::Result<crate::model::PredictFrames> {
            let rows = vec![crate::lockstep::served::tests::value(1.0, 0.0); observation.num_envs];
            Ok(crate::model::PredictFrames {
                actions: rows.clone(),
                replay: vec![rows; 3],
            })
        }
    }

    /// Hooks that read no tick, count the steps applied and keep the route's transport line.
    #[derive(Default)]
    struct Applied(std::sync::atomic::AtomicUsize, std::sync::Mutex<String>);

    #[async_trait::async_trait]
    impl crate::run::runtime::RuntimeHooks for Applied {
        async fn step_completed(
            &self,
            _event: crate::run::runtime::hooks::StepCompletedEvent,
        ) -> Result<(), crate::run::runtime::hooks::HookError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        async fn log(
            &self,
            event: crate::run::runtime::hooks::LogEvent,
        ) -> Result<(), crate::run::runtime::hooks::HookError> {
            if event.message.starts_with("env transport") {
                *self.1.lock().unwrap() = event.message;
            }
            Ok(())
        }

        fn stream_needs(
            &self,
            _route: &crate::run::runtime::hooks::RuntimeEnvContext,
        ) -> crate::run::runtime::StreamNeeds {
            crate::run::runtime::StreamNeeds::none()
        }
    }

    /// Runs a driver at a cadence of 4 on a one-lane env whose plays answer `reply`, returning
    /// the run's error, if any, and the steps it applied.
    async fn drive_lying(reply: LockstepTicks) -> (Result<(), String>, usize) {
        let gym = served(Arc::new(Ticker::new(1, 100)));
        let map = gym.map().clone();
        let handler: Arc<dyn LockstepHandler> = Arc::new(Lying(gym, reply));
        let hooks = Arc::new(Applied::default());
        let ran = drive(
            handler,
            map,
            Duration::from_secs(600),
            Arc::clone(&hooks) as _,
        )
        .await;
        (ran.map(drop), hooks.0.load(Ordering::SeqCst))
    }

    /// Runs a driver at a cadence of 4 for one 8-step episode on the env behind `handler`, each
    /// step's tick due within `step_timeout`.
    async fn drive(
        handler: Arc<dyn LockstepHandler>,
        map: crate::lockstep::GymMap,
        step_timeout: Duration,
        hooks: Arc<dyn crate::run::runtime::RuntimeHooks>,
    ) -> Result<Option<crate::clock::EnvTransport>, String> {
        let contract = map.info.contract.clone();
        let client = crate::lockstep::LockstepClient::new(
            Arc::new(DirectLink::new(Arc::downgrade(&handler))),
            map,
            rlmesh_session::wire::Epoch(0),
            rlmesh_session::wire::LeaseToken(0),
        );
        let spec = crate::run::runtime::RuntimeSessionSpec {
            session_id: "lying".into(),
            env_id: "lying".into(),
            env_component_id: "env".into(),
            model_component_id: "model".into(),
            driver_defaults: crate::editions::DriverDefaults::of(
                crate::editions::Edition::E2026_12,
            ),
            env_contract: contract.clone(),
            num_envs: 1,
            episode_seeds: Vec::new(),
            base_seed: Some(1),
            seed_key: String::new(),
            max_episodes: Some(1),
            trial_index_base: None,
            max_episode_steps: Some(8),
            max_episode_seconds: None,
            close_env_on_end: false,
            close_model_on_end: false,
            subset_step: false,
            limits: crate::run::runtime::RuntimeLimits {
                env_step_timeout: step_timeout,
                ..Default::default()
            },
        };
        let ran = crate::run::runtime::RuntimeDriver::new(
            spec,
            crate::model::local::LockstepEnv::new(client),
            Fours,
            contract,
            hooks,
        )
        .with_schedule(crate::run::runtime::ChunkSchedule::new(4, 0, 1, None).unwrap())
        .run()
        .await;
        drop(handler);
        ran.map(|report| report.transport)
            .map_err(|err| err.to_string())
    }

    /// Hooks that read every second step's render, count the steps applied and keep the
    /// route's transport line.
    #[derive(Default)]
    struct Rendering(std::sync::atomic::AtomicUsize, std::sync::Mutex<String>);

    #[async_trait::async_trait]
    impl crate::run::runtime::RuntimeHooks for Rendering {
        async fn step_completed(
            &self,
            _event: crate::run::runtime::hooks::StepCompletedEvent,
        ) -> Result<(), crate::run::runtime::hooks::HookError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        async fn log(
            &self,
            event: crate::run::runtime::hooks::LogEvent,
        ) -> Result<(), crate::run::runtime::hooks::HookError> {
            if event.message.starts_with("env transport") {
                *self.1.lock().unwrap() = event.message;
            }
            Ok(())
        }

        fn stream_needs(
            &self,
            _route: &crate::run::runtime::hooks::RuntimeEnvContext,
        ) -> crate::run::runtime::StreamNeeds {
            let mut needs = crate::run::runtime::StreamNeeds::none();
            needs.renders = Some(crate::run::runtime::hooks::RenderNeeds::every(2));
            needs
        }
    }

    async fn drive_ticker(
        env: Ticker,
        step_timeout: Duration,
        hooks: Arc<dyn crate::run::runtime::RuntimeHooks>,
    ) -> Result<Option<crate::clock::EnvTransport>, String> {
        let gym = served(Arc::new(env));
        let map = gym.map().clone();
        drive(Arc::new(gym), map, step_timeout, hooks).await
    }

    #[tokio::test(start_paused = true)]
    async fn a_play_longer_than_the_step_timeout_runs_when_each_tick_is_within_it() {
        let mut env = Ticker::new(1, 100);
        env.pause = Duration::from_millis(40);
        let hooks = Arc::new(Applied::default());
        let ran = drive_ticker(env, Duration::from_millis(100), Arc::clone(&hooks) as _).await;
        let transport = ran.expect("the run finishes").expect("it reached its env");
        assert_eq!(transport.kind, crate::clock::TransportKind::Plays);
        assert_eq!(
            (transport.plays, transport.played_ticks),
            (2, 8),
            "{transport:?}"
        );
        assert_eq!(
            hooks.0.load(Ordering::SeqCst),
            8,
            "two plays of 4 ticks, 160 ms each"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_just_under_the_timeout_is_not_failed_by_the_hold_after_it() {
        let mut env = Ticker::new(1, 100);
        env.pause = Duration::from_millis(95);
        let hooks = Arc::new(Applied::default());
        let ran = drive_ticker(env, Duration::from_millis(100), Arc::clone(&hooks) as _).await;
        let transport = ran.expect("the run finishes").expect("it reached its env");
        assert_eq!(transport.kind, crate::clock::TransportKind::Plays);
        assert_eq!(
            (transport.plays, transport.played_ticks),
            (2, 8),
            "{transport:?}"
        );
        assert_eq!(hooks.0.load(Ordering::SeqCst), 8);
    }

    /// On real time: a step that holds its thread cannot be modelled on a paused clock. Step 1
    /// takes 300 ms and step 2 holds its thread for 200 ms, each within the 400 ms timeout; step
    /// 1's tick must leave within its 10 ms hold (the hold's cap) while step 2 runs.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_step_that_holds_its_thread_does_not_withhold_the_tick_before_it() {
        let mut env = Ticker::new(1, 100);
        env.holds_thread = vec![
            (1, Duration::from_millis(300)),
            (2, Duration::from_millis(200)),
        ];
        let hooks = Arc::new(Applied::default());
        let ran = drive_ticker(env, Duration::from_millis(400), Arc::clone(&hooks) as _).await;
        let transport = ran
            .expect("each tick within its own deadline")
            .expect("it played");
        assert_eq!(transport.kind, crate::clock::TransportKind::Plays);
        assert_eq!(hooks.0.load(Ordering::SeqCst), 8);
    }

    #[tokio::test(start_paused = true)]
    async fn a_blocked_render_does_not_withhold_the_tick_before_it() {
        let mut env = Ticker::new(1, 100);
        env.render_pause = Duration::from_millis(150);
        let hooks = Arc::new(Rendering::default());
        let ran = drive_ticker(env, Duration::from_millis(100), Arc::clone(&hooks) as _).await;
        let err = ran.expect_err("the render after step 2 takes longer than its tick may");
        assert!(err.contains("at runtime step 2 "), "{err}");
        assert_eq!(
            hooks.0.load(Ordering::SeqCst),
            1,
            "step 1's tick left before the render"
        );
        assert_eq!(
            *hooks.1.lock().unwrap(),
            "env transport: plays chunks: 0 plays carried 0 ticks, 0 ticks stepped alone"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_stalled_step_times_out_at_its_own_tick() {
        let mut env = Ticker::new(1, 100);
        env.stall_at = Some((3, Duration::from_secs(10)));
        let hooks = Arc::new(Applied::default());
        let ran = drive_ticker(env, Duration::from_millis(100), Arc::clone(&hooks) as _).await;
        let err = ran.expect_err("step 3 stalls");
        assert!(
            err.contains("env.step timed out") && err.contains("at runtime step 3 "),
            "{err}"
        );
        assert_eq!(
            hooks.0.load(Ordering::SeqCst),
            2,
            "steps 1 and 2 were applied"
        );
        assert_eq!(
            *hooks.1.lock().unwrap(),
            "env transport: plays chunks: 0 plays carried 0 ticks, 0 ticks stepped alone"
        );
    }

    /// An env handler whose plays answer with `ticks` as the last reply.
    struct Lying(GymEnv, LockstepTicks);

    #[async_trait::async_trait]
    impl LockstepHandler for Lying {
        async fn handle(&self, request: Request) -> Result<LockstepReply, GymError> {
            self.0.handle(request).await
        }

        fn plays(&self) -> bool {
            true
        }

        async fn play(
            &self,
            _play: LockstepPlay,
            _out: &mut (dyn TickOut + '_),
            _cancel: &CancellationToken,
        ) -> Result<LockstepTicks, GymError> {
            Ok(self.1.clone())
        }
    }

    /// An env handler whose plays answer against the channel's rule: with an end on an interim
    /// answer and then a failure (`early`), or a last answer with no end.
    struct Misframed {
        gym: GymEnv,
        early: bool,
    }

    #[async_trait::async_trait]
    impl LockstepHandler for Misframed {
        async fn handle(&self, request: Request) -> Result<LockstepReply, GymError> {
            self.gym.handle(request).await
        }

        fn plays(&self) -> bool {
            true
        }

        async fn play(
            &self,
            play: LockstepPlay,
            out: &mut (dyn TickOut + '_),
            cancel: &CancellationToken,
        ) -> Result<LockstepTicks, GymError> {
            let mut honest = self.gym.play(play, &mut Collect::default(), cancel).await?;
            if self.early {
                out.send(honest)?;
                Err(GymError::Closed("the env broke after its answer".into()))
            } else {
                honest.end = None;
                Ok(honest)
            }
        }
    }

    /// Serves `handler` on the pair and reaches it as a driver does.
    async fn pair_handler(handler: &Arc<dyn LockstepHandler>, gym: &GymEnv, name: &str) -> Paired {
        let binding = bind_env(&format!("127.0.0.1:0/{name}"), false)
            .await
            .unwrap();
        let address = binding.address();
        let EnvBinding::Pair(server) = binding else {
            panic!("a pair binding");
        };
        let description = describe(&server.robot, &mut gym.map().clone()).unwrap();
        server.ready.send_replace(Phase::Serving(Ready {
            handler: Arc::downgrade(handler),
            description: Arc::new(description),
        }));
        std::mem::forget(server);
        reach(&address, None, Duration::from_secs(10), false, None)
            .await
            .unwrap()
            .expect("over the pair")
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_play_answer_whose_end_disagrees_with_the_channel_reaches_no_consumer() {
        for (early, name, why) in [
            (true, "early-end", "carries an end before its last answer"),
            (false, "no-end", "last answer carries no end"),
        ] {
            let gym = served(Arc::new(Ticker::new(1, 100)));
            let handler: Arc<dyn LockstepHandler> = Arc::new(Misframed {
                gym: served(Arc::new(Ticker::new(1, 100))),
                early,
            });
            let paired = pair_handler(&handler, &gym, name).await;
            reset(&paired.link, Vec::new()).await;
            let mut out = Collect::default();
            let refused = paired
                .link
                .play(play(&gym, Vec::new(), 0, 4), &mut out)
                .await
                .expect_err(name)
                .to_string();
            assert!(refused.contains(why), "{name}: {refused}");
            assert!(
                out.ticks.is_empty(),
                "{name}: no tick of the bad answer reached the consumer"
            );
        }
    }

    #[tokio::test]
    async fn an_empty_render_in_a_play_reply_reads_as_no_frame() {
        use rlmesh_session::wire::{PlayEnd, TickLanes, TickParts, TickRender};
        use rlmesh_spaces::leaves::encode_leaf_slab;

        use crate::lockstep::served::tests::{space, value};
        let gym = served(Arc::new(Ticker::new(1, 100)));
        let map = gym.map().clone();
        let reply = LockstepTicks {
            first: 0,
            count: 2,
            reward: Bytes::from(vec![0_u8; 16]),
            terminated: Bytes::from(vec![0_u8; 2]),
            truncated: Bytes::from(vec![0_u8; 2]),
            info_json: vec![String::new(); 2],
            timing: vec![Default::default(); 2],
            observations: vec![TickParts {
                tick: 1,
                parts: crate::lockstep::served::tagged(
                    &map.observation,
                    crate::lockstep::map::pack(
                        &map.observation,
                        &encode_leaf_slab(&[value(0.0, 0.0)], &space()).unwrap(),
                        1,
                    )
                    .unwrap(),
                ),
            }],
            renders: vec![TickRender {
                tick: 1,
                lane: 0,
                png: Bytes::new(),
            }],
            end: Some(PlayEnd {
                played: 2,
                stop: PlayStop::Count,
            }),
        };
        let handler: Arc<dyn LockstepHandler> = Arc::new(Lying(gym, reply));
        let client = crate::lockstep::LockstepClient::new(
            Arc::new(DirectLink::new(Arc::downgrade(&handler))),
            map,
            rlmesh_session::wire::Epoch(0),
            rlmesh_session::wire::LeaseToken(0),
        );
        let actions: Vec<Vec<Bytes>> = (0..2)
            .map(|_| encode_leaf_slab(&[value(1.0, 0.0)], &space()).unwrap())
            .collect();
        let asks = crate::lockstep::PlayAsks {
            renders: vec![TickLanes {
                tick: 1,
                lanes: vec![0],
            }],
            ..crate::lockstep::PlayAsks::default()
        };
        let mut frames = Vec::new();
        client
            .play_leaves(&[], 0, &actions, asks, &mut |tick| {
                frames.push(tick.renders.len());
                Ok(())
            })
            .await
            .unwrap();
        assert_eq!(frames, [0, 0], "an empty PNG is no frame");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_driver_applies_no_tick_of_a_final_reply_that_does_not_check() {
        use rlmesh_session::wire::{PlayEnd, TickParts};
        use rlmesh_spaces::leaves::encode_leaf_slab;

        use crate::lockstep::served::tests::{space, value};
        let map = served(Arc::new(Ticker::new(1, 100))).map().clone();
        let observation = |tick: u32| TickParts {
            tick,
            parts: crate::lockstep::served::tagged(
                &map.observation,
                crate::lockstep::map::pack(
                    &map.observation,
                    &encode_leaf_slab(&[value(0.0, 0.0)], &space()).unwrap(),
                    1,
                )
                .unwrap(),
            ),
        };
        let ticks = |count: u32, observed: Vec<TickParts>, played: u32| LockstepTicks {
            first: 0,
            count,
            reward: Bytes::from(vec![0_u8; 8 * count as usize]),
            terminated: Bytes::from(vec![0_u8; count as usize]),
            truncated: Bytes::from(vec![0_u8; count as usize]),
            info_json: vec![String::new(); count as usize],
            timing: vec![Default::default(); count as usize],
            observations: observed,
            renders: Vec::new(),
            end: Some(PlayEnd {
                played,
                stop: PlayStop::Count,
            }),
        };
        let cases = [
            (
                "claims fewer ticks than it carries",
                ticks(4, vec![observation(3)], 3),
            ),
            ("leaves out the stop observation", ticks(4, Vec::new(), 4)),
            (
                "carries a tick past the request",
                ticks(5, vec![observation(4)], 5),
            ),
        ];
        for (name, reply) in cases {
            let (ran, applied) = drive_lying(reply).await;
            let err = ran.expect_err(name);
            assert!(err.contains("a play's reply"), "{name}: {err}");
            assert_eq!(applied, 0, "{name}: no tick of the reply reached the run");
        }
    }

    #[tokio::test]
    async fn a_client_refuses_a_reply_that_skips_a_tick_drops_a_needed_observation_or_lies_about_its_end()
     {
        use rlmesh_session::wire::{PlayEnd, TickParts};
        use rlmesh_spaces::leaves::encode_leaf_slab;

        use crate::lockstep::served::tests::{space, value};
        let gym = served(Arc::new(Ticker::new(1, 100)));
        let map = gym.map().clone();
        let observation = |tick: u32| TickParts {
            tick,
            parts: crate::lockstep::served::tagged(
                &map.observation,
                crate::lockstep::map::pack(
                    &map.observation,
                    &encode_leaf_slab(&[value(0.0, 0.0)], &space()).unwrap(),
                    1,
                )
                .unwrap(),
            ),
        };
        let ticks =
            |first: u32, count: u32, observed: Vec<TickParts>, end: PlayEnd| LockstepTicks {
                first,
                count,
                reward: Bytes::from(vec![0_u8; 8 * count as usize]),
                terminated: Bytes::from(vec![0_u8; count as usize]),
                truncated: Bytes::from(vec![0_u8; count as usize]),
                info_json: vec![String::new(); count as usize],
                timing: vec![Default::default(); count as usize],
                observations: observed,
                renders: Vec::new(),
                end: Some(end),
            };
        let count_end = |played| PlayEnd {
            played,
            stop: PlayStop::Count,
        };
        let cases = [
            (
                "a skipped tick",
                ticks(1, 2, vec![observation(2)], count_end(2)),
                "tick 1 where tick 0",
            ),
            (
                "no stop observation",
                ticks(0, 2, Vec::new(), count_end(2)),
                "the one it stopped at",
            ),
            (
                "a short count",
                ticks(0, 1, vec![observation(0)], count_end(1)),
                "Count after 1 of 2",
            ),
            (
                "a needed observation",
                ticks(0, 2, vec![observation(1)], count_end(2)),
                "tick 0, which the driver asked for",
            ),
        ];
        let actions: Vec<Vec<Bytes>> = (0..2)
            .map(|_| encode_leaf_slab(&[value(1.0, 0.0)], &space()).unwrap())
            .collect();
        for (name, reply, why) in cases {
            let handler: Arc<dyn LockstepHandler> =
                Arc::new(Lying(served(Arc::new(Ticker::new(1, 100))), reply));
            let client = crate::lockstep::LockstepClient::new(
                Arc::new(DirectLink::new(Arc::downgrade(&handler))),
                map.clone(),
                rlmesh_session::wire::Epoch(0),
                rlmesh_session::wire::LeaseToken(0),
            );
            let asks = crate::lockstep::PlayAsks {
                observe_at: if name == "a needed observation" {
                    vec![0]
                } else {
                    Vec::new()
                },
                observe_stop: true,
                ..crate::lockstep::PlayAsks::default()
            };
            let refused = client
                .play_leaves(&[], 0, &actions, asks, &mut |_| Ok(()))
                .await;
            let err = refused.expect_err(name).to_string();
            assert!(err.contains(why), "{name}: {err}");
        }
    }

    async fn client(
        env: Arc<Ticker>,
        name: &str,
    ) -> (crate::lockstep::LockstepClient, CancellationToken) {
        let binding = bind_env(&format!("127.0.0.1:0/{name}"), false)
            .await
            .unwrap();
        let address = binding.address();
        let shutdown = CancellationToken::new();
        tokio::spawn(binding.serve(env, ServeOptions::default(), shutdown.clone()));
        let client = crate::lockstep::connect(&address, crate::lockstep::ConnectOptions::default())
            .await
            .unwrap();
        (client, shutdown)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_clients_play_decodes_the_ticks_its_twin_steps_one_request_at_a_time() {
        use rlmesh_spaces::leaves::encode_leaf_slab;

        use crate::lockstep::served::tests::{space, value};
        let actions: Vec<Vec<Bytes>> = [0.5_f32, 1.5, 2.5, 3.5, 4.5]
            .iter()
            .map(|&a| encode_leaf_slab(&[value(a, 0.0)], &space()).unwrap())
            .collect();
        let (played, stop_played) = client(Arc::new(Ticker::new(1, 4)), "played").await;
        let (stepped, stop_stepped) = client(Arc::new(Ticker::new(1, 4)), "stepped").await;
        assert!(played.plays());
        played.reset_leaves(&[], &[7], None, None).await.unwrap();
        stepped.reset_leaves(&[], &[7], None, None).await.unwrap();
        let mut ticks = Vec::new();
        let end = played
            .play_leaves(
                &[],
                0,
                &actions,
                crate::lockstep::PlayAsks {
                    observe_every: true,
                    max_reply_bytes: 1 << 20,
                    ..crate::lockstep::PlayAsks::default()
                },
                &mut |tick| {
                    ticks.push(tick);
                    Ok(())
                },
            )
            .await
            .unwrap();
        assert_eq!((end.played, end.stop), (4, PlayStop::EpisodeEnd));
        assert_eq!(ticks.len(), 4);
        for (tick, action) in ticks.iter().zip(&actions) {
            let step = stepped.step_leaves(&[], action, None).await.unwrap();
            assert_eq!(tick.observation.as_ref(), Some(&step.observation));
            assert_eq!(
                (&tick.rewards, &tick.terminated, &tick.truncated, &tick.info),
                (&step.rewards, &step.terminated, &step.truncated, &step.info)
            );
        }
        stop_played.cancel();
        stop_stepped.cancel();
    }

    mod apart;
}
