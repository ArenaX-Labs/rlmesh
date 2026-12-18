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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_driver_that_finds_no_env_by_its_deadline_times_out_and_hosts_nothing() {
    let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = free.local_addr().unwrap().port();
    drop(free);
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
            async move { new.call(step(1), None).await }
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
