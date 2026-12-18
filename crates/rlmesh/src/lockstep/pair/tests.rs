use super::*;

fn parsed(text: &str) -> Address {
    Address::participant(text).unwrap()
}

#[test]
fn a_route_names_its_drivers_stably_and_two_in_one_process_apart() {
    let address = parsed("127.0.0.1:7000/eval/cartpole");
    let first = SlotGuard::take(&address);
    let second = SlotGuard::take(&address);
    assert_ne!(first.name, second.name);
    assert!(first.name.as_str().starts_with("driver-"), "{}", first.name);
    assert!(first.name.as_str().ends_with("-1"), "{}", first.name);
    let first_name = first.name.clone();
    drop(first);
    let again = SlotGuard::take(&address);
    assert_eq!(again.name, first_name, "a freed slot is taken again");
    let other = SlotGuard::take(&parsed("127.0.0.1:7000/eval/pendulum"));
    assert_ne!(
        other.name.as_str().split('-').nth(1),
        again.name.as_str().split('-').nth(1)
    );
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
fn the_switches_read_their_variables() {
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

    fn space() -> SpaceSpec {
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

    fn value(v: f32) -> SpaceValue {
        let bytes = [v, -v].iter().flat_map(|x| x.to_le_bytes()).collect();
        SpaceValue::Box(Tensor::from_vec(bytes, vec![2], DType::Float32).unwrap())
    }

    fn contract() -> EnvContract {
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
    struct Counting {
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

    fn mapped(robot: &ParticipantId) -> (GymMap, LockstepDescription) {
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
            order: tokio::sync::RwLock::new(()),
            describes: AtomicU64::new(0),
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
