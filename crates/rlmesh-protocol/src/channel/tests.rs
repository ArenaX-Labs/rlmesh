mod client;
mod decode;
mod join;
mod liveness;
mod order;
#[cfg(feature = "std")]
mod parts;
mod requests;
mod split;
mod suites;
#[cfg(feature = "x25519-mlkem768-experimental")]
mod suites_hybrid;

use super::*;
use crate::crypto::StaticKeypair;
use crate::crypto::testing::TestRng;
use crate::wire::channel::{Answer, Operation};
use crate::wire::{
    CtlStatus, LockstepOp, LockstepRequest, LockstepResponse, LockstepResult, LockstepStep,
};

impl PartialEq for Joined {
    fn eq(&self, other: &Self) -> bool {
        self.answer().ok() == other.answer().ok()
    }
}

const SECOND: u64 = 1_000_000_000;

fn pid(id: &str) -> ParticipantId {
    ParticipantId::new(id).expect("id")
}

fn address(kind: ServerKind) -> Address {
    Address {
        tenant: TenantId::new("acme").expect("tenant"),
        session: SessionId::named("eval"),
        server: pid(match kind {
            ServerKind::Env => "cartpole",
            ServerKind::Model => "policy",
        }),
        kind,
    }
}

fn keypair(seed: u8) -> StaticKeypair {
    StaticKeypair::from_private(&mut [seed; 32])
}

fn step(n: u64) -> Operation {
    Operation::Env(LockstepRequest {
        request_id: 0,
        op: LockstepOp::Step(LockstepStep {
            step: n,
            ..LockstepStep::default()
        }),
    })
}

fn frame(byte: u8) -> Answer {
    Answer::Env(LockstepResponse {
        request_id: 0,
        result: LockstepResult::Frame(bytes::Bytes::from(vec![byte; 4])),
    })
}

/// A server and the transport around it: queries numbered, replies routed back by query.
struct Rig {
    server: ChannelServer,
    rng: TestRng,
    next_query: u64,
    now: u64,
}

/// What one query got back.
#[derive(Debug, Default)]
struct Answered {
    messages: Vec<Vec<u8>>,
    finished: bool,
}

impl Rig {
    fn new(kind: ServerKind) -> Self {
        Self::with(ServerConfig::new(address(kind), Clients::Any))
    }

    fn with(config: ServerConfig) -> Self {
        Self {
            server: ChannelServer::new(keypair(1), config),
            rng: TestRng::new(9),
            next_query: 0,
            now: SECOND,
        }
    }

    fn client_config(&self, name: &str) -> ClientConfig {
        ClientConfig::new(self.server.config().address.clone(), pid(name))
    }

    fn dial(
        &mut self,
        seed: u8,
        config: ClientConfig,
    ) -> (Result<ChannelClient, ChannelError>, Vec<u8>) {
        self.dial_with(seed, seed, config)
    }

    /// Dials with static key `seed` and the initiator's randomness from `draw`.
    fn dial_with(
        &mut self,
        draw: u8,
        seed: u8,
        config: ClientConfig,
    ) -> (Result<ChannelClient, ChannelError>, Vec<u8>) {
        let (handshake, msg1) = ClientHandshake::start(
            &mut TestRng::new(draw),
            &keypair(seed),
            keypair(1).public(),
            config,
        )
        .expect("start");
        let answer = self.server.handshake(&mut self.rng, &msg1, self.now);
        (handshake.finish(&answer.reply, self.now), msg1)
    }

    /// A client with static key `seed` joined and welcomed.
    fn join(&mut self, seed: u8, name: &str) -> ChannelClient {
        self.join_as(seed, self.client_config(name))
    }

    fn join_as(&mut self, seed: u8, config: ClientConfig) -> ChannelClient {
        let mut client = self.dial(seed, config).0.expect("joined");
        let hello = client.hello(self.now).expect("hello");
        let (events, got) = self.send(&hello.message);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, ServerEvent::Opened { .. })),
            "{events:?}"
        );
        assert_eq!(
            self.take(&mut client, &got),
            vec![Incoming::Welcome {
                generation: client.generation()
            }]
        );
        client
    }

    fn query(&mut self) -> QueryId {
        self.next_query += 1;
        QueryId(self.next_query)
    }

    /// Delivers `msg` as a new query: the server's events, and what that query got.
    fn send(&mut self, msg: &[u8]) -> (Vec<ServerEvent>, Answered) {
        let query = self.query();
        let events = self.server.receive(query, msg.to_vec(), self.now);
        let got = answered(&events, query);
        (events, got)
    }

    fn take(&self, client: &mut ChannelClient, got: &Answered) -> Vec<Incoming> {
        got.messages
            .iter()
            .map(|m| client.open(m.clone(), self.now).expect("opens"))
            .collect()
    }
}

fn answered(events: &[ServerEvent], query: QueryId) -> Answered {
    let mut got = Answered::default();
    for event in events {
        match event {
            ServerEvent::Send {
                query: q,
                message,
                last,
            } if *q == query => {
                got.messages.push(message.seal().expect("seal"));
                got.finished |= *last;
            }
            ServerEvent::Hint { query: q, reply } if *q == query => {
                got.messages.push(reply.clone());
                got.finished = true;
            }
            ServerEvent::Finish { query: q } if *q == query => got.finished = true,
            _ => {}
        }
    }
    got
}

fn runs(events: &[ServerEvent]) -> Vec<(u32, u64)> {
    events
        .iter()
        .filter_map(|e| match e {
            ServerEvent::Run {
                generation,
                request_id,
                ..
            } => Some((*generation, *request_id)),
            _ => None,
        })
        .collect()
}

fn refusal(incoming: &[Incoming]) -> CtlStatus {
    match incoming {
        [
            Incoming::Reply {
                result: Err(err),
                last: true,
                ..
            },
        ] => err.status,
        other => panic!("not one refusal: {other:?}"),
    }
}

#[test]
fn a_client_and_a_server_join_and_step() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    assert_eq!(client.generation(), 1);
    assert_eq!(client.accept().security, Some(DEFAULT_SECURITY));
    assert_eq!(
        client.request_key(),
        "rlmesh/v2/acme/s/".to_string() + &SessionId::named("eval").to_string() + "/l/cartpole"
    );
    let out = client.request(step(1), rig.now).expect("request");
    let (events, got) = rig.send(&out.message);
    assert_eq!(runs(&events), vec![(1, out.request_id)]);
    assert!(got.messages.is_empty() && !got.finished);
    let events = rig
        .server
        .reply(1, out.request_id, Ok(frame(7)), true, rig.now);
    let got = answered(&events, QueryId(rig.next_query));
    assert!(got.finished);
    assert_eq!(
        rig.take(&mut client, &got),
        vec![Incoming::Reply {
            request_id: out.request_id,
            index: 0,
            last: true,
            result: Ok(frame(7)),
        }]
    );
    assert!(client.in_flight().is_empty());
}

#[test]
fn an_operation_travels_at_the_connection_level_and_control_always_encrypted() {
    use crate::crypto::sealed::Header;
    for security in [Security::Mac, Security::Seal] {
        let mut config = ServerConfig::new(address(ServerKind::Env), Clients::Any);
        config.security = security;
        let mut rig = Rig::with(config);
        let mut client = rig.join(2, "driver");
        let hello_level = Header::parse(&client.request(step(1), rig.now).expect("step").message)
            .expect("header");
        assert_eq!(hello_level.kind, Kind::ChannelRequest);
        assert_eq!(hello_level.encrypted, security == Security::Seal);
        let keep = client.close(rig.now).expect("close");
        let header = Header::parse(&keep.message).expect("header");
        assert_eq!(header.kind, Kind::ChannelControl);
        assert!(header.encrypted);
    }
}
