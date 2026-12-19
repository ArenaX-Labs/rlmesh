//! A listening pair server and peers on another revision, over real Zenoh on loopback: a pair
//! client on another pair revision is refused naming both, and a driver from before the pair,
//! which waits for a session host, is warned of by the server naming both session revisions.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use rlmesh_session::channel::{Call, ListenOptions, Serving, handler_fn, listen};
use rlmesh_session::crypto::suite::CLASSICAL_ID;
use rlmesh_session::transport::{Transport, TransportConfig, TransportTuning};
use rlmesh_session::wire::version::{
    PAIR_REVISION, PAIR_SINCE_WIRE_REVISION, WIRE_REVISION, session_participant_at_pair,
};
use rlmesh_session::wire::{
    Answer, ChannelHandshake, CtlStatus, LockstepResponse, LockstepResult, ParticipantId, Profile,
    ServerKind, codec,
};
use tokio::sync::Notify;

#[derive(Clone, Default)]
struct Captured(Arc<(Mutex<Vec<u8>>, Notify)>);

impl Write for Captured {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.0.lock().unwrap().extend_from_slice(buf);
        self.0.1.notify_one();
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Captured {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.0.lock().unwrap()).into_owned()
    }

    async fn until_contains(&self, expected: &str) {
        let wait = async {
            while !self.text().contains(expected) {
                self.0.1.notified().await;
            }
        };
        tokio::time::timeout(Duration::from_secs(5), wait)
            .await
            .unwrap_or_else(|_| panic!("no {expected:?} within 5 s: {:?}", self.text()));
    }
}

async fn server() -> Serving {
    listen(
        "127.0.0.1:0/eval/cartpole",
        ServerKind::Env,
        handler_fn(|_call: Call| async {
            Ok(Answer::Env(LockstepResponse {
                request_id: 0,
                result: LockstepResult::Frame(Bytes::from_static(b"ok")),
            }))
        }),
        ListenOptions::default(),
    )
    .await
    .unwrap()
}

async fn link_to(serving: &Serving) -> Transport {
    let address = serving.address().unwrap();
    Transport::open(
        &TransportConfig::shared(&[], &[&format!("tcp/{}", address.base)]).with_tuning(
            TransportTuning {
                client: true,
                link: address.link_auth(),
                ..TransportTuning::default()
            },
        ),
    )
    .await
    .unwrap()
}

fn session_prefix(serving: &Serving) -> String {
    let request = serving.request_key();
    request
        .strip_suffix("/l/cartpole")
        .expect("an env's key")
        .to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pair_client_on_another_pair_revision_is_refused_naming_both() {
    let serving = server().await;
    let transport = link_to(&serving).await;
    let request = codec::encode_channel_handshake(&ChannelHandshake {
        client: ParticipantId::new("driver").unwrap(),
        noise: vec![7; 48],
        profile: Profile::Pair,
        pair_revision: PAIR_REVISION + 1,
        wire_revision: WIRE_REVISION,
        server: Some(ParticipantId::new("cartpole").unwrap()),
        suite: CLASSICAL_ID,
        offered_suites: vec![CLASSICAL_ID],
    });
    let replies = transport
        .control()
        .get(format!("{}/hs", session_prefix(&serving)))
        .payload(request)
        .timeout(Duration::from_secs(2))
        .await
        .unwrap();
    let reply = replies.recv_async().await.unwrap();
    let bytes = reply.result().unwrap().payload().to_bytes().into_owned();
    let refusal = codec::decode_handshake_reply(&bytes).unwrap().unwrap_err();
    assert_eq!(refusal.status, CtlStatus::Incompatible);
    for named in [
        format!("pair revision {}", PAIR_REVISION + 1),
        format!("pair revision {PAIR_REVISION}"),
        "rebuild both from the same release".to_string(),
    ] {
        assert!(refusal.message.contains(&named), "{}", refusal.message);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_driver_waiting_for_a_session_host_at_a_pair_server_is_warned_of_once_by_name() {
    let captured = Captured::default();
    let writer = captured.clone();
    tracing_subscriber::fmt()
        .with_writer(move || writer.clone())
        .with_max_level(tracing::Level::WARN)
        .with_ansi(false)
        .init();
    let serving = server().await;
    let transport = link_to(&serving).await;
    let prefix = session_prefix(&serving);
    let token = format!("{prefix}/p/driver-old");
    let first = transport
        .control()
        .liveliness()
        .declare_token(&token)
        .await
        .unwrap();
    let expected = session_participant_at_pair("driver-old", "cartpole", ServerKind::Env);
    captured.until_contains(&expected).await;
    for named in [
        format!("session wire revision {}", PAIR_SINCE_WIRE_REVISION - 1),
        format!("session wire revision {WIRE_REVISION}"),
        format!("pair revision {PAIR_REVISION}"),
    ] {
        assert!(expected.contains(&named), "{expected}");
    }

    first.undeclare().await.unwrap();
    let again = transport
        .control()
        .liveliness()
        .declare_token(&token)
        .await
        .unwrap();
    // One link delivers the tokens in order: once the later one is warned of, the earlier is seen.
    let other = transport
        .control()
        .liveliness()
        .declare_token(format!("{prefix}/p/driver-other"))
        .await
        .unwrap();
    captured
        .until_contains(&session_participant_at_pair(
            "driver-other",
            "cartpole",
            ServerKind::Env,
        ))
        .await;
    assert_eq!(captured.text().matches(&expected).count(), 1);
    drop((again, other));
}
