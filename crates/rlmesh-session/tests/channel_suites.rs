//! The pair channel's crypto suites over real Zenoh on loopback: what each side reports, the
//! handshake bound a newer client meets, and the allow-list from the environment.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::time::Duration;

use bytes::Bytes;
use rlmesh_session::channel::{
    Call, DialOptions, Error, ListenOptions, SUITES_VAR, Serving, connect, handler_fn, listen,
};
use rlmesh_session::crypto::suite::{CLASSICAL_ID, Suite, Suites};
use rlmesh_session::transport::{Transport, TransportConfig, TransportTuning};
use rlmesh_session::wire::{
    Answer, ChannelHandshake, CtlStatus, LockstepResponse, LockstepResult, ParticipantId, Profile,
    ServerKind, codec,
};
use tokio::sync::Mutex;

static ENV: Mutex<()> = Mutex::const_new(());

fn dial() -> DialOptions {
    DialOptions {
        ride: false,
        timeout: Duration::from_secs(10),
        ..DialOptions::default()
    }
}

async fn server(options: ListenOptions) -> Result<Serving, Error> {
    listen(
        "127.0.0.1:0/eval/cartpole",
        ServerKind::Env,
        handler_fn(|_call: Call| async {
            Ok(Answer::Env(LockstepResponse {
                request_id: 0,
                result: LockstepResult::Frame(Bytes::from_static(b"ok")),
            }))
        }),
        options,
    )
    .await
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

fn handshake_key(serving: &Serving) -> String {
    let request = serving.request_key();
    let base = request.strip_suffix("/l/cartpole").expect("an env's key");
    format!("{base}/hs")
}

/// A request from a client of a later release: a suite this build lacks, chosen from an offer
/// that also holds classical, with a msg 1 of `noise` bytes.
fn newer_request(noise: usize) -> Vec<u8> {
    codec::encode_channel_handshake(&ChannelHandshake {
        client: ParticipantId::new("driver").unwrap(),
        noise: vec![7; noise],
        profile: Profile::Pair,
        pair_revision: rlmesh_session::wire::version::PAIR_REVISION,
        wire_revision: rlmesh_session::wire::version::WIRE_REVISION,
        server: Some(ParticipantId::new("cartpole").unwrap()),
        suite: 77,
        offered_suites: vec![CLASSICAL_ID, 77],
    })
}

async fn replies(transport: &Transport, key: &str, payload: Vec<u8>) -> Vec<Vec<u8>> {
    let replies = transport
        .control()
        .get(key)
        .payload(payload)
        .timeout(Duration::from_secs(2))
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_server_and_a_client_report_the_suite_and_level_they_ran() {
    let _env = ENV.lock().await;
    let serving = server(ListenOptions::default()).await.unwrap();
    let client = connect(&serving.invite().unwrap(), ServerKind::Env, dial())
        .await
        .unwrap();
    assert_eq!(client.suite(), Suite::Classical);
    assert_eq!(client.accept().suites, [CLASSICAL_ID]);
    let open = serving.connections();
    assert_eq!(open.len(), 1);
    assert_eq!(open[0].generation, client.generation());
    assert_eq!(open[0].suite, Suite::Classical);
    assert_eq!(Some(open[0].security), client.security());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_newer_clients_handshake_up_to_the_bound_is_refused_readably_and_a_larger_one_dropped() {
    let _env = ENV.lock().await;
    let serving = server(ListenOptions::default()).await.unwrap();
    let transport = link_to(&serving).await;
    let key = handshake_key(&serving);

    let request = newer_request(15 << 10);
    assert!(request.len() > 4 << 10 && request.len() <= 16 << 10);
    let got = replies(&transport, &key, request).await;
    assert_eq!(got.len(), 1, "one readable answer");
    let refusal = codec::decode_handshake_reply(&got[0]).unwrap().unwrap_err();
    assert_eq!(refusal.status, CtlStatus::Incompatible);
    assert!(refusal.message.contains("suite 77"), "{}", refusal.message);
    assert_eq!(
        codec::decode_handshake_reply_suites(&got[0]),
        [CLASSICAL_ID]
    );

    let before = serving.stats().oversized;
    let got = replies(&transport, &key, newer_request(16 << 10)).await;
    assert!(got.is_empty(), "dropped unread");
    assert_eq!(serving.stats().oversized, before + 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[allow(unsafe_code)]
async fn the_suites_come_from_the_option_else_the_environment_and_an_unknown_name_is_refused() {
    let _env = ENV.lock().await;
    // SAFETY: every test in this binary that reads the environment holds `ENV`.
    unsafe { std::env::set_var(SUITES_VAR, "classical, quantum") };
    let refused = server(ListenOptions::default()).await;
    let dialled = connect("127.0.0.1:1/eval/cartpole", ServerKind::Env, dial()).await;
    let explicit = server(ListenOptions {
        suites: Some(Suites::default()),
        ..ListenOptions::default()
    })
    .await;
    // SAFETY: as above.
    unsafe { std::env::set_var(SUITES_VAR, "Classical") };
    let from_env = server(ListenOptions::default()).await;
    for err in [refused.err().unwrap(), dialled.err().unwrap()] {
        let text = err.to_string();
        assert!(
            text.contains(SUITES_VAR) && text.contains("quantum"),
            "{text}"
        );
    }
    let explicit = explicit.unwrap();
    assert_eq!(explicit.config().suites, Suites::default());
    let from_env = from_env.unwrap();
    assert_eq!(from_env.config().suites, Suites::default());
    let client = connect(&from_env.invite().unwrap(), ServerKind::Env, dial()).await;
    // SAFETY: as above.
    unsafe { std::env::remove_var(SUITES_VAR) };
    assert_eq!(client.unwrap().suite(), Suite::Classical);
}

#[cfg(feature = "x25519-mlkem768-experimental")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_hybrid_pair_joins_over_loopback_and_a_classical_guess_redials_onto_it() {
    let _env = ENV.lock().await;
    let both = Suites::parse("classical,x25519-mlkem768-hfs-experimental").unwrap();
    let serving = server(ListenOptions {
        suites: Some(both.clone()),
        ..ListenOptions::default()
    })
    .await
    .unwrap();
    let invite = serving.invite().unwrap();
    for (guess, handshakes) in [(None, 1), (Some(Suite::Classical), 2)] {
        let before = serving.stats().handshakes;
        let client = connect(
            &invite,
            ServerKind::Env,
            DialOptions {
                suites: Some(both.clone()),
                suite: guess,
                ..dial()
            },
        )
        .await
        .unwrap();
        assert_eq!(
            client.suite(),
            Suite::HybridMlKem768Experimental,
            "{guess:?}"
        );
        assert_eq!(
            serving.stats().handshakes - before,
            handshakes,
            "{guess:?}: a classical guess is refused, then redialled onto hybrid"
        );
        client.close().await;
    }
    let classical = connect(&invite, ServerKind::Env, dial()).await.unwrap();
    assert_eq!(
        classical.suite(),
        Suite::Classical,
        "the client allows classical only"
    );
    assert_eq!(serving.connections()[0].suite, Suite::Classical);
    let required = server(ListenOptions {
        suites: Some(Suites::parse("x25519-mlkem768-hfs-experimental").unwrap()),
        ..ListenOptions::default()
    })
    .await;
    let Err(err) = required else {
        panic!("integrity payloads refused")
    };
    let err = err.to_string();
    assert!(err.contains("RLMESH_PAIR_ALLOW_PQ_INTEGRITY"), "{err}");
}

/// Every error a dial can return formats without the address's key, whatever its extensions,
/// even when the caller hands `Connection::open` the full invite as the name of what it dialled.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_dial_error_shows_the_key_of_the_address_it_dialled() {
    use rlmesh_session::address::{AddressKey, launch_identity};
    use rlmesh_session::auth::Credential;
    use rlmesh_session::channel::Connection;
    use rlmesh_session::channel::core::Address as ChannelAddress;
    use rlmesh_session::wire::SessionId;
    let _env = ENV.lock().await;
    let serving = server(ListenOptions::default()).await.unwrap();
    let invite = serving.invite().unwrap();
    let (_, key) = launch_identity().unwrap();
    let key_text = key.to_string();
    let (secret, host) = key_text.split_once('.').unwrap();
    let keyed = format!("127.0.0.1:1/eval#{key_text}.naamy/env");
    let transport = link_to(&serving).await;
    let nobody = ChannelAddress {
        tenant: rlmesh_session::wire::TenantId::new("local").unwrap(),
        session: SessionId::named("nobody-here"),
        server: ParticipantId::new("env").unwrap(),
        kind: ServerKind::Env,
    };
    let credential: Credential = key.credential();
    let opened = Connection::open(
        transport,
        true,
        nobody,
        &credential,
        &keyed,
        tokio::time::Instant::now() + Duration::from_millis(300),
        dial(),
    )
    .await;
    let mut errors = vec![opened.expect_err("nobody answers")];
    errors.push(
        connect(
            &keyed,
            ServerKind::Env,
            DialOptions {
                timeout: Duration::from_millis(300),
                ..dial()
            },
        )
        .await
        .expect_err("nobody listens"),
    );
    let critical = invite.replacen("/cartpole", ".crlmy/cartpole", 1);
    errors.push(
        connect(&critical, ServerKind::Env, dial())
            .await
            .expect_err("refused"),
    );
    let _ = AddressKey::of;
    for err in &errors {
        for shown in [err.to_string(), format!("{err:?}")] {
            for part in [secret, host, ".naamy", "my/"] {
                assert!(!shown.contains(part), "{part} in {shown}");
            }
        }
    }
    let shown = errors[2].to_string();
    assert!(shown.contains("\"rl\""), "{shown}");
    let (invite_secret, _) = invite.split_once('#').unwrap().1.split_once('.').unwrap();
    assert!(!shown.contains(invite_secret), "{shown}");
}

#[cfg(feature = "x25519-mlkem768-experimental")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_hybrid_guess_its_own_list_leaves_out_is_refused_never_replaced() {
    let _env = ENV.lock().await;
    let serving = server(ListenOptions::default()).await.unwrap();
    let before = serving.stats().handshakes;
    let refused = connect(
        &serving.invite().unwrap(),
        ServerKind::Env,
        DialOptions {
            suites: Some(Suites::default()),
            suite: Some(Suite::HybridMlKem768Experimental),
            ..dial()
        },
    )
    .await;
    let Err(err) = refused else {
        panic!("a guess outside the list dialled")
    };
    assert!(err.to_string().contains("leave out"), "{err}");
    assert_eq!(serving.stats().handshakes, before, "nothing sent");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[allow(unsafe_code)]
async fn invalid_pair_variables_are_errors_naming_them_and_blank_ones_are_unset() {
    use rlmesh_session::channel::{PQ_INTEGRITY_VAR, pq_integrity_from_env, suites_from_env};
    let _env = ENV.lock().await;
    let set = |var: &str, value: &std::ffi::OsStr| {
        // SAFETY: every test in this binary that reads the environment holds `ENV`.
        unsafe { std::env::set_var(var, value) }
    };
    for blank in ["", "   ", "\t"] {
        set(SUITES_VAR, blank.as_ref());
        assert_eq!(suites_from_env().unwrap(), None, "{blank:?}");
        set(PQ_INTEGRITY_VAR, blank.as_ref());
        assert!(!pq_integrity_from_env().unwrap());
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let bytes = std::ffi::OsStr::from_bytes(b"classical\xff");
        set(SUITES_VAR, bytes);
        let err = suites_from_env().unwrap_err().to_string();
        assert!(err.contains(SUITES_VAR) && err.contains("Unicode"), "{err}");
        set(PQ_INTEGRITY_VAR, bytes);
        assert!(
            pq_integrity_from_env()
                .unwrap_err()
                .to_string()
                .contains(PQ_INTEGRITY_VAR)
        );
    }
    #[cfg(unix)]
    {
        use rlmesh_session::address::{HOST_IDENTITY_VAR, PORT_VAR, well_known_port};
        use rlmesh_session::channel::{MIN_PROTECTION_VAR, PROTECTION_VAR, protection_from_env};
        use std::os::unix::ffi::OsStrExt;
        let bytes = std::ffi::OsStr::from_bytes(b"encrypted\xff");
        for var in [
            PROTECTION_VAR,
            MIN_PROTECTION_VAR,
            PORT_VAR,
            HOST_IDENTITY_VAR,
        ] {
            set(var, bytes);
        }
        let protections = [PROTECTION_VAR, MIN_PROTECTION_VAR].map(protection_from_env);
        let port = well_known_port();
        // SAFETY: as above.
        unsafe { std::env::remove_var(PROTECTION_VAR) };
        let identity = server(ListenOptions::default()).await;
        for var in [MIN_PROTECTION_VAR, PORT_VAR, HOST_IDENTITY_VAR] {
            // SAFETY: as above.
            unsafe { std::env::remove_var(var) };
        }
        for (level, var) in protections.iter().zip([PROTECTION_VAR, MIN_PROTECTION_VAR]) {
            let err = level.as_ref().unwrap_err().to_string();
            assert!(err.contains(var), "{err}");
        }
        assert!(port.unwrap_err().to_string().contains(PORT_VAR));
        let Err(err) = identity else {
            panic!("a server ignored its launcher's identity")
        };
        assert!(err.to_string().contains(HOST_IDENTITY_VAR), "{err}");
    }
    #[cfg(unix)]
    {
        use rlmesh_session::host::{BOARD_DATA_VAR, BoardData};
        use std::os::unix::ffi::OsStrExt;
        set(BOARD_DATA_VAR, std::ffi::OsStr::from_bytes(b"tcp\xff"));
        let err = BoardData::from_env().unwrap_err();
        // SAFETY: as above.
        unsafe { std::env::remove_var(BOARD_DATA_VAR) };
        assert!(err.contains(BOARD_DATA_VAR), "{err}");
    }
    set(PQ_INTEGRITY_VAR, "maybe".as_ref());
    let err = pq_integrity_from_env().unwrap_err().to_string();
    assert!(err.contains(PQ_INTEGRITY_VAR), "{err}");
    for (value, on) in [("1", true), ("Yes", true), ("0", false), ("no", false)] {
        set(PQ_INTEGRITY_VAR, value.as_ref());
        assert_eq!(pq_integrity_from_env().unwrap(), on, "{value}");
    }
    // SAFETY: as above.
    unsafe {
        std::env::remove_var(SUITES_VAR);
        std::env::remove_var(PQ_INTEGRITY_VAR);
    }
}
