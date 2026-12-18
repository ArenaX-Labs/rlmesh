use super::*;
use crate::crypto::Rng;
use crate::crypto::StaticKeypair;
use crate::crypto::handshake::{IkInitiator, IkResponder};
use crate::crypto::sealed::{Kind, Security};
use crate::crypto::suite::Suite;
use crate::crypto::testing::TestRng;

const HYBRID: Suite = Suite::HybridMlKem768Experimental;

fn vectors() -> serde_json::Value {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/vectors/mlkem768_acvp.json"
    )))
    .expect("json")
}

fn unhex(v: &serde_json::Value) -> Vec<u8> {
    let text = v.as_str().expect("hex");
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).expect("hex"))
        .collect()
}

fn seeded(bytes: &[u8]) -> Draws {
    Draws(VecDeque::from([Zeroizing::new(bytes.to_vec())]))
}

#[test]
fn mlkem768_key_generation_matches_the_acvp_vectors() {
    for t in vectors()["keygen"].as_array().expect("array") {
        let mut seed = unhex(&t["d"]);
        seed.extend(unhex(&t["z"]));
        let mut kem = MlKem768::new(None);
        kem.generate(&mut seeded(&seed));
        assert_eq!(kem.pubkey(), unhex(&t["ek"]), "tc {}", t["tcId"]);
        #[allow(deprecated)]
        let expanded =
            ml_kem::ExpandedKeyEncoding::to_expanded_bytes(kem.dk.as_deref().expect("a key"));
        assert_eq!(expanded.as_slice(), unhex(&t["dk"]), "tc {}", t["tcId"]);
    }
}

#[test]
fn mlkem768_encapsulation_matches_the_acvp_vectors() {
    for t in vectors()["encapsulation"].as_array().expect("array") {
        let mut m = Zeroizing::new([0u8; 32]);
        m.copy_from_slice(&unhex(&t["m"]));
        let kem = MlKem768::new(Some(m));
        let (mut ss, mut ct) = ([0u8; 32], [0u8; CIPHERTEXT_LEN]);
        let lens = kem.encapsulate(&unhex(&t["ek"]), &mut ss, &mut ct);
        assert_eq!(lens, Ok((32, CIPHERTEXT_LEN)));
        assert_eq!(ct.to_vec(), unhex(&t["c"]), "tc {}", t["tcId"]);
        assert_eq!(ss.to_vec(), unhex(&t["k"]), "tc {}", t["tcId"]);
        assert_eq!(
            kem.encapsulate(&unhex(&t["ek"]), &mut ss, &mut ct),
            Err(snow::Error::Kem),
            "the message is used once"
        );
    }
}

#[test]
fn mlkem768_decapsulation_matches_the_acvp_vectors_and_rejects_implicitly() {
    let cases = vectors()["decapsulation"]
        .as_array()
        .expect("array")
        .clone();
    let reasons: Vec<&str> = cases
        .iter()
        .map(|t| t["reason"].as_str().expect("reason"))
        .collect();
    assert_eq!(reasons, ["valid decapsulation", "modified ciphertext"]);
    for t in &cases {
        let dk = unhex(&t["dk"]);
        #[allow(deprecated)]
        let dk = <DecapsulationKey as ml_kem::ExpandedKeyEncoding>::from_expanded_bytes(
            dk.as_slice().try_into().expect("2400 bytes"),
        )
        .expect("a key");
        let kem = MlKem768 {
            dk: Some(Box::new(dk)),
            ..MlKem768::new(None)
        };
        let mut ss = [0u8; 32];
        assert_eq!(kem.decapsulate(&unhex(&t["c"]), &mut ss), Ok(32));
        assert_eq!(ss.to_vec(), unhex(&t["k"]), "tc {}", t["tcId"]);
    }
}

#[test]
fn mlkem768_refuses_a_bad_length_and_a_key_it_never_generated() {
    let kem = MlKem768::new(Some(Zeroizing::new([1; 32])));
    let (mut ss, mut ct) = ([0u8; 32], [0u8; CIPHERTEXT_LEN]);
    assert_eq!(
        kem.encapsulate(&[0; PUBLIC_LEN - 1], &mut ss, &mut ct),
        Err(snow::Error::Kem)
    );
    assert_eq!(
        kem.decapsulate(&[0; CIPHERTEXT_LEN], &mut ss),
        Err(snow::Error::Kem),
        "no key generated"
    );
    let mut failed = MlKem768::new(None);
    failed.generate(&mut seeded(&[0; 32]));
    assert!(
        failed.dk.is_none(),
        "a draw of the wrong length generates nothing"
    );
}

#[test]
fn the_draws_serve_each_value_once_at_its_length() {
    let mut draws = Draws(VecDeque::from([
        Zeroizing::new(vec![1; 32]),
        Zeroizing::new(vec![2; 64]),
    ]));
    let mut e = [0u8; 32];
    draws.try_fill_bytes(&mut e).expect("e");
    assert_eq!(e, [1; 32]);
    let mut wrong = [0u8; 32];
    assert_eq!(draws.try_fill_bytes(&mut wrong), Err(snow::Error::Rng));
    let mut seed = [0u8; 64];
    assert_eq!(
        draws.try_fill_bytes(&mut seed),
        Err(snow::Error::Rng),
        "cleared"
    );
}

fn handshake(client_draw: u8, server_draw: u8, accept: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let (client, server) = (
        StaticKeypair::from_private(&mut [1; 32]),
        StaticKeypair::from_private(&mut [2; 32]),
    );
    let (init, msg1) = IkInitiator::start_suite(
        HYBRID,
        &mut TestRng::new(client_draw),
        &client,
        server.public(),
        b"prologue",
    )
    .expect("msg 1");
    let resp = IkResponder::read_request_suite(
        HYBRID,
        &mut TestRng::new(server_draw),
        &server,
        b"prologue",
        &msg1,
    )
    .expect("read msg 1");
    let (msg2, server_keys) = resp.accept(accept).expect("msg 2");
    let (got, client_keys) = init.finish(&msg2).expect("finish");
    assert_eq!(got, accept);
    let (mut tx, _) = client_keys.into_pair_client(1, 2, Security::Seal);
    let (_, mut rx) = server_keys.into_pair_server(1, 2, Security::Seal);
    let mut sealed = tx.seal(Kind::ChannelRequest, "k", b"step").expect("seal");
    assert_eq!(rx.open("k", &mut sealed).expect("open").body, b"step");
    (msg1, msg2)
}

#[test]
fn a_hybrid_handshake_has_its_sizes_and_both_sides_agree() {
    let (msg1, msg2) = handshake(1, 2, b"accept");
    assert_eq!(msg1.len(), HYBRID.msg1_len());
    assert_eq!(msg1.len(), 1296);
    assert_eq!(msg2.len(), HYBRID.msg2_overhead() + 6);
    assert_eq!(HYBRID.msg2_overhead(), 1152);
}

#[test]
fn the_hybrid_handshake_hashes_its_truthful_name_and_no_other() {
    let params = params(HYBRID.noise()).expect("params");
    assert_eq!(params.name, "Noise_IKhfs_25519+MLKEM768_ChaChaPoly_BLAKE2s");
    let (client, server) = (
        StaticKeypair::from_private(&mut [1; 32]),
        StaticKeypair::from_private(&mut [2; 32]),
    );
    let (_, msg1) =
        IkInitiator::start_suite(HYBRID, &mut TestRng::new(1), &client, server.public(), b"p")
            .expect("msg 1");
    let mislabelled = |name: &str| {
        let mut rng = TestRng::new(2);
        let coins = KemCoins::draw(false, &mut rng).expect("coins");
        let ephemeral = Ephemeral::draw(&mut rng).expect("e");
        let mut hs = builder(name, ephemeral, coins)
            .expect("builder")
            .local_private_key(server.private())
            .and_then(|b| b.prologue(b"p"))
            .and_then(|b| b.build_responder())
            .expect("responder");
        super::super::read(&mut hs, &msg1)
    };
    assert!(mislabelled(HYBRID.noise()).is_ok());
    assert!(
        mislabelled("Noise_IKhfs_25519+Kyber1024_ChaChaPoly_BLAKE2s").is_err(),
        "the same KEM under another name fails: the name is what is hashed"
    );
}

/// Hands out `draws` in order, each for a request of its length.
struct Sequence(VecDeque<Vec<u8>>);

impl Rng for Sequence {
    fn fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), crate::crypto::RngError> {
        let next = self.0.pop_front().expect("a draw");
        dest.copy_from_slice(&next);
        Ok(())
    }
}

#[test]
fn a_hybrid_session_key_depends_on_the_kem_secret_beside_the_same_x25519_keys() {
    let sealed_under = |seed: u8, m: u8| {
        let (client, server) = (
            StaticKeypair::from_private(&mut [1; 32]),
            StaticKeypair::from_private(&mut [2; 32]),
        );
        let mut client_rng = Sequence(VecDeque::from([vec![3; 32], vec![seed; 64]]));
        let (init, msg1) =
            IkInitiator::start_suite(HYBRID, &mut client_rng, &client, server.public(), b"p")
                .expect("msg 1");
        let mut server_rng = Sequence(VecDeque::from([vec![4; 32], vec![m; 32]]));
        let resp = IkResponder::read_request_suite(HYBRID, &mut server_rng, &server, b"p", &msg1)
            .expect("read");
        let (msg2, _) = resp.accept(b"").expect("msg 2");
        let (_, keys) = init.finish(&msg2).expect("finish");
        let (mut tx, _) = keys.into_pair_client(1, 2, Security::Seal);
        (
            msg1[..32].to_vec(),
            tx.seal(Kind::ChannelRequest, "k", b"step").expect("seal"),
        )
    };
    let (e, base) = sealed_under(5, 6);
    for (seed, m) in [(7, 6), (5, 8)] {
        let (same_e, other) = sealed_under(seed, m);
        assert_eq!(same_e, e, "the same X25519 ephemeral");
        assert_ne!(other, base, "another KEM secret, another key");
    }
    assert_eq!(sealed_under(5, 6).1, base, "deterministic in its draws");
}

#[test]
fn a_tampered_hybrid_message_fails_the_handshake() {
    let (client, server) = (
        StaticKeypair::from_private(&mut [1; 32]),
        StaticKeypair::from_private(&mut [2; 32]),
    );
    let (init, mut msg1) =
        IkInitiator::start_suite(HYBRID, &mut TestRng::new(1), &client, server.public(), b"p")
            .expect("msg 1");
    msg1[100] ^= 1;
    assert!(
        IkResponder::read_request_suite(HYBRID, &mut TestRng::new(2), &server, b"p", &msg1)
            .is_err(),
        "a changed encapsulation key"
    );
    msg1[100] ^= 1;
    let resp = IkResponder::read_request_suite(HYBRID, &mut TestRng::new(2), &server, b"p", &msg1)
        .expect("read");
    let (mut msg2, _) = resp.accept(b"").expect("msg 2");
    msg2[200] ^= 1;
    assert!(init.finish(&msg2).is_err(), "a changed ciphertext");
}

#[test]
fn a_classical_responder_reads_no_hybrid_msg1_and_the_reverse() {
    let (client, server) = (
        StaticKeypair::from_private(&mut [1; 32]),
        StaticKeypair::from_private(&mut [2; 32]),
    );
    let (_, hybrid) =
        IkInitiator::start_suite(HYBRID, &mut TestRng::new(1), &client, server.public(), b"p")
            .expect("msg 1");
    let (_, classical) =
        IkInitiator::start(&mut TestRng::new(1), &client, server.public(), b"p").expect("msg 1");
    assert!(IkResponder::read_request(&mut TestRng::new(2), &server, b"p", &hybrid).is_err());
    assert!(
        IkResponder::read_request_suite(HYBRID, &mut TestRng::new(2), &server, b"p", &classical)
            .is_err()
    );
}
