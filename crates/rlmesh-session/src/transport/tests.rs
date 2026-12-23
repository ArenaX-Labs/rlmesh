use super::*;

#[test]
fn only_the_process_that_first_opened_a_session_opens_another() {
    let opened_in = OnceLock::new();
    assert!(refuse_if_forked(&opened_in, 41).is_ok());
    assert!(refuse_if_forked(&opened_in, 41).is_ok());
    assert!(matches!(
        refuse_if_forked(&opened_in, 42),
        Err(SessionError::Forked)
    ));
}

#[test]
fn the_link_user_is_the_pinned_one() {
    let vectors = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../rlmesh-protocol/tests/vectors/crypto.json"
    );
    let vectors = std::fs::read_to_string(vectors).unwrap();
    let vectors: serde_json::Value = serde_json::from_str(&vectors).unwrap();
    assert_eq!(vectors["pair"]["link_user"], LINK_USER);
}

#[test]
fn a_segmented_payload_is_its_segments_in_order_and_uncopied() {
    let segments = vec![
        Bytes::from_static(b"head"),
        Bytes::from(vec![7_u8; 9000]),
        Bytes::from_static(b"tail"),
    ];
    let payload = segmented_payload(segments.clone());
    let sent: Vec<&[u8]> = payload.slices().collect();
    assert_eq!(sent, segments);
    for (sent, segment) in sent.iter().zip(&segments) {
        assert_eq!(sent.as_ptr(), segment.as_ptr());
    }
    assert_eq!(
        segmented_payload(vec![segments[1].clone()])
            .slices()
            .count(),
        1
    );
    assert!(segmented_payload(Vec::new()).is_empty());
}

#[test]
fn tuning_lands_in_the_zenoh_config() {
    let tuning = TransportTuning {
        lease: Duration::from_millis(1500),
        keep_alive: 3,
        drop_wait: Some(Duration::from_micros(50)),
        client: false,
        connect_timeout: None,
        open_timeout: Some(Duration::from_secs(25)),
        link: None,
        block_wait: Some(Duration::from_secs(70)),
        guard: GuardLimits::default(),
        max_message_bytes: Some(1 << 20),
        more_sessions: false,
        receive_buffers: Some(1 << 20),
    };
    let endpoints = Endpoints {
        listen: vec!["tcp/127.0.0.1:0".into()],
        connect: vec!["tcp/10.0.0.1:7447".into()],
    };
    let config = zenoh_config(&endpoints, &tuning).expect("every key is valid");
    let get = |key: &str| config.get_json(key).expect(key);
    assert_eq!(get("transport/link/tx/lease"), "1500");
    assert_eq!(get("transport/link/tx/keep_alive"), "3");
    assert_eq!(
        get("transport/link/tx/queue/congestion_control/drop/wait_before_drop"),
        "50"
    );
    assert!(get("connect/endpoints").contains("tcp/10.0.0.1:7447"));
    assert_eq!(get("scouting/multicast/enabled"), "false");
    assert_eq!(get("mode"), "\"peer\"");
    assert_eq!(get("transport/unicast/open_timeout"), "25000");
    assert_eq!(get("transport/link/tx/queue/size/interactive_high"), "16");
    assert_eq!(
        get("transport/link/tx/queue/congestion_control/block/wait_before_close"),
        "70000000"
    );
    assert_eq!(get("transport/link/rx/max_message_size"), "1048576");
    assert_eq!(get("transport/link/rx/buffer_size"), "1048576");
    for other in ["control", "real_time", "data", "data_low"] {
        assert_eq!(
            get(&format!("transport/link/tx/queue/size/{other}")),
            "2",
            "{other} keeps Zenoh's default"
        );
    }

    let client = TransportTuning {
        client: true,
        connect_timeout: Some(Duration::from_secs(2)),
        ..TransportTuning::default()
    };
    let config = zenoh_config(&endpoints, &client).expect("every key is valid");
    let get = |key: &str| config.get_json(key).expect(key);
    assert_eq!(get("mode"), "\"client\"");
    assert_eq!(get("listen/endpoints"), "[]");
    assert!(get("connect/endpoints").contains("tcp/10.0.0.1:7447"));
    assert_eq!(get("connect/timeout_ms"), "2000");
    assert_eq!(
        get("transport/link/tx/queue/congestion_control/block/wait_before_close"),
        "5000000",
        "keeps Zenoh's default"
    );
    assert_eq!(
        get("transport/link/rx/max_message_size"),
        (1_usize << 30).to_string(),
        "keeps Zenoh's default"
    );
}

#[test]
fn every_class_dials_the_one_port_the_host_listens_on() {
    let host = TransportConfig::host_tcp("0.0.0.0:7447".parse().expect("addr"));
    let Layout::Shared(endpoints) = host.layout else {
        panic!("one session");
    };
    assert_eq!(endpoints.listen, vec!["tcp/0.0.0.0:7447"]);
    let joiner = TransportConfig::per_class_tcp("10.0.0.1:7500".parse().expect("addr"));
    assert!(joiner.tuning.client);
    let Layout::PerClass(classes) = joiner.layout else {
        panic!("per class");
    };
    for class in &classes {
        assert_eq!(class.connect, vec!["tcp/10.0.0.1:7500"]);
        assert!(class.listen.is_empty());
    }
    assert_eq!(TrafficClass::of(ChannelPriority::Bulk), TrafficClass::Bulk);
    assert_eq!(
        TrafficClass::of(ChannelPriority::Control),
        TrafficClass::Control
    );
    assert_eq!(TrafficClass::Control.qos().priority, Priority::RealTime);
}

#[test]
fn each_class_maps_to_the_spec_qos_and_events_are_reliable() {
    let stream = |priority| StreamSpec {
        channel: crate::wire::ChannelId(1),
        owner: crate::wire::ParticipantId::new("robot").expect("id"),
        path: "x".into(),
        fields: Vec::new(),
        layout: crate::wire::Layout::Text,
        encoding: crate::wire::Encoding::Raw,
        priority,
        event: false,
        max_age: None,
        applied: false,
    };
    let control = TrafficClass::Control.qos();
    assert_eq!(
        (control.reliability, control.congestion, control.express),
        (Reliability::Reliable, CongestionControl::Block, true)
    );
    let realtime = TrafficClass::Realtime.qos();
    assert_eq!(
        (
            realtime.priority,
            realtime.reliability,
            realtime.congestion,
            realtime.express
        ),
        (
            Priority::InteractiveHigh,
            Reliability::BestEffort,
            CongestionControl::Drop,
            true
        )
    );
    let bulk = TrafficClass::Bulk.qos();
    assert_eq!((bulk.priority, bulk.express), (Priority::DataLow, false));
    let mut event = stream(ChannelPriority::Data);
    assert_eq!(
        stream_qos(&event, ClockMode::Wall).reliability,
        Reliability::BestEffort
    );
    event.event = true;
    let qos = stream_qos(&event, ClockMode::Wall);
    assert_eq!(
        (qos.reliability, qos.congestion, qos.priority),
        (
            Reliability::Reliable,
            CongestionControl::Block,
            Priority::Data
        )
    );
    let camera = stream(ChannelPriority::Bulk);
    assert_eq!(
        stream_qos(&camera, ClockMode::Virtual).congestion,
        CongestionControl::Block,
        "virtual sessions block"
    );
}

#[test]
fn payloads_become_bytes_without_a_copy_when_contiguous() {
    let one = ZBytes::from(vec![1_u8, 2, 3]);
    let bytes = payload_bytes(&one);
    assert_eq!(&bytes[..], &[1, 2, 3]);
    assert_eq!(
        bytes.as_ptr(),
        one.slices().next().expect("slice").as_ptr(),
        "shares the buffer"
    );
    let gathered = segmented_payload(vec![
        Bytes::from_static(&[1, 2]),
        Bytes::from_static(&[3, 4]),
        Bytes::from_static(&[5]),
    ]);
    assert_eq!(gathered.slices().count(), 3, "segments are not merged");
    assert_eq!(&payload_bytes(&gathered)[..], &[1, 2, 3, 4, 5]);
    assert!(payload_bytes(&ZBytes::new()).is_empty());
}

/// What reading which accepted links moved costs a listener, by how many links it holds: what a
/// pair server pays each time it reads them. Ignored; run it optimised:
///
/// ```text
/// cargo test --release -p rlmesh-session --lib reading_which_links_moved -- --ignored --nocapture
/// ```
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "a benchmark: run it with --release --ignored"]
async fn reading_which_links_moved_by_how_many_links_a_listener_holds() {
    const READS: u32 = 200;
    let (listener, base) = open_local_listener(IpAddr::from([127, 0, 0, 1]))
        .await
        .expect("listener");
    let dial =
        TransportConfig::shared(&[], &[&format!("tcp/{base}")]).with_tuning(TransportTuning {
            client: true,
            ..TransportTuning::default()
        });
    let mut clients = Vec::new();
    println!("| links | microseconds per read |");
    println!("|---|---|");
    for n in [1_usize, 32, 256] {
        while clients.len() < n {
            clients.push(Transport::open(&dial).await.expect("client"));
        }
        while listener.control().info().links().await.count() < n {
            tokio::task::yield_now().await;
        }
        let started = std::time::Instant::now();
        for _ in 0..READS {
            std::hint::black_box(listener.links_alive());
        }
        let each = started.elapsed().as_secs_f64() * 1e6 / f64::from(READS);
        let held = listener.control().info().links().await.count();
        println!("| {n} ({held} held) | {each:.1} |");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn another_session_shares_the_link_and_closes_with_its_lease_or_the_transport() {
    let more = |config: TransportConfig| {
        config.with_tuning(TransportTuning {
            more_sessions: true,
            client: true,
            ..TransportTuning::default()
        })
    };
    let (listener, base) = open_local_listener(IpAddr::from([127, 0, 0, 1]))
        .await
        .expect("listener");
    assert!(
        listener.another_session().is_none(),
        "it was not opened for it"
    );
    let dial = more(TransportConfig::shared(&[], &[&format!("tcp/{base}")]));
    let client = Transport::open(&dial).await.expect("client");
    let (first, lease) = client.another_session().expect("a session");
    let (second, _kept) = client.another_session().expect("a session");
    assert_eq!(first.zid(), client.control().zid());
    assert_eq!(listener.control().info().links().await.count(), 1);

    drop(lease);
    while !first.is_closed() {
        tokio::task::yield_now().await;
    }
    assert!(!second.is_closed() && !client.control().is_closed());
    assert_eq!(client.control().info().links().await.count(), 1);

    // Given up on after its first poll, the close still goes on to its end.
    tokio::select! {
        biased;
        _ = client.close() => {}
        () = std::future::ready(()) => {}
    }
    while listener.control().info().links().await.count() > 0 {
        tokio::task::yield_now().await;
    }
    client.close().await.expect("a second close");
    assert!(second.is_closed() && client.control().is_closed());
    assert!(client.another_session().is_none(), "none after the close");

    let gone = free_local_base(IpAddr::from([127, 0, 0, 1])).expect("a port");
    let refused = more(TransportConfig::shared(&[], &[&format!("tcp/{gone}")]));
    assert!(Transport::open(&refused).await.is_err());
}
