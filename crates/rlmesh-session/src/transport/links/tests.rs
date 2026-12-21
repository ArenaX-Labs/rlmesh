use super::*;

#[test]
fn a_link_moves_when_it_carries_enough_over_one_to_two_windows_and_never_on_keep_alives() {
    let start = Instant::now();
    let at = |ms: u64| start + Duration::from_millis(ms);
    let window = u64::try_from(MOTION_WINDOW.as_millis()).expect("ms");
    let mut motion = Motion::default();
    let mut carried = 0;
    for ms in (0..window * 30).step_by(250) {
        carried += 200;
        assert_eq!(motion.observe(at(ms), carried), None, "{ms} ms");
    }
    let mut motion = Motion::default();
    assert_eq!(motion.observe(at(0), 0), None);
    assert_eq!(motion.observe(at(window - 1), MOTION_BYTES * 9), None);
    assert_eq!(motion.observe(at(window), MOTION_BYTES * 9), Some(at(0)));
    assert_eq!(motion.observe(at(window * 2 + 1), MOTION_BYTES * 9), None);
    assert_eq!(
        motion.observe(at(window * 3 + 1), MOTION_BYTES * 10 - 1),
        None
    );
    assert_eq!(
        motion.observe(at(window * 4 + 1), MOTION_BYTES * 11),
        Some(at(window * 3 + 1))
    );
    let mut motion = Motion::default();
    assert_eq!(motion.observe(at(0), 0), None);
    assert_eq!(
        motion.observe(at(window * 2 + 1), MOTION_BYTES),
        None,
        "a sample older than two windows is no base"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn a_links_motion_counts_for_that_link_alone_though_another_on_another_port_shares_its_peer() {
    let start = Instant::now();
    let window = u64::try_from(MOTION_WINDOW.as_millis()).expect("ms");
    let at = |ms: u64| start + Duration::from_millis(ms);
    let peer: SocketAddr = "127.0.0.1:40000".parse().expect("address");
    let (one, two): (SocketAddr, SocketAddr) = (
        "127.0.0.1:7447".parse().expect("address"),
        "127.0.0.1:7448".parse().expect("address"),
    );
    let link = |key, local, received| Link {
        fd: 0,
        key,
        local: Some(local),
        peer: Some(peer),
        waiting: 0,
        taken: 0,
        received,
    };
    let alive = Mutex::default();
    let last_moved = |alive: &Mutex<HashMap<Ends, Instant>>, ends| {
        alive.lock().expect("lock").get(&ends).copied()
    };
    let mut motions = HashMap::new();
    record_motion(
        &mut motions,
        &alive,
        &[link(2, two, 0), link(1, one, 0)],
        at(0),
    );
    let scan = [link(2, two, MOTION_BYTES), link(1, one, 0)];
    record_motion(&mut motions, &alive, &scan, at(window));
    assert_eq!(last_moved(&alive, (two, peer)), Some(at(0)));
    assert_eq!(
        last_moved(&alive, (one, peer)),
        None,
        "its own link never moved"
    );
    record_motion(&mut motions, &alive, &scan[1..], at(window * 2));
    assert_eq!(
        last_moved(&alive, (two, peer)),
        None,
        "a link gone is forgotten"
    );
}

#[test]
fn a_link_stalls_only_when_its_peer_takes_almost_nothing_for_the_whole_window() {
    let start = Instant::now();
    let at = |ms: u64| start + Duration::from_millis(ms);
    let window = u64::try_from(LINK_STALL.as_millis()).expect("ms");
    let mut stall = None;
    assert!(!stalled(&mut stall, 0, 0, at(0)));
    assert!(!stalled(&mut stall, 0, 0, at(window * 2)));
    let from = window * 2;
    assert!(!stalled(&mut stall, 9000, 100, at(from)));
    assert!(!stalled(&mut stall, 9000, 600, at(from + window - 1)));
    assert!(stalled(
        &mut stall,
        9000,
        100 + STALL_PROGRESS - 1,
        at(from + window)
    ));
    let mut stall = None;
    let mut taken = 0;
    for ms in (0..window * 5).step_by(250) {
        taken += STALL_PROGRESS / 4;
        assert!(!stalled(&mut stall, 9000, taken, at(ms)), "{ms} ms");
    }
    let mut stall = None;
    let mut taken = 0;
    for ms in (0..window * 5).step_by(250) {
        assert!(!stalled(&mut stall, 3, taken, at(ms)), "{ms} ms");
        taken += 3;
    }
    let mut stall = None;
    assert!(!stalled(&mut stall, 3, 0, at(0)));
    assert!(!stalled(&mut stall, 6, 0, at(window - 1)));
    assert!(stalled(&mut stall, 9, 0, at(window)));
    let mut stall = None;
    assert!(!stalled(&mut stall, 10, 0, at(0)));
    assert!(!stalled(&mut stall, 0, 0, at(window - 1)));
    assert!(!stalled(&mut stall, 10, 0, at(window)));
    assert!(!stalled(&mut stall, 10, 0, at(window * 2 - 1)));
    assert!(stalled(&mut stall, 10, 0, at(window * 2)));
}

/// A connected pair on loopback, dialled and accepted, and another such pair beside it on the
/// same listener.
#[cfg(target_os = "linux")]
fn links() -> (
    std::net::TcpListener,
    std::net::TcpStream,
    std::net::TcpStream,
    [std::net::TcpStream; 2],
) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let address = listener.local_addr().expect("address");
    let pair = || {
        let dialled = std::net::TcpStream::connect(address).expect("dial");
        let (accepted, _) = listener.accept().expect("accept");
        (dialled, accepted)
    };
    let (near, far) = pair();
    let other = pair();
    (listener, near, far, [other.0, other.1])
}

/// `from` sends `n` bytes, which `to` reads and acknowledges with one byte back, so both
/// kernels have counted them by the time it returns.
#[cfg(target_os = "linux")]
fn carry(from: &mut std::net::TcpStream, to: &mut std::net::TcpStream, n: u64) {
    use std::io::{Read, Write};
    let n = usize::try_from(n).expect("size");
    from.write_all(&vec![7; n]).expect("send");
    to.read_exact(&mut vec![0; n]).expect("receive");
    to.write_all(&[1]).expect("answer");
    from.read_exact(&mut [0]).expect("answer received");
}

#[cfg(target_os = "linux")]
#[test]
fn a_probe_sees_its_own_link_move_when_its_peer_takes_or_sends_bytes() {
    let (listener, mut near, mut far, [other, _]) = links();
    let found = |s: &std::net::TcpStream| {
        LinkProbe::find(s.local_addr().expect("local"), s.peer_addr().expect("peer"))
    };
    let mut probe = found(&near).expect("found by both addresses");
    let mut beside = found(&other).expect("found by both addresses");
    let start = Instant::now();
    let at = |windows: u32| start + MOTION_WINDOW * windows;
    assert_eq!(probe.sample(at(0)), None);
    assert_eq!(beside.sample(at(0)), None);
    carry(&mut near, &mut far, MOTION_BYTES * 2);
    assert_eq!(probe.sample(at(1)), Some(at(0)), "what its peer took");
    assert_eq!(beside.sample(at(1)), None, "another link to the same peer");
    assert_eq!(probe.sample(at(2)), None, "a link that carried nothing");
    carry(&mut far, &mut near, MOTION_BYTES * 2);
    assert_eq!(probe.sample(at(3)), Some(at(2)), "what its peer sent");
    drop(near);
    let mut reused =
        std::net::TcpStream::connect(listener.local_addr().expect("address")).expect("dial");
    let (mut reused_far, _) = listener.accept().expect("accept");
    carry(&mut reused, &mut reused_far, MOTION_BYTES * 8);
    assert_eq!(
        probe.sample(at(4)),
        None,
        "its socket is gone, whatever moves on its descriptor now"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn a_scan_credits_an_accepted_link_with_what_its_peer_sends_and_never_with_what_it_takes() {
    let (listener, mut peer, mut accepted, _beside) = links();
    let port = listener.local_addr().expect("address").port();
    let ends = (
        accepted.local_addr().expect("local"),
        accepted.peer_addr().expect("peer"),
    );
    let start = Instant::now();
    let at = |windows: u32| start + MOTION_WINDOW * windows;
    let alive = Mutex::default();
    let mut motions = HashMap::new();
    let mut scan = |at| record_motion(&mut motions, &alive, &sys::accepted(&[port]), at);
    let last_moved =
        |alive: &Mutex<HashMap<Ends, Instant>>| alive.lock().expect("lock").get(&ends).copied();
    scan(at(0));
    carry(&mut accepted, &mut peer, MOTION_BYTES * 2);
    scan(at(1));
    assert_eq!(last_moved(&alive), None, "what its peer took");
    carry(&mut peer, &mut accepted, MOTION_BYTES * 2);
    scan(at(2));
    assert_eq!(last_moved(&alive), Some(at(1)), "what its peer sent");
    drop(accepted);
    scan(at(3));
    assert_eq!(last_moved(&alive), None, "a link gone is forgotten");
}
