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
    let limit = GuardLimits::default().stall;
    let window = u64::try_from(limit.as_millis()).expect("ms");
    let mut stall = None;
    assert!(!stalled(&mut stall, limit, 0, 0, at(0)));
    assert!(!stalled(&mut stall, limit, 0, 0, at(window * 2)));
    let from = window * 2;
    assert!(!stalled(&mut stall, limit, 9000, 100, at(from)));
    assert!(!stalled(
        &mut stall,
        limit,
        9000,
        600,
        at(from + window - 1)
    ));
    assert!(stalled(
        &mut stall,
        limit,
        9000,
        100 + STALL_PROGRESS - 1,
        at(from + window)
    ));
    let mut stall = None;
    let mut taken = 0;
    for ms in (0..window * 5).step_by(250) {
        taken += STALL_PROGRESS / 4;
        assert!(!stalled(&mut stall, limit, 9000, taken, at(ms)), "{ms} ms");
    }
    let mut stall = None;
    let mut taken = 0;
    for ms in (0..window * 5).step_by(250) {
        assert!(!stalled(&mut stall, limit, 3, taken, at(ms)), "{ms} ms");
        taken += 3;
    }
    let mut stall = None;
    assert!(!stalled(&mut stall, limit, 3, 0, at(0)));
    assert!(!stalled(&mut stall, limit, 6, 0, at(window - 1)));
    assert!(stalled(&mut stall, limit, 9, 0, at(window)));
    let mut stall = None;
    assert!(!stalled(&mut stall, limit, 10, 0, at(0)));
    assert!(!stalled(&mut stall, limit, 0, 0, at(window - 1)));
    assert!(!stalled(&mut stall, limit, 10, 0, at(window)));
    assert!(!stalled(&mut stall, limit, 10, 0, at(window * 2 - 1)));
    assert!(stalled(&mut stall, limit, 10, 0, at(window * 2)));
}

/// A pair's limits, as its server gives them to its guard.
fn pair() -> GuardLimits {
    crate::channel::limits::tuning(Duration::ZERO).guard
}

/// Scans a link every [`SCAN`] for `secs` seconds, its counters (waiting, taken, received) at
/// each millisecond as `at` says: each time the guard calls it dead, and why.
fn scan(
    limits: &GuardLimits,
    secs: u64,
    at: impl Fn(u64) -> (u64, u64, u64),
) -> Vec<(u64, &'static str)> {
    let start = Instant::now();
    let mut watched = Watched::default();
    let every = usize::try_from(SCAN.as_millis()).expect("ms");
    let judged = (0..=secs * 1000).step_by(every).filter_map(|ms| {
        let (waiting, taken, received) = at(ms);
        let link = Link {
            fd: 0,
            key: sys::Key::default(),
            local: None,
            peer: Some(([127, 0, 0, 1], 1).into()),
            waiting,
            taken,
            received,
        };
        let now = start + Duration::from_millis(ms);
        judge(&mut watched, limits, &link, now).map(|(why, _)| (ms, why))
    });
    judged.collect()
}

const KEEP_ALIVE_MS: u64 = 3000;
/// What a keep-alive adds to a link's count.
const KEEP_ALIVE: u64 = 5;
const MIB: u64 = 1 << 20;

fn keep_alives(ms: u64) -> u64 {
    ms / KEEP_ALIVE_MS * KEEP_ALIVE
}

#[test]
fn a_pair_keeps_a_peer_that_uploads_slowly_and_acknowledges_nothing_meanwhile() {
    let upload = |ms: u64| (33, 100, ms * MIB / 1000);
    assert_eq!(scan(&pair(), 120, upload), []);
    let cut = scan(&GuardLimits::default(), 120, upload);
    assert!(
        matches!(cut[..], [(_, STALLED)]),
        "a robot session's guard counts only what its peer takes: {cut:?}"
    );
}

#[test]
fn a_pair_keeps_a_peer_that_downloads_slowly_and_sends_only_keep_alives() {
    let download = |ms: u64| (4 * MIB, ms * 200, keep_alives(ms));
    assert_eq!(scan(&pair(), 120, download), []);
}

#[test]
fn a_pair_keeps_an_idle_peer_that_sends_only_keep_alives() {
    assert_eq!(scan(&pair(), 120, |ms| (0, 100, keep_alives(ms))), []);
}

#[test]
fn a_pair_cuts_a_peer_ten_seconds_after_its_last_byte_whatever_waits_for_it() {
    let last = 30_000;
    for (waiting, taking) in [(0, 0), (33, 0), (4 * MIB, 0), (4 * MIB, 200)] {
        let frozen = |ms: u64| match ms.checked_sub(last) {
            None => (0, ms, keep_alives(ms)),
            Some(since) => (waiting, last + since * taking, keep_alives(last)),
        };
        assert_eq!(
            scan(&pair(), 120, frozen),
            [(last + 10_000, SILENT)],
            "{waiting} bytes waiting, {taking} taken a millisecond"
        );
    }
    assert_eq!(
        scan(&GuardLimits::default(), 120, |_| (0, 100, 100)),
        [],
        "a robot session's guard cuts no link for its silence"
    );
}

#[test]
fn a_pair_keeps_a_peer_across_a_gap_shorter_than_its_limit() {
    let gap = 30_000..39_000;
    let across = |ms: u64| {
        let heard = if gap.contains(&ms) { gap.start } else { ms };
        (200, heard, keep_alives(heard))
    };
    assert_eq!(scan(&pair(), 120, across), []);
}

#[test]
fn a_pair_cuts_a_peer_that_sends_keep_alives_and_stops_reading() {
    let stops = 30_000;
    let unread = |ms: u64| (4 * MIB, ms.min(stops) * 200, keep_alives(ms));
    let cut = scan(&pair(), 120, unread);
    let window = stops + 10_000..stops + 10_500;
    assert!(
        matches!(cut[..], [(at, STALLED)] if window.contains(&at)),
        "{cut:?}"
    );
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
fn a_probe_cuts_its_own_link_once_its_peer_is_silent_and_no_other() {
    use std::io::{ErrorKind, Read as _, Write as _};
    let (_listener, mut near, mut far, [other, _far]) = links();
    let probe = LinkProbe::find(
        near.local_addr().expect("local"),
        near.peer_addr().expect("peer"),
    )
    .expect("found by both addresses");
    carry(&mut near, &mut far, 1);
    assert_eq!(probe.cut_if_silent(Duration::from_secs(3600)), None);
    carry(&mut near, &mut far, 1);
    assert!(probe.cut_if_silent(Duration::ZERO).is_some());
    let sent = near.write(&[1]).expect_err("nothing more goes out");
    assert_eq!(sent.kind(), ErrorKind::BrokenPipe);
    assert!(
        matches!(far.read(&mut [0]), Ok(0) | Err(_)),
        "its peer sees the end"
    );
    assert!(other.take_error().expect("open").is_none());
    assert!(other.peer_addr().is_ok(), "another link to the same peer");
    drop(near);
    assert_eq!(
        probe.cut_if_silent(Duration::ZERO),
        None,
        "its socket is gone"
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
