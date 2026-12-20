//! The links a listening transport accepted, watched from below Zenoh.
//!
//! A peer that keeps its TCP connection up but stops reading never lapses its Zenoh lease,
//! and every send to it, and closing its transport, then waits until the socket fails. So
//! a [`LinkGuard`] scans the process's sockets accepted on the listening ports every
//! [`SCAN`], and shuts down, with a zero linger, a link that had bytes waiting the whole of
//! [`LINK_STALL`] while its peer acknowledged neither what waited at first nor
//! [`STALL_PROGRESS`] bytes. A slow or idle link acknowledges far more than that.
//!
//! The same scan tells a peer that is still moving bytes from one that went quiet:
//! [`LinkGuard::alive`] for an accepted link, counting what the peer sends, and [`LinkProbe`]
//! for a dialled one, counting what the peer takes or sends.
//!
//! The scan runs on Linux (`/proc/self/fd`, `TCP_INFO`) and macOS (`/dev/fd`,
//! `TCP_CONNECTION_INFO`). On Linux listening sockets also carry a `TCP_USER_TIMEOUT` of
//! `LINK_SILENCE`, inherited by accepted sockets. Elsewhere the guard cuts nothing, and only
//! [`Transport::close`]'s deadline applies.
//!
//! [`Transport::close`]: super::Transport::close

use std::collections::{HashMap, HashSet, VecDeque};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::time::{Duration, Instant};

use tracing::{debug, warn};

pub(crate) const SCAN: Duration = Duration::from_millis(250);
pub(crate) const LINK_STALL: Duration = Duration::from_millis(2500);
pub(crate) const STALL_PROGRESS: u64 = 1024;
const DRAIN_POLL: Duration = Duration::from_millis(10);
#[cfg(target_os = "linux")]
pub(crate) const LINK_SILENCE: Duration = Duration::from_secs(2);
/// What a link must move, both ways together, over [`MOTION_WINDOW`] to [`MOTION_WINDOW`]
/// twice for its peer to count as alive: an idle link's keep-alives move a few hundred bytes.
pub(crate) const MOTION_BYTES: u64 = 4096;
pub(crate) const MOTION_WINDOW: Duration = Duration::from_secs(1);

/// A TCP link by its local and peer addresses: one socket among those a guard watches.
pub(crate) type Ends = (SocketAddr, SocketAddr);

#[derive(Debug)]
pub(crate) struct LinkGuard {
    ports: Vec<u16>,
    /// When each accepted link was last seen carrying bytes from its peer.
    alive: Arc<Mutex<HashMap<Ends, Instant>>>,
    /// Dropped to stop the thread.
    _stop: mpsc::Sender<()>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cut {
    /// Those with bytes waiting.
    Waiting,
    /// All of them.
    All,
}

impl LinkGuard {
    pub(crate) fn start(mut ports: Vec<u16>) -> Option<Self> {
        ports.retain(|port| *port != 0);
        ports.sort_unstable();
        ports.dedup();
        if ports.is_empty() {
            return None;
        }
        let (stop, stopped) = mpsc::channel();
        let alive = Arc::default();
        if !sys::SUPPORTED {
            return Some(Self {
                ports,
                alive,
                _stop: stop,
            });
        }
        sys::bound_silent_links(&ports);
        let watched = ports.clone();
        let seen = Arc::clone(&alive);
        let spawned = std::thread::Builder::new()
            .name("rlmesh-links".into())
            .spawn(move || watch(&watched, &seen, &stopped));
        match spawned {
            Ok(_) => debug!(?ports, "watching accepted links"),
            Err(err) => {
                warn!(%err, "no thread to watch links: a peer that stops reading is not cut")
            }
        }
        Some(Self {
            ports,
            alive,
            _stop: stop,
        })
    }

    /// When each of `links` was last seen carrying bytes from its peer ([`Motion`]), for those
    /// accepted links that were.
    pub(crate) fn alive<K>(&self, links: impl IntoIterator<Item = (K, Ends)>) -> Vec<(K, Instant)> {
        if !sys::SUPPORTED {
            return Vec::new();
        }
        let alive = self.alive.lock().unwrap_or_else(PoisonError::into_inner);
        links
            .into_iter()
            .filter_map(|(key, ends)| Some((key, *alive.get(&ends)?)))
            .collect()
    }

    /// Whether it can see its links at all.
    pub(crate) fn sees(&self) -> bool {
        sys::SUPPORTED
    }

    pub(crate) fn cut(&self, which: Cut) -> usize {
        let mut cut = 0;
        for link in sys::accepted(&self.ports) {
            if (which == Cut::All || link.waiting > 0) && sys::cut(&link) {
                cut += 1;
            }
        }
        cut
    }

    /// Waits, up to `deadline`, until every accepted link that holds bytes now has had them
    /// acknowledged and then held nothing, or is gone: whether all did.
    pub(crate) async fn drained(&self, deadline: tokio::time::Instant) -> bool {
        let mut owed: HashMap<sys::Key, u64> = sys::accepted(&self.ports)
            .into_iter()
            .filter(|link| link.waiting > 0)
            .map(|link| (link.key, link.taken.saturating_add(link.waiting)))
            .collect();
        loop {
            if !owed.is_empty() {
                let links: HashMap<sys::Key, Link> = sys::accepted(&self.ports)
                    .into_iter()
                    .map(|link| (link.key, link))
                    .collect();
                owed.retain(|key, until| {
                    links
                        .get(key)
                        .is_some_and(|link| link.taken < *until || link.waiting > 0)
                });
            }
            if owed.is_empty() {
                return true;
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                return false;
            }
            tokio::time::sleep_until(deadline.min(now + DRAIN_POLL)).await;
        }
    }
}

#[derive(Debug)]
#[cfg_attr(not(any(target_os = "linux", target_os = "macos")), allow(dead_code))]
struct Link {
    fd: i32,
    /// Tells this socket from a later one on the same descriptor.
    key: sys::Key,
    local: Option<SocketAddr>,
    peer: Option<SocketAddr>,
    /// Bytes sent but unacknowledged, or not sent yet.
    waiting: u64,
    /// A count that grows as the peer takes bytes.
    taken: u64,
    /// Bytes received from the peer.
    received: u64,
}

/// Whether a link moves: what it carried both ways, sampled now and then.
#[derive(Debug, Default)]
pub(crate) struct Motion {
    samples: VecDeque<(Instant, u64)>,
}

impl Motion {
    /// Records that the link had carried `moved` bytes by `now`: the start of a window of
    /// [`MOTION_WINDOW`] to twice that, ending now, over which it carried [`MOTION_BYTES`].
    pub(crate) fn observe(&mut self, now: Instant, moved: u64) -> Option<Instant> {
        self.samples
            .retain(|(at, _)| now.saturating_duration_since(*at) <= MOTION_WINDOW * 2);
        let base = self
            .samples
            .iter()
            .rev()
            .find(|(at, _)| now.saturating_duration_since(*at) >= MOTION_WINDOW)
            .copied();
        if let Some((from, _)) = base {
            self.samples.retain(|(at, _)| *at >= from);
        }
        self.samples.push_back((now, moved));
        base.filter(|(_, carried)| moved.saturating_sub(*carried) >= MOTION_BYTES)
            .map(|(at, _)| at)
    }
}

/// A dialled TCP link, found by its two addresses, watched for [`Motion`].
#[derive(Debug)]
pub(crate) struct LinkProbe {
    fd: i32,
    key: sys::Key,
    motion: Motion,
}

impl LinkProbe {
    /// The process's connected socket from `local` to `peer`, where the scan can see it.
    pub(crate) fn find(local: SocketAddr, peer: SocketAddr) -> Option<Self> {
        let (fd, key) = sys::connected(local, peer)?;
        Some(Self {
            fd,
            key,
            motion: Motion::default(),
        })
    }

    /// Samples the link at `now`: when it was last seen moving, if it was; `None` too once
    /// its socket is gone.
    pub(crate) fn sample(&mut self, now: Instant) -> Option<Instant> {
        let (_, taken, received) = sys::sample(self.fd, &self.key)?;
        self.motion.observe(now, taken.saturating_add(received))
    }
}

#[derive(Clone, Copy, Debug)]
struct Stall {
    since: Instant,
    waiting: u64,
    taken: u64,
}

fn stalled(stall: &mut Option<Stall>, waiting: u64, taken: u64, now: Instant) -> bool {
    if waiting == 0 {
        *stall = None;
        return false;
    }
    match stall {
        Some(s) if taken.saturating_sub(s.taken) < s.waiting.min(STALL_PROGRESS) => {
            now.duration_since(s.since) >= LINK_STALL
        }
        _ => {
            *stall = Some(Stall {
                since: now,
                waiting,
                taken,
            });
            false
        }
    }
}

/// Records, for every link in one scan at `now`, whether its peer moved bytes to it, keeping
/// each link's [`Motion`] in `motions`; links gone since the last scan are dropped from both.
fn record_motion(
    motions: &mut HashMap<sys::Key, Motion>,
    alive: &Mutex<HashMap<Ends, Instant>>,
    links: &[Link],
    now: Instant,
) {
    let mut moving = HashMap::with_capacity(links.len());
    let mut moved = Vec::new();
    let mut present = HashSet::with_capacity(links.len());
    for link in links {
        let ends = link.local.zip(link.peer);
        present.extend(ends);
        let mut motion = motions.remove(&link.key).unwrap_or_default();
        if let (Some(ends), Some(at)) = (ends, motion.observe(now, link.received)) {
            moved.push((ends, at));
        }
        moving.insert(link.key, motion);
    }
    *motions = moving;
    let mut alive = alive.lock().unwrap_or_else(PoisonError::into_inner);
    alive.retain(|ends, _| present.contains(ends));
    alive.extend(moved);
}

fn watch(ports: &[u16], alive: &Mutex<HashMap<Ends, Instant>>, stop: &mpsc::Receiver<()>) {
    let mut stalls: HashMap<sys::Key, Option<Stall>> = HashMap::new();
    let mut motions: HashMap<sys::Key, Motion> = HashMap::new();
    let mut quiet = crate::quiet::Quiet::default();
    while let Err(mpsc::RecvTimeoutError::Timeout) = stop.recv_timeout(SCAN) {
        let now = Instant::now();
        let links = sys::accepted(ports);
        record_motion(&mut motions, alive, &links, now);
        let mut seen = HashMap::with_capacity(stalls.len());
        for link in links {
            let mut stall = stalls.get(&link.key).copied().flatten();
            let since = stall.map(|s| s.since);
            if stalled(&mut stall, link.waiting, link.taken, now) {
                let peer = link.peer.map(|p| p.ip().to_string()).unwrap_or_default();
                if sys::cut(&link)
                    && let Some(held_back) = quiet.admit(
                        "link cut",
                        &peer,
                        crate::clock::Clock::now_ns(&crate::clock::SystemMonotonicClock),
                    )
                {
                    let unread_for = since.map(|since| now.duration_since(since));
                    warn!(
                        peer = ?link.peer,
                        waiting = link.waiting,
                        ?unread_for,
                        held_back,
                        "a peer took almost nothing sent to it: its link is cut"
                    );
                }
                stall = None;
            }
            seen.insert(link.key, stall);
        }
        stalls = seen;
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[allow(unsafe_code, clippy::useless_conversion, clippy::cast_possible_wrap)]
mod sys {
    use std::mem::size_of;
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
    use std::os::fd::RawFd;

    use super::Link;

    pub(super) const SUPPORTED: bool = true;

    #[cfg(target_os = "linux")]
    pub(super) type Key = u64;
    #[cfg(not(target_os = "linux"))]
    pub(super) type Key = (RawFd, Option<SocketAddr>, Option<SocketAddr>);

    #[cfg(target_os = "linux")]
    const FDS: &str = "/proc/self/fd";
    #[cfg(not(target_os = "linux"))]
    const FDS: &str = "/dev/fd";

    fn descriptors() -> Vec<RawFd> {
        let Ok(dir) = std::fs::read_dir(FDS) else {
            return Vec::new();
        };
        dir.flatten()
            .filter_map(|e| e.file_name().to_str()?.parse().ok())
            .collect()
    }

    fn int_option(fd: RawFd, level: libc::c_int, name: libc::c_int) -> Option<libc::c_int> {
        let mut value: libc::c_int = 0;
        let mut len = size_of::<libc::c_int>() as libc::socklen_t;
        // SAFETY: both pointers are valid for the given length; a
        let ok =
            unsafe { libc::getsockopt(fd, level, name, (&raw mut value).cast(), &raw mut len) }
                == 0;
        ok.then_some(value)
    }

    fn address(
        fd: RawFd,
        get: unsafe extern "C" fn(
            libc::c_int,
            *mut libc::sockaddr,
            *mut libc::socklen_t,
        ) -> libc::c_int,
    ) -> Option<SocketAddr> {
        // SAFETY: an all-zero `sockaddr_storage` is valid.
        let mut storage: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
        let mut len = size_of::<libc::sockaddr_storage>() as libc::socklen_t;
        // SAFETY: `storage` is valid for `len` bytes.
        if unsafe { get(fd, (&raw mut storage).cast(), &raw mut len) } != 0 {
            return None;
        }
        match libc::c_int::from(storage.ss_family) {
            libc::AF_INET => {
                // SAFETY: the kernel wrote a `sockaddr_in`.
                let v4 = unsafe { *(&raw const storage).cast::<libc::sockaddr_in>() };
                Some(SocketAddr::new(
                    IpAddr::V4(Ipv4Addr::from(u32::from_be(v4.sin_addr.s_addr))),
                    u16::from_be(v4.sin_port),
                ))
            }
            libc::AF_INET6 => {
                // SAFETY: the kernel wrote a `sockaddr_in6`.
                let v6 = unsafe { *(&raw const storage).cast::<libc::sockaddr_in6>() };
                Some(SocketAddr::new(
                    IpAddr::V6(Ipv6Addr::from(v6.sin6_addr.s6_addr)),
                    u16::from_be(v6.sin6_port),
                ))
            }
            _ => None,
        }
    }

    fn local(fd: RawFd) -> Option<SocketAddr> {
        address(fd, libc::getsockname)
    }

    fn peer(fd: RawFd) -> Option<SocketAddr> {
        address(fd, libc::getpeername)
    }

    fn on_ports(fd: RawFd, ports: &[u16]) -> Option<bool> {
        let kind = int_option(fd, libc::SOL_SOCKET, libc::SO_TYPE)?;
        if kind != libc::SOCK_STREAM {
            return None;
        }
        let at = local(fd)?;
        if !ports.contains(&at.port()) {
            return None;
        }
        Some(int_option(fd, libc::SOL_SOCKET, libc::SO_ACCEPTCONN)? != 0)
    }

    #[cfg(target_os = "linux")]
    fn key(fd: RawFd) -> Option<Key> {
        let target = std::fs::read_link(format!("/proc/self/fd/{fd}")).ok()?;
        target
            .to_str()?
            .strip_prefix("socket:[")?
            .strip_suffix(']')?
            .parse()
            .ok()
    }

    #[cfg(not(target_os = "linux"))]
    fn key(fd: RawFd) -> Option<Key> {
        Some((fd, local(fd), peer(fd)))
    }

    /// Bytes waiting, a count that grows as the peer takes bytes, and bytes received.
    #[cfg(target_os = "linux")]
    fn counters(fd: RawFd) -> Option<(u64, u64, u64)> {
        const BYTES_ACKED: usize = 120;
        const BYTES_RECEIVED: usize = 128;
        let mut info = [0_u8; 256];
        let mut len = info.len() as libc::socklen_t;
        // SAFETY: `info` is valid for `len` bytes.
        let ok = unsafe {
            libc::getsockopt(
                fd,
                libc::IPPROTO_TCP,
                libc::TCP_INFO,
                info.as_mut_ptr().cast(),
                &raw mut len,
            )
        } == 0;
        if !ok || (len as usize) < BYTES_RECEIVED + 8 {
            return None;
        }
        let acked = u64::from_ne_bytes(info[BYTES_ACKED..BYTES_ACKED + 8].try_into().ok()?);
        let received =
            u64::from_ne_bytes(info[BYTES_RECEIVED..BYTES_RECEIVED + 8].try_into().ok()?);
        let mut waiting: libc::c_int = 0;
        // SAFETY: SIOCOUTQ writes one int.
        if unsafe { libc::ioctl(fd, libc::TIOCOUTQ, &raw mut waiting) } != 0 {
            return None;
        }
        Some((u64::try_from(waiting).unwrap_or(0), acked, received))
    }

    #[cfg(not(target_os = "linux"))]
    fn counters(fd: RawFd) -> Option<(u64, u64, u64)> {
        // SAFETY: an all-zero `tcp_connection_info` is valid.
        let mut info: libc::tcp_connection_info = unsafe { std::mem::zeroed() };
        let mut len = size_of::<libc::tcp_connection_info>() as libc::socklen_t;
        // SAFETY: `info` is valid for `len` bytes.
        let ok = unsafe {
            libc::getsockopt(
                fd,
                libc::IPPROTO_TCP,
                libc::TCP_CONNECTION_INFO,
                (&raw mut info).cast(),
                &raw mut len,
            )
        } == 0;
        ok.then(|| {
            (
                u64::from(info.tcpi_snd_sbbytes),
                info.tcpi_txbytes
                    .saturating_sub(info.tcpi_txretransmitbytes),
                info.tcpi_rxbytes,
            )
        })
    }

    pub(super) fn accepted(ports: &[u16]) -> Vec<Link> {
        descriptors()
            .into_iter()
            .filter_map(|fd| {
                if on_ports(fd, ports)? {
                    return None;
                }
                let key = key(fd)?;
                let (waiting, taken, received) = counters(fd)?;
                Some(Link {
                    fd,
                    key,
                    local: local(fd),
                    peer: peer(fd),
                    waiting,
                    taken,
                    received,
                })
            })
            .collect()
    }

    /// The descriptor and key of the process's connected TCP socket from `local` to `remote`.
    pub(super) fn connected(local: SocketAddr, remote: SocketAddr) -> Option<(RawFd, Key)> {
        descriptors().into_iter().find_map(|fd| {
            let stream = int_option(fd, libc::SOL_SOCKET, libc::SO_TYPE)? == libc::SOCK_STREAM;
            (stream && self::local(fd)? == local && peer(fd)? == remote)
                .then(|| key(fd).map(|key| (fd, key)))
                .flatten()
        })
    }

    /// The counters of descriptor `fd`, while it still holds the socket `held` names.
    pub(super) fn sample(fd: RawFd, held: &Key) -> Option<(u64, u64, u64)> {
        (key(fd)? == *held).then(|| counters(fd)).flatten()
    }

    pub(super) fn cut(link: &Link) -> bool {
        // SAFETY: duplicating a descriptor has no effect on the original.
        let dup = unsafe { libc::fcntl(link.fd, libc::F_DUPFD_CLOEXEC, 0) };
        if dup < 0 {
            return false;
        }
        let same = key(dup).is_some_and(|key| key == same_key(link, dup));
        if same {
            let linger = libc::linger {
                l_onoff: 1,
                l_linger: 0,
            };
            // SAFETY: the value is valid for the given length; both calls
            unsafe {
                libc::setsockopt(
                    dup,
                    libc::SOL_SOCKET,
                    libc::SO_LINGER,
                    (&raw const linger).cast(),
                    size_of::<libc::linger>() as libc::socklen_t,
                );
                libc::shutdown(dup, libc::SHUT_RDWR);
            }
        }
        // SAFETY: `dup` is this function's own descriptor.
        unsafe { libc::close(dup) };
        same
    }

    #[cfg(target_os = "linux")]
    fn same_key(link: &Link, _dup: RawFd) -> Key {
        link.key
    }

    #[cfg(not(target_os = "linux"))]
    fn same_key(link: &Link, dup: RawFd) -> Key {
        (dup, link.key.1, link.key.2)
    }

    #[cfg(target_os = "linux")]
    pub(super) fn bound_silent_links(ports: &[u16]) {
        let timeout_ms = super::LINK_SILENCE.as_millis() as libc::c_int;
        let mut bounded = 0;
        for fd in descriptors() {
            if on_ports(fd, ports) != Some(true) {
                continue;
            }
            // SAFETY: the value is valid for the given length.
            let set = unsafe {
                libc::setsockopt(
                    fd,
                    libc::IPPROTO_TCP,
                    libc::TCP_USER_TIMEOUT,
                    (&raw const timeout_ms).cast(),
                    size_of::<libc::c_int>() as libc::socklen_t,
                ) == 0
            };
            bounded += usize::from(set);
        }
        tracing::debug!(?ports, bounded, "listeners reset silent links");
    }

    #[cfg(not(target_os = "linux"))]
    pub(super) fn bound_silent_links(_ports: &[u16]) {}
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
mod sys {
    use super::Link;

    pub(super) const SUPPORTED: bool = false;
    pub(super) type Key = i32;

    pub(super) fn accepted(_ports: &[u16]) -> Vec<Link> {
        Vec::new()
    }

    pub(super) fn connected(
        _local: std::net::SocketAddr,
        _remote: std::net::SocketAddr,
    ) -> Option<(i32, Key)> {
        None
    }

    pub(super) fn sample(_fd: i32, _key: &Key) -> Option<(u64, u64, u64)> {
        None
    }

    pub(super) fn cut(_link: &Link) -> bool {
        false
    }

    pub(super) fn bound_silent_links(_ports: &[u16]) {}
}

#[cfg(test)]
mod tests {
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
}
