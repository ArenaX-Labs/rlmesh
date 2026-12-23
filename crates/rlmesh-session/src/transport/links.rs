//! A peer that stops reading but keeps its connection never lapses its Zenoh lease, and every
//! send to it waits: so the sockets are watched from below Zenoh, on Linux and macOS.

use std::collections::{HashMap, HashSet, VecDeque};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::time::{Duration, Instant};

use tracing::{debug, warn};

pub(crate) const SCAN: Duration = Duration::from_millis(250);
pub(crate) const STALL_PROGRESS: u64 = 1024;
const DRAIN_POLL: Duration = Duration::from_millis(10);
/// Both ways together, over one to two windows: an idle link's keep-alives move a few hundred
/// bytes.
pub(crate) const MOTION_BYTES: u64 = 4096;
pub(crate) const MOTION_WINDOW: Duration = Duration::from_secs(1);

pub(crate) type Ends = (SocketAddr, SocketAddr);

/// The default is a robot session's, whose heartbeats tell it who is there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuardLimits {
    /// With it, what the peer sends counts against [`stall`](Self::stall) too: one that sends a
    /// large message acknowledges late.
    pub silence: Option<Duration>,
    pub stall: Duration,
    pub unacknowledged: Duration,
}

impl Default for GuardLimits {
    fn default() -> Self {
        Self {
            silence: None,
            stall: Duration::from_millis(2500),
            unacknowledged: Duration::from_secs(2),
        }
    }
}

#[derive(Debug)]
pub(crate) struct LinkGuard {
    ports: Vec<u16>,
    alive: Arc<Mutex<HashMap<Ends, Instant>>>,
    /// Dropped to stop the thread.
    _stop: mpsc::Sender<()>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cut {
    Waiting,
    All,
}

impl LinkGuard {
    pub(crate) fn start(mut ports: Vec<u16>, limits: GuardLimits) -> Option<Self> {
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
        sys::bound_silent_links(&ports, limits.unacknowledged);
        let watched = ports.clone();
        let seen = Arc::clone(&alive);
        let spawned = std::thread::Builder::new()
            .name("rlmesh-links".into())
            .spawn(move || watch(&watched, limits, &seen, &stopped));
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

    pub(crate) fn sees(&self) -> bool {
        sys::SUPPORTED
    }

    pub(crate) fn cut(&self, which: Cut) -> usize {
        let mut cut = 0;
        for link in sys::accepted(&self.ports) {
            if (which == Cut::All || link.waiting > 0) && sys::cut(link.fd, &link.key) {
                cut += 1;
            }
        }
        cut
    }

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
    /// Grows as the peer takes bytes.
    taken: u64,
    received: u64,
}

/// `taken` grows as the peer takes bytes.
#[cfg_attr(not(any(target_os = "linux", target_os = "macos")), allow(dead_code))]
struct Counters {
    waiting: u64,
    taken: u64,
    received: u64,
}

#[derive(Debug, Default)]
pub(crate) struct Motion {
    samples: VecDeque<(Instant, u64)>,
}

impl Motion {
    /// The start of the window over which the link moved.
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

#[derive(Debug)]
pub(crate) struct LinkProbe {
    fd: i32,
    key: sys::Key,
    motion: Motion,
}

impl LinkProbe {
    pub(crate) fn find(local: SocketAddr, peer: SocketAddr) -> Option<Self> {
        let (fd, key) = sys::connected(local, peer)?;
        Some(Self {
            fd,
            key,
            motion: Motion::default(),
        })
    }

    pub(crate) fn sample(&mut self, now: Instant) -> Option<Instant> {
        let carried = sys::sample(self.fd, &self.key)?;
        self.motion
            .observe(now, carried.taken.saturating_add(carried.received))
    }

    /// How long the peer had sent nothing, if the link was reset for it. Only Linux tells.
    pub(crate) fn cut_if_silent(&self, silence: Duration) -> Option<Duration> {
        let silent = sys::silent_for(self.fd, &self.key)?;
        (silent >= silence && sys::cut(self.fd, &self.key)).then_some(silent)
    }
}

#[derive(Clone, Copy, Debug)]
struct Heard {
    received: u64,
    silent_since: Instant,
}

#[derive(Clone, Copy, Debug)]
struct Stall {
    since: Instant,
    waiting: u64,
    taken: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct Watched {
    heard: Option<Heard>,
    stall: Option<Stall>,
    dead: bool,
}

const GONE: &str = "a peer is gone, but a send to it still waits: until that ends, this process may \
     answer nobody";
const SILENT: &str = "a peer sent nothing, not even a keep-alive: its link is cut";
const STALLED: &str = "a peer took almost nothing sent to it: its link is cut";

/// It says so once for each link.
fn judge(
    watched: &mut Watched,
    limits: &GuardLimits,
    link: &Link,
    now: Instant,
) -> Option<(&'static str, Duration)> {
    if watched.dead {
        return None;
    }
    let dead = find_dead(watched, limits, link, now);
    watched.dead = dead.is_some();
    dead
}

fn find_dead(
    watched: &mut Watched,
    limits: &GuardLimits,
    link: &Link,
    now: Instant,
) -> Option<(&'static str, Duration)> {
    let mut progress = link.taken;
    if let Some(silence) = limits.silence {
        let silent_since = match watched.heard {
            Some(heard) if heard.received == link.received => heard.silent_since,
            _ => now,
        };
        watched.heard = Some(Heard {
            received: link.received,
            silent_since,
        });
        let silent = now.duration_since(silent_since);
        if silent >= silence {
            // A socket its peer closed has no peer address, and only a waiting send keeps it.
            let why = if link.peer.is_none() { GONE } else { SILENT };
            return Some((why, silent));
        }
        progress = progress.saturating_add(link.received);
    }
    let since = watched.stall.map_or(now, |stall| stall.since);
    stalled(
        &mut watched.stall,
        limits.stall,
        link.waiting,
        progress,
        now,
    )
    .then(|| (STALLED, now.duration_since(since)))
}

fn stalled(
    stall: &mut Option<Stall>,
    limit: Duration,
    waiting: u64,
    taken: u64,
    now: Instant,
) -> bool {
    if waiting == 0 {
        *stall = None;
        return false;
    }
    match stall {
        Some(s) if taken.saturating_sub(s.taken) < s.waiting.min(STALL_PROGRESS) => {
            now.duration_since(s.since) >= limit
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

fn watch(
    ports: &[u16],
    limits: GuardLimits,
    alive: &Mutex<HashMap<Ends, Instant>>,
    stop: &mpsc::Receiver<()>,
) {
    let mut watched: HashMap<sys::Key, Watched> = HashMap::new();
    let mut motions: HashMap<sys::Key, Motion> = HashMap::new();
    let mut quiet = crate::quiet::Quiet::default();
    while let Err(mpsc::RecvTimeoutError::Timeout) = stop.recv_timeout(SCAN) {
        let now = Instant::now();
        let links = sys::accepted(ports);
        record_motion(&mut motions, alive, &links, now);
        let mut seen = HashMap::with_capacity(watched.len());
        for link in links {
            let mut state = watched.get(&link.key).copied().unwrap_or_default();
            if let Some((why, lasted)) = judge(&mut state, &limits, &link, now) {
                let peer = link.peer.map(|p| p.ip().to_string()).unwrap_or_default();
                if sys::cut(link.fd, &link.key)
                    && let Some(held_back) = quiet.admit(
                        "link cut",
                        &peer,
                        crate::clock::Clock::now_ns(&crate::clock::SystemMonotonicClock),
                    )
                {
                    let waiting = link.waiting;
                    warn!(peer = ?link.peer, waiting, ?lasted, held_back, "{why}");
                }
            }
            seen.insert(link.key, state);
        }
        watched = seen;
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[allow(unsafe_code, clippy::useless_conversion, clippy::cast_possible_wrap)]
mod sys {
    use std::mem::size_of;
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
    use std::os::fd::RawFd;
    use std::time::Duration;

    use super::{Counters, Link};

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
        // SAFETY: both pointers are valid for the given length.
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

    #[cfg(target_os = "linux")]
    fn counters(fd: RawFd) -> Option<Counters> {
        const BYTES_ACKED: usize = 120;
        const BYTES_RECEIVED: usize = 128;
        let info = tcp_info(fd)?;
        let count = |at: usize| Some(u64::from_ne_bytes(info.get(at..at + 8)?.try_into().ok()?));
        let (taken, received) = (count(BYTES_ACKED)?, count(BYTES_RECEIVED)?);
        let mut waiting: libc::c_int = 0;
        // SAFETY: SIOCOUTQ writes one int.
        if unsafe { libc::ioctl(fd, libc::TIOCOUTQ, &raw mut waiting) } != 0 {
            return None;
        }
        Some(Counters {
            waiting: u64::try_from(waiting).unwrap_or(0),
            taken,
            received,
        })
    }

    #[cfg(target_os = "linux")]
    fn tcp_info(fd: RawFd) -> Option<Vec<u8>> {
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
        ok.then(|| info[..info.len().min(len as usize)].to_vec())
    }

    #[cfg(target_os = "linux")]
    pub(super) fn silent_for(fd: RawFd, held: &Key) -> Option<Duration> {
        const LAST_DATA_RECEIVED_MS: usize = 52;
        if key(fd)? != *held {
            return None;
        }
        let ms = tcp_info(fd)?
            .get(LAST_DATA_RECEIVED_MS..LAST_DATA_RECEIVED_MS + 4)?
            .try_into()
            .ok()?;
        Some(Duration::from_millis(u32::from_ne_bytes(ms).into()))
    }

    #[cfg(not(target_os = "linux"))]
    pub(super) fn silent_for(_fd: RawFd, _held: &Key) -> Option<Duration> {
        None
    }

    #[cfg(not(target_os = "linux"))]
    fn counters(fd: RawFd) -> Option<Counters> {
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
        ok.then(|| Counters {
            waiting: u64::from(info.tcpi_snd_sbbytes),
            taken: info
                .tcpi_txbytes
                .saturating_sub(info.tcpi_txretransmitbytes),
            received: info.tcpi_rxbytes,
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
                let Counters {
                    waiting,
                    taken,
                    received,
                } = counters(fd)?;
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

    pub(super) fn connected(local: SocketAddr, remote: SocketAddr) -> Option<(RawFd, Key)> {
        descriptors().into_iter().find_map(|fd| {
            let stream = int_option(fd, libc::SOL_SOCKET, libc::SO_TYPE)? == libc::SOCK_STREAM;
            (stream && self::local(fd)? == local && peer(fd)? == remote)
                .then(|| key(fd).map(|key| (fd, key)))
                .flatten()
        })
    }

    /// `None` once the descriptor holds another socket.
    pub(super) fn sample(fd: RawFd, held: &Key) -> Option<Counters> {
        (key(fd)? == *held).then(|| counters(fd)).flatten()
    }

    pub(super) fn cut(fd: RawFd, held: &Key) -> bool {
        // SAFETY: duplicating a descriptor has no effect on the original.
        let dup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
        if dup < 0 {
            return false;
        }
        let same = key(dup).is_some_and(|key| key == same_key(held, dup));
        if same {
            let linger = libc::linger {
                l_onoff: 1,
                l_linger: 0,
            };
            // SAFETY: the value is valid for the given length, and `dup` is open.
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
    fn same_key(held: &Key, _dup: RawFd) -> Key {
        *held
    }

    #[cfg(not(target_os = "linux"))]
    fn same_key(held: &Key, dup: RawFd) -> Key {
        (dup, held.1, held.2)
    }

    /// Set on the listening sockets: those they accept inherit it.
    #[cfg(target_os = "linux")]
    pub(super) fn bound_silent_links(ports: &[u16], unacknowledged: std::time::Duration) {
        let timeout_ms = unacknowledged.as_millis() as libc::c_int;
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
    pub(super) fn bound_silent_links(_ports: &[u16], _unacknowledged: std::time::Duration) {}
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
mod sys {
    use super::{Counters, Link};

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

    pub(super) fn sample(_fd: i32, _key: &Key) -> Option<Counters> {
        None
    }

    pub(super) fn silent_for(_fd: i32, _held: &Key) -> Option<std::time::Duration> {
        None
    }

    pub(super) fn cut(_fd: i32, _held: &Key) -> bool {
        false
    }

    pub(super) fn bound_silent_links(_ports: &[u16], _unacknowledged: std::time::Duration) {}
}

#[cfg(test)]
mod tests;
