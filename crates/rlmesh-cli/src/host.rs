//! `rlmesh host` (installed as `rlmeshd` too): this machine's session host, in
//! the foreground or as a service.

use std::io::Write;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use rlmesh_session::address::{
    self, AddressKey, DEFAULT_SESSION, LEASE_GRACE, LOCAL_KEY, TENANT, session_id, write_private,
};
use rlmesh_session::auth::HostIdentity;
use rlmesh_session::auth::address::{base32, unbase32};
use rlmesh_session::authority::SealPolicy;
use rlmesh_session::pairing::PairService;
use rlmesh_session::record::Rolling;
use rlmesh_session::server::SessionServer;
#[cfg(unix)]
use rlmesh_session::wire::PairInfo;
use rlmesh_session::wire::{Role, TenantId};
use rlmesh_session::{HostConfig, SystemMonotonicClock};
use zeroize::Zeroizing;

use crate::cli::HostArgs;
use crate::devices::{DEVICES, Pin, Table};

/// The host's own keys in the state directory.
pub const HOST_KEY: &str = "host.key";
const RELOAD: Duration = Duration::from_millis(500);

fn init_logging() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(rlmesh_session::DEFAULT_LOG_FILTER));
    use tracing_subscriber::prelude::*;
    let capped = tracing_subscriber::filter::filter_fn(rlmesh_session::logging::may_record);
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stderr()))
        .finish()
        .with(capped)
        .try_init();
}

/// The state directory: `dir`, else [`address::daemon_dir`].
pub fn state_dir(dir: Option<&Path>) -> Result<PathBuf> {
    dir.map(Path::to_path_buf)
        .or_else(address::daemon_dir)
        .context("no state directory for rlmesh host: pass --state-dir")
}

fn read_pair(path: &Path) -> Result<Option<Zeroizing<[[u8; 32]; 2]>>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => Zeroizing::new(text),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err).with_context(|| path.display().to_string()),
    };
    let bad = || format!("{} is not two base32 keys", path.display());
    let (a, b) = text.trim().split_once('.').with_context(bad)?;
    let pair = [
        unbase32(a).with_context(bad)?,
        unbase32(b).with_context(bad)?,
    ];
    Ok(Some(Zeroizing::new(pair)))
}

/// The address key `local.key` holds (`{secret}.{host}` and any extensions), read with the one
/// address parser: `None` when there is none, an error naming the file and why otherwise.
fn read_local(path: &Path) -> Result<Option<AddressKey>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => Zeroizing::new(text),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err).with_context(|| path.display().to_string()),
    };
    text.parse::<AddressKey>()
        .map(Some)
        .with_context(|| format!("{} is not an address key", path.display()))
}

/// The host identity in `dir`, made on first start (`host.key` and `local.key`,
/// 0600).
pub fn identity(dir: &Path) -> Result<HostIdentity> {
    let fresh = || -> Result<Arc<HostIdentity>> {
        Ok(HostConfig::new(TenantId::new(TENANT)?, session_id(DEFAULT_SESSION)).identity)
    };
    let (mut noise, mut sign) = (Zeroizing::new([0_u8; 32]), Zeroizing::new([0_u8; 32]));
    let host_path = dir.join(HOST_KEY);
    match read_pair(&host_path)? {
        Some(pair) => {
            noise.copy_from_slice(&pair[0]);
            sign.copy_from_slice(&pair[1]);
        }
        None => {
            fresh()?.write_secrets(&mut noise, &mut sign);
            let text = Zeroizing::new(format!(
                "{}.{}",
                Zeroizing::new(base32(&noise)).as_str(),
                Zeroizing::new(base32(&sign)).as_str()
            ));
            write_private(&host_path, text.as_bytes())
                .with_context(|| host_path.display().to_string())?;
        }
    }
    let local_path = dir.join(LOCAL_KEY);
    let held = read_local(&local_path)?;
    let mut local = match &held {
        Some(key) => Zeroizing::new(*key.local_secret()),
        None => Zeroizing::new(*fresh()?.local_secret()),
    };
    let identity = HostIdentity::from_secrets(&mut noise, &mut sign, &mut local);
    let key = AddressKey::of(&identity);
    // Rewritten only when it names another credential, so extensions written there are kept.
    if !held.as_ref().is_some_and(|held| held.same_credential(&key)) {
        let text = Zeroizing::new(key.to_string());
        write_private(&local_path, text.as_bytes())
            .with_context(|| local_path.display().to_string())?;
    }
    Ok(identity)
}

// TODO: one address per host; list every interface's when a robot is on
// more than one network.
pub fn advertised(base: SocketAddr) -> Vec<String> {
    if !base.ip().is_unspecified() {
        return vec![base.to_string()];
    }
    let routed = std::net::UdpSocket::bind((base.ip(), 0))
        .and_then(|socket| {
            let probe: SocketAddr = if base.is_ipv4() {
                "192.0.2.1:9".parse().map_err(std::io::Error::other)?
            } else {
                "[2001:db8::1]:9".parse().map_err(std::io::Error::other)?
            };
            socket.connect(probe)?;
            socket.local_addr()
        })
        .map(|local| local.ip());
    match routed {
        Ok(ip) if !ip.is_unspecified() => vec![SocketAddr::new(ip, base.port()).to_string()],
        _ => Vec::new(),
    }
}

/// `rlmesh host`: hosts until SIGINT or SIGTERM.
pub async fn host(args: &HostArgs, stdout: &mut impl Write, stderr: &mut impl Write) -> Result<()> {
    init_logging();
    let dir = state_dir(args.state_dir.as_deref())?;
    let identity = Arc::new(identity(&dir)?);
    let table = Table::read(&dir)?;
    let (devices, pins) = table.host()?;
    let base = match args.listen {
        Some(base) => base,
        None => SocketAddr::from((Ipv4Addr::UNSPECIFIED, address::well_known_port()?)),
    };
    let mut config = HostConfig::new(TenantId::new(TENANT)?, session_id(DEFAULT_SESSION));
    config.identity = identity.clone();
    config.devices = devices;
    config.pins = pins;
    config.clock = SystemMonotonicClock.shared();
    config.lease_grace = args.lease_grace.unwrap_or(LEASE_GRACE);
    if let Some(grace) = args.presence_grace {
        config.presence_grace = grace;
    }
    config.rearm_robots = args.rearm_robots;
    if !base.ip().is_loopback() && !args.no_seal {
        config.seal = SealPolicy::All;
    }
    config.health_log = None;
    let (transport, base) = address::open_listener(base, None)
        .await
        .with_context(|| format!("could not listen on {base} (is a host already there?)"))?;
    let board_data = rlmesh_session::host::BoardData::from(args.board_data);
    config.datagram = board_data.open(base).await?;
    config.datagram_strict = board_data.strict();
    let udp = config.datagram.as_ref().map(|relay| relay.port());
    let recordings = recordings(args)?;
    let server = Arc::new(match &recordings {
        Some(dir) => {
            SessionServer::start_recording(transport.clone(), config, rolling(args, dir.clone()))
                .await?
        }
        None => SessionServer::start(transport.clone(), config).await?,
    });
    server.limit_sessions(usize::try_from(args.max_sessions).unwrap_or(usize::MAX));
    let service = Arc::new(PairService::start(&transport, identity.clone()).await?);
    let (apply, mut applying) = tokio::sync::mpsc::channel::<tokio::sync::oneshot::Sender<()>>(4);
    #[cfg(unix)]
    let local = crate::pair::serve_local(crate::pair::Local {
        dir: dir.clone(),
        service: service.clone(),
        host: PairInfo {
            device: String::new(),
            host_key: *identity.static_public(),
            host_id: identity.host_id(),
            addresses: advertised(base),
        },
        apply,
    })?;
    #[cfg(not(unix))]
    drop((apply, service));
    // One line: a reader that closes the pipe after it must not fail a second write.
    let reach = match advertised(base).first() {
        Some(address) if base.ip().is_unspecified() => format!(", reachable at {address}"),
        Some(_) => String::new(),
        None => {
            writeln!(
                stderr,
                "no network route to pick an address from: run rlmesh host with \
                 --listen <LAN IP>:<port>"
            )?;
            String::new()
        }
    };
    let udp = match udp {
        Some(port) if board_data.strict() => format!(
            "; boards' realtime parts over UDP port {port} (open it in the firewall), never \
             back to TCP: a measurement setting"
        ),
        Some(port) => format!(
            "; boards' realtime parts over UDP port {port} (open it in the firewall), else TCP"
        ),
        None => String::new(),
    };
    writeln!(
        stdout,
        "rlmesh host on {base} as {}, state in {}{reach}{udp}",
        identity.host_id(),
        dir.display()
    )?;
    if let Some(dir) = &recordings {
        writeln!(stdout, "recording to {}", dir.display())?;
    }
    stdout.flush()?;
    let mut applied = (table, crate::devices::today());
    let mut refused: Option<String> = None;
    let mut shutdown = std::pin::pin!(shutdown_signal());
    loop {
        let now = tokio::select! {
            result = &mut shutdown => {
                result?;
                break;
            }
            Some(done) = applying.recv() => Some(done),
            () = tokio::time::sleep(RELOAD) => None,
        };
        if now.is_none()
            && let Err(err) = pin_first_embodiments(&dir, &server, stderr).await
        {
            let _ = writeln!(stderr, "rlmesh host: robot pins not written: {err:#}");
        }
        reload(&dir, &server, &mut applied, &mut refused, stderr).await;
        if let Some(done) = now {
            let _ = done.send(());
        }
    }
    #[cfg(unix)]
    {
        local.abort();
        let _ = std::fs::remove_file(dir.join(crate::pair::SOCKET));
    }
    server.shutdown().await;
    transport.close().await?;
    Ok(())
}

fn rolling(args: &HostArgs, dir: PathBuf) -> Rolling {
    let mut rolling = Rolling::new(dir);
    if let Some(keep) = args.record_keep {
        rolling.max_age = keep;
    }
    if let Some(bytes) = args.record_max_size {
        rolling.max_bytes = bytes;
    }
    if let Some(bytes) = args.record_min_free {
        rolling.min_free_bytes = bytes;
    }
    if let Some(keep) = args.incidents_keep {
        rolling.incident_max_age = keep;
    }
    if let Some(bytes) = args.incidents_max_size {
        rolling.incident_max_bytes = bytes;
    }
    rolling
}

fn recordings(args: &HostArgs) -> Result<Option<PathBuf>> {
    if args.no_record {
        return Ok(None);
    }
    match &args.record_dir {
        Some(dir) => Ok(Some(dir.clone())),
        None => Rolling::default_dir()
            .context("no user data directory to record into (pass --record-dir or --no-record)")
            .map(Some),
    }
}

async fn reload(
    dir: &Path,
    server: &SessionServer,
    applied: &mut (Table, i64),
    refused: &mut Option<String>,
    stderr: &mut impl Write,
) {
    match Table::read(dir) {
        Ok(table) if table != applied.0 || crate::devices::today() != applied.1 => {
            let Ok((devices, pins)) = table.host() else {
                return;
            };
            server.set_devices(devices, pins).await;
            let _ = writeln!(stderr, "rlmesh host: {DEVICES} applied");
            *applied = (table, crate::devices::today());
            *refused = None;
        }
        Ok(_) => *refused = None,
        Err(err) => {
            let err = format!("{err:#}");
            if refused.as_ref() != Some(&err) {
                let _ = writeln!(stderr, "rlmesh host: {DEVICES} not applied: {err}");
            }
            *refused = Some(err);
        }
    }
}

async fn pin_first_embodiments(
    dir: &Path,
    server: &SessionServer,
    stderr: &mut impl Write,
) -> Result<()> {
    let table = Table::read(dir)?;
    let mut new = Vec::new();
    for snapshot in server.snapshots().await {
        for robot in &snapshot.roster {
            let name = robot.id.as_str();
            if robot.present
                && robot.has_role(Role::Embodiment)
                && snapshot.parts.iter().any(|p| p.owner == robot.id)
                && !table.robots.contains_key(name)
                && table.may_pin(&robot.device)
            {
                new.push((name.to_string(), robot.device.clone()));
            }
        }
    }
    if new.is_empty() {
        return Ok(());
    }
    crate::devices::edit(dir, |table| {
        for (robot, device) in new {
            let _ = writeln!(stderr, "rlmesh host: pinned robot {robot} to {device}");
            table.robots.entry(robot).or_insert(Pin { device });
        }
        Ok(())
    })
}

#[cfg(unix)]
pub(crate) async fn shutdown_signal() -> std::io::Result<()> {
    use tokio::signal::unix::{SignalKind, signal};
    let mut term = signal(SignalKind::terminate())?;
    tokio::select! {
        result = tokio::signal::ctrl_c() => result?,
        _ = term.recv() => {}
    }
    Ok(())
}

#[cfg(not(unix))]
pub(crate) async fn shutdown_signal() -> std::io::Result<()> {
    tokio::signal::ctrl_c().await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_daemon_keeps_a_local_key_with_an_unknown_non_critical_extension_and_refuses_a_critical_one()
     {
        let dir = tempfile::tempdir().unwrap();
        let first = identity(dir.path()).unwrap();
        let path = dir.path().join(LOCAL_KEY);
        let plain = std::fs::read_to_string(&path).unwrap();
        let extended = format!("{}.naa", plain.trim());
        std::fs::write(&path, &extended).unwrap();
        let again = identity(dir.path()).unwrap();
        assert_eq!(again.local_public(), first.local_public());
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            extended,
            "kept as written"
        );

        std::fs::write(&path, format!("{}.crl", plain.trim())).unwrap();
        let err = format!("{:#}", identity(dir.path()).unwrap_err());
        assert!(err.contains("\"rl\""), "{err}");
        assert!(!err.contains(plain.trim()), "never the key");
    }
}
