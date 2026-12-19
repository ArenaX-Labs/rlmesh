use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

use super::*;

const CHILD: &str = "RLMESH_TEST_LINK_GATE_CHILD";

fn mode(path: &Path) -> u32 {
    std::fs::metadata(path).expect("stat").permissions().mode() & 0o777
}

fn blocked(scratch: &Path, name: &str) -> std::path::PathBuf {
    let path = scratch.join(name);
    std::fs::write(&path, b"").expect("write a blocking file");
    path
}

#[test]
fn a_gate_with_no_default_directory_gets_a_private_temp_dir() {
    let scratch = tempfile::tempdir().unwrap();
    let temp = scratch.path().join("tmp");
    std::fs::create_dir(&temp).unwrap();
    let unwritable = [
        blocked(scratch.path(), "runtime"),
        blocked(scratch.path(), "cache"),
    ]
    .map(|dir| dir.join("rlmesh"));

    let first = gate_in(unwritable.clone(), &temp, ".link.1", b"u:p").unwrap();
    let second = gate_in(unwritable, &temp, ".link.1", b"u:p").unwrap();
    let dir = first.parent().unwrap();
    assert_eq!(dir.parent(), Some(temp.as_path()));
    assert_ne!(
        dir,
        second.parent().unwrap(),
        "each gate gets a directory of its own"
    );
    assert_eq!(mode(dir), 0o700);
    assert_eq!(mode(&first), 0o600);
    assert_eq!(std::fs::read(&first).unwrap(), b"u:p");

    discard_dictionary(&first);
    discard_dictionary(&second);
    assert_eq!(std::fs::read_dir(&temp).unwrap().count(), 0);
}

#[test]
fn a_writable_default_is_used_and_kept() {
    let scratch = tempfile::tempdir().unwrap();
    let cache = scratch.path().join("cache").join("rlmesh");
    let gate = gate_in([cache.clone()], scratch.path(), ".link.2", b"u:p").unwrap();
    assert_eq!(gate, cache.join(".link.2"));
    discard_dictionary(&gate);
    assert!(cache.is_dir(), "a shared directory outlives its gates");
}

#[test]
fn nothing_writable_names_the_override() {
    let scratch = tempfile::tempdir().unwrap();
    let temp = blocked(scratch.path(), "tmp");
    let error = gate_in([], &temp, ".link.3", b"u:p").unwrap_err();
    assert!(error.to_string().contains(RUNTIME_DIR_VAR), "{error}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gate_child() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    let base = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
    let mut placed = host_at(base, "gate", Duration::from_millis(250), false)
        .await
        .expect("host on loopback");
    placed.close().await.expect("close");
}

fn host_without_home(temp: &Path, cache: &Path, runtime_dir: Option<&Path>) -> String {
    let mut command = Command::new(std::env::current_exe().expect("test binary"));
    command
        .args([
            "--exact",
            "address::hosting::tests::gate_child",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .env_remove("HOME")
        .env_remove("XDG_RUNTIME_DIR")
        .env_remove(crate::address::HOST_IDENTITY_VAR)
        .env_remove(RUNTIME_DIR_VAR)
        .env("XDG_CACHE_HOME", cache)
        .env("TMPDIR", temp);
    if let Some(dir) = runtime_dir {
        command.env(RUNTIME_DIR_VAR, dir);
    }
    let output = command.output().expect("run the child");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        output.status.success(),
        !text.contains("panicked"),
        "{text}"
    );
    text
}

const KEYLESS_CHILD: &str = "RLMESH_TEST_KEYLESS_CHILD";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn keyless_child() {
    use crate::address::credentials::credential;
    use crate::wire::CtlStatus;
    if std::env::var_os(KEYLESS_CHILD).is_none() {
        return;
    }
    let daemon: AddressKey = std::fs::read_to_string(
        crate::address::daemon_dir()
            .expect("state dir")
            .join(crate::address::LOCAL_KEY),
    )
    .expect("the scratch daemon key")
    .parse()
    .expect("a key");
    let wide = SocketAddr::from((Ipv4Addr::UNSPECIFIED, 0));
    let mut host = host_at(wide, "lan", Duration::from_millis(250), true)
        .await
        .expect("insecure host");
    let port = host.address.base.port();
    let hosted = host.address.key.clone().expect("hosted key");
    let loopback = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    assert_eq!(
        credential(loopback, None).expect("hosted key"),
        hosted.credential()
    );
    let other = SocketAddr::from((Ipv4Addr::LOCALHOST, port.wrapping_add(7)));
    assert_eq!(
        credential(other, None).expect("daemon key"),
        daemon.credential()
    );
    let remote = SocketAddr::from(([192, 0, 2, 7], port));
    let refused = credential(remote, None).expect_err("no key beyond loopback");
    assert_eq!(
        refused.refusal().map(|r| r.status),
        Some(CtlStatus::Unauthenticated),
        "{refused}"
    );
    assert_eq!(
        crate::address::link_auth(remote, Some(&hosted)).map(|link| link.password),
        Some(hosted.link_password())
    );
    assert!(crate::address::link_auth(remote, None).is_none());
    host.close().await.expect("close");
}

#[test]
fn a_keyless_join_takes_a_key_only_for_a_loopback_host() {
    let scratch = tempfile::tempdir().unwrap();
    let (_, key) = crate::address::launch_identity().unwrap();
    crate::address::write_private(
        &scratch.path().join(crate::address::LOCAL_KEY),
        key.to_string().as_bytes(),
    )
    .unwrap();
    let output = Command::new(std::env::current_exe().expect("test binary"))
        .args([
            "--exact",
            "address::hosting::tests::keyless_child",
            "--nocapture",
        ])
        .env(KEYLESS_CHILD, "1")
        .env(crate::address::STATE_DIR_VAR, scratch.path())
        .env_remove(crate::address::HOST_IDENTITY_VAR)
        .output()
        .expect("run the child");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.status.success() && text.contains("1 passed"),
        "{text}"
    );
}

#[test]
fn gate_without_home() {
    let scratch = tempfile::tempdir().unwrap();
    let cache = blocked(scratch.path(), "cache");
    let temp = scratch.path().join("tmp");
    std::fs::create_dir(&temp).unwrap();

    let text = host_without_home(&temp, &cache, None);
    assert!(!text.contains("panicked"), "{text}");
    assert_eq!(
        std::fs::read_dir(&temp).unwrap().count(),
        0,
        "the gate is cleaned up"
    );

    let blocked_temp = blocked(scratch.path(), "no-tmp");
    let text = host_without_home(&blocked_temp, &cache, None);
    assert!(text.contains(RUNTIME_DIR_VAR), "{text}");

    let runtime = scratch.path().join("runtime");
    let text = host_without_home(&blocked_temp, &cache, Some(&runtime));
    assert!(!text.contains("panicked"), "{text}");
    assert!(runtime.is_dir());
    let left: Vec<_> = std::fs::read_dir(&runtime)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(left, ["hosts"], "{left:?}");
    assert_eq!(std::fs::read_dir(runtime.join("hosts")).unwrap().count(), 0);
}
