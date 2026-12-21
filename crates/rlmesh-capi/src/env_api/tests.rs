use super::*;
use crate::codec::RLMeshBytes;
use crate::env_server::*;
use crate::value::handle::{into_handle, value_ref};
use rlmesh::spaces::{Discrete, DiscreteOptions};
use std::ptr::{null, null_mut};
use std::sync::atomic::AtomicUsize;
#[derive(Default)]
struct Probe {
    resets: AtomicUsize,
    steps: AtomicUsize,
    closes: AtomicUsize,
    frees: AtomicUsize,
    seed: Mutex<Option<i64>>,
    slow_close: AtomicBool,
    close_entered: Mutex<Option<std::sync::mpsc::Sender<()>>>,
    close_release: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
}
unsafe extern "C" fn reset(
    ud: *mut c_void,
    seed: *const i64,
    options: *const RLMeshValue,
    obs: *mut *mut RLMeshValue,
    info: *mut *mut RLMeshValue,
) -> i32 {
    let p = unsafe { &*ud.cast::<Probe>() };
    p.resets.fetch_add(1, Ordering::Relaxed);
    *lock(&p.seed) = unsafe { seed.as_ref() }.copied();
    if !options.is_null() {
        assert!(
            unsafe {
                // SAFETY: the FFI contract supplies live handles and writable output storage.
                value_ref(options)
            }
            .ok()
            .unwrap()
            .as_dict()
            .is_ok()
        );
    }
    unsafe {
        *obs = into_handle(Value::Int(0));
        *info = into_handle(Value::Dict(
            [("blob", Value::Bytes(vec![0, 255]))].into_iter().collect(),
        ));
    }
    0
}
unsafe extern "C" fn step(
    ud: *mut c_void,
    action: *const RLMeshValue,
    obs: *mut *mut RLMeshValue,
    reward: *mut f64,
    terminated: *mut bool,
    _truncated: *mut bool,
    _info: *mut *mut RLMeshValue,
) -> i32 {
    let p = unsafe { &*ud.cast::<Probe>() };
    p.steps.fetch_add(1, Ordering::Relaxed);
    let n = unsafe {
        // SAFETY: the FFI contract supplies live handles and writable output storage.
        value_ref(action)
    }
    .ok()
    .unwrap()
    .as_int()
    .unwrap();
    unsafe {
        *obs = into_handle(Value::Int(n));
        *reward = 2.0;
        *terminated = true;
    }
    0
}
unsafe extern "C" fn close(ud: *mut c_void) -> i32 {
    let probe = unsafe { &*ud.cast::<Probe>() };
    if let Some(entered) = lock(&probe.close_entered).as_ref() {
        let _ = entered.send(());
    }
    if let Some(release) = lock(&probe.close_release).as_ref() {
        let _ = release.recv();
    }
    if unsafe { &*ud.cast::<Probe>() }
        .slow_close
        .load(Ordering::Relaxed)
    {
        std::thread::sleep(std::time::Duration::from_millis(80));
    }
    unsafe { &*ud.cast::<Probe>() }
        .closes
        .fetch_add(1, Ordering::Relaxed);
    0
}
unsafe extern "C" fn free(ud: *mut c_void) {
    unsafe { &*ud.cast::<Probe>() }
        .frees
        .fetch_add(1, Ordering::Relaxed);
}
fn new_env(p: &Probe) -> *mut RLMeshEnv {
    let space = RLMeshSpace(Discrete::new(4, DiscreteOptions::default()).unwrap().into());
    let attrs = RLMeshEnvAttributes {
        struct_size: std::mem::size_of::<RLMeshEnvAttributes>(),
        observation_space: &space,
        action_space: &space,
        render_mode: null(),
        metadata: null(),
        id: c"C-v1".as_ptr(),
    };
    let vt = RLMeshEnvVtable {
        struct_size: std::mem::size_of::<RLMeshEnvVtable>(),
        reset: Some(reset),
        step: Some(step),
        plan: None,
        render: None,
        close: Some(close),
        free_user_data: Some(free),
    };
    let mut env = null_mut();
    assert_eq!(
        unsafe {
            rlmesh_env_new(
                &vt,
                std::ptr::from_ref(p).cast_mut().cast(),
                &attrs,
                &mut env,
            )
        },
        RLMeshStatus::Ok
    );
    env
}
#[test]
fn facade_server_roundtrips_typed_callbacks_over_session() {
    let p = Probe::default();
    let env = new_env(&p);
    let mut server = null_mut();
    assert_eq!(
        unsafe { rlmesh_env_server_new(&env, 1, null(), &mut server) },
        RLMeshStatus::Ok
    );
    assert_eq!(rlmesh_env_server_start(server), RLMeshStatus::Ok);
    let mut addr = RLMeshBytes::from_vec(vec![]);
    assert_eq!(
        rlmesh_env_server_address(server, &mut addr),
        RLMeshStatus::Ok
    );
    let address = String::from_utf8(unsafe { addr.into_vec() }).unwrap();
    let mut client = rlmesh::RemoteEnv::new(rlmesh::RemoteEnvOptions {
        address: Some(address),
        ..Default::default()
    })
    .unwrap();
    let (obs, info) = client.reset(Some(7), Some(&Metadata::new())).unwrap();
    assert_eq!(obs, Value::Int(0));
    assert_eq!(info.get("blob"), Some(&Value::Bytes(vec![0, 255])));
    assert_eq!(*lock(&p.seed), Some(7));
    let (obs, reward, done, _, _) = client.step(Value::Int(2)).unwrap();
    assert_eq!((obs, reward, done), (Value::Int(2), 2.0, true));
    client.close().unwrap();
    assert_eq!(rlmesh_env_server_shutdown(server), RLMeshStatus::Ok);
    unsafe {
        rlmesh_env_server_free(server);
        rlmesh_env_free(env);
    }
    assert_eq!(p.closes.load(Ordering::Relaxed), 1);
    assert_eq!(p.frees.load(Ordering::Relaxed), 1);
}
#[test]
fn server_free_drains_a_callback_past_its_facade_close_deadline() {
    use std::time::Duration;
    let p = Probe::default();
    let (closing, entered) = std::sync::mpsc::channel();
    let (release, blocked) = std::sync::mpsc::channel();
    *lock(&p.close_entered) = Some(closing);
    *lock(&p.close_release) = Some(blocked);
    let env = new_env(&p);
    let serve = RLMeshServeOptions {
        struct_size: std::mem::size_of::<RLMeshServeOptions>(),
        close_timeout_seconds: 0.001,
        suites: null(),
        suites_len: 0,
        protection: 0,
        has_close_timeout_seconds: true,
        has_protection: false,
        post_quantum_integrity: false,
        _reserved: [0; 1],
    };
    let opts = RLMeshEnvServerOptions {
        struct_size: std::mem::size_of::<RLMeshEnvServerOptions>(),
        address: null(),
        options: &serve,
        tags: null(),
        ext: null(),
        close_env_on_shutdown: true,
        _reserved: [0; 7],
    };
    let mut server = null_mut();
    assert_eq!(
        unsafe { rlmesh_env_server_new(&env, 1, &opts, &mut server) },
        RLMeshStatus::Ok
    );
    assert_ne!(rlmesh_env_server_shutdown(server), RLMeshStatus::Ok);
    entered.recv_timeout(Duration::from_secs(5)).unwrap();
    let pointer = server as usize;
    let (done, joined) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        unsafe {
            rlmesh_env_server_free(pointer as *mut RLMeshEnvServer);
        }
        done.send(()).unwrap();
    });
    let early = joined.recv_timeout(Duration::from_millis(100));
    release.send(()).unwrap();
    worker.join().unwrap();
    assert!(
        early.is_err(),
        "C free must wait for the abandoned callback"
    );
    joined.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(p.closes.load(Ordering::Relaxed), 1);
    unsafe {
        rlmesh_env_free(env);
    }
}
