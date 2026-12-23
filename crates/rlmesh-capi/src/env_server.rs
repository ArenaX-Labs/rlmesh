#![allow(unsafe_code)]
use crate::abi::{
    sizing,
    status::{CapiError, RLMeshStatus, guard, guard_value},
};
use crate::codec::RLMeshBytes;
use crate::contract::RLMeshEnvContract;
use crate::env_api::{BorrowedEnv, BorrowedVectorEnv, Claim, RLMeshEnv, RLMeshVectorEnv};
use crate::ffi;
use crate::value::handle::write_out;
use rlmesh::{EnvServer, EnvServerOptions, Protection, ServeOptions};
use std::ffi::c_char;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

pub(crate) use crate::adapters::RLMeshEnvTags;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshServeOptions {
    pub struct_size: usize,
    pub close_timeout_seconds: f64,
    pub suites: *const *const c_char,
    pub suites_len: usize,
    pub protection: i32,
    pub has_close_timeout_seconds: bool,
    pub has_protection: bool,
    pub post_quantum_integrity: bool,
    pub _reserved: [u8; 1],
}
fn protection(value: i32) -> Option<Protection> {
    match value {
        1 => Some(Protection::Integrity),
        2 => Some(Protection::Encrypted),
        _ => None,
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_protection_str(value: i32) -> *const c_char {
    match protection(value) {
        Some(Protection::Integrity) => c"integrity".as_ptr(),
        Some(Protection::Encrypted) => c"encrypted".as_ptr(),
        None => std::ptr::null(),
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshExtEnvServerOptions {
    pub struct_size: usize,
    pub host_runtime_json: *const c_char,
    pub publish_describe: bool,
    pub _reserved: [u8; std::mem::size_of::<usize>() - 1],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RLMeshEnvServerOptions {
    pub struct_size: usize,
    pub address: *const c_char,
    pub options: *const RLMeshServeOptions,
    pub tags: *const RLMeshEnvTags,
    pub ext: *const RLMeshExtEnvServerOptions,
    pub close_env_on_shutdown: bool,
    pub _reserved: [u8; 7],
}
pub(crate) unsafe fn serve_options(
    ptr: *const RLMeshServeOptions,
) -> Result<Option<ServeOptions>, CapiError> {
    let Some(o) = unsafe { sizing::read(ptr, "RLMeshServeOptions") }? else {
        return Ok(None);
    };
    if o._reserved != [0; 1] {
        return Err(CapiError::type_error("reserved serve bytes must be zero"));
    }
    Ok(Some(ServeOptions {
        close_timeout: ffi::given(o.has_close_timeout_seconds, o.close_timeout_seconds)
            .map(|seconds| ffi::duration(seconds, "close_timeout_seconds"))
            .transpose()?,
        protection: ffi::given(o.has_protection, o.protection)
            .map(|value| {
                protection(value).ok_or_else(|| CapiError::invalid_arg("invalid protection"))
            })
            .transpose()?,
        suites: unsafe { ffi::suites(o.suites, o.suites_len) }?,
        post_quantum_integrity: o.post_quantum_integrity,
    }))
}
unsafe fn options(
    ptr: *const RLMeshEnvServerOptions,
) -> Result<(EnvServerOptions, serde_json::Map<String, serde_json::Value>), CapiError> {
    let Some(o) = unsafe { sizing::read(ptr, "RLMeshEnvServerOptions") }? else {
        return Ok((EnvServerOptions::default(), serde_json::Map::new()));
    };
    let ext = unsafe { sizing::read(o.ext, "RLMeshExtEnvServerOptions") }?;
    let ext = ext
        .map(|e| -> Result<_, CapiError> {
            // The publication's host declaration is applied by the C binding
            // after the facade has validated and constructed the server.
            Ok((
                rlmesh::ext::EnvServerOptions {
                    publish_describe: e.publish_describe,
                },
                unsafe { ffi::text(e.host_runtime_json) }?,
            ))
        })
        .transpose()?;
    let host = ext
        .as_ref()
        .and_then(|(_, host)| host.as_deref())
        .map(crate::describe::host_runtime)
        .transpose()?
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();
    Ok((
        EnvServerOptions {
            address: unsafe { ffi::text(o.address) }?,
            options: unsafe { serve_options(o.options) }?,
            tags: unsafe { o.tags.as_ref() }.map(|t| t.0.clone()),
            close_env_on_shutdown: o.close_env_on_shutdown,
            ext: ext.map(|(e, _)| e),
        },
        host,
    ))
}
/// A call holds the server while it runs, so freeing the handle in a callback of that call is safe.
pub struct RLMeshEnvServer(Arc<Served>);
pub(crate) struct Served {
    server: EnvServer,
    contract: RLMeshEnvContract,
    stopped: Arc<AtomicBool>,
    lanes: Vec<BorrowedEnv>,
    vector: Option<BorrowedVectorEnv>,
    _claims: Vec<Claim>,
    close_env_on_shutdown: bool,
    _factory_drain: Option<crate::env_factory::ServeDrain>,
}
impl RLMeshEnvServer {
    pub(crate) fn facade(&self) -> &EnvServer {
        &self.0.server
    }
}
impl Served {
    pub(crate) fn server(&self) -> &EnvServer {
        &self.server
    }
}
impl Drop for Served {
    fn drop(&mut self) {
        let _ = self.server.shutdown();
        self.stopped.store(true, Ordering::Release);
        for lane in &self.lanes {
            lane.finish(self.close_env_on_shutdown);
        }
        if let Some(v) = &self.vector {
            v.finish(self.close_env_on_shutdown);
        }
        rlmesh::binding::env_server_join_abandoned(&self.server);
    }
}
pub(crate) unsafe fn require(ptr: *const RLMeshEnvServer) -> Result<Arc<Served>, CapiError> {
    unsafe { ptr.as_ref() }
        .map(|server| Arc::clone(&server.0))
        .ok_or_else(|| CapiError::invalid_arg("null server"))
}
fn output(
    server: EnvServer,
    stopped: Arc<AtomicBool>,
    lanes: Vec<BorrowedEnv>,
    vector: Option<BorrowedVectorEnv>,
    claims: Vec<Claim>,
    close_env_on_shutdown: bool,
    out: *mut *mut RLMeshEnvServer,
) -> Result<(), CapiError> {
    let contract = RLMeshEnvContract::new(rlmesh::binding::env_contract_to_wire(
        server.env_contract(),
    )?);
    unsafe {
        /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
        write_out(
            out,
            Box::into_raw(Box::new(RLMeshEnvServer(Arc::new(Served {
                server,
                contract,
                stopped,
                lanes,
                vector,
                _claims: claims,
                close_env_on_shutdown,
                _factory_drain: None,
            })))),
        )
    }
}
pub(crate) fn factory_output(
    server: EnvServer,
    drain: crate::env_factory::ServeDrain,
    out: *mut *mut RLMeshEnvServer,
) -> Result<(), CapiError> {
    let contract = match rlmesh::binding::env_contract_to_wire(server.env_contract()) {
        Ok(contract) => RLMeshEnvContract::new(contract),
        Err(error) => {
            // Stop/join serving and any timed-out actor before the independent
            // C drain closes its envs. Rust Drop itself remains bounded.
            let _ = server.shutdown();
            rlmesh::binding::env_server_join_abandoned(&server);
            drop(server);
            return Err(error.into());
        }
    };
    // SAFETY: the start entry point validated writable output storage.
    unsafe {
        write_out(
            out,
            Box::into_raw(Box::new(RLMeshEnvServer(Arc::new(Served {
                server,
                contract,
                stopped: Arc::new(AtomicBool::new(false)),
                lanes: Vec::new(),
                vector: None,
                _claims: Vec::new(),
                close_env_on_shutdown: true,
                _factory_drain: Some(drain),
            })))),
        )
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_env_server_new(
    envs: *const *mut RLMeshEnv,
    envs_len: usize,
    opts: *const RLMeshEnvServerOptions,
    out: *mut *mut RLMeshEnvServer,
) -> RLMeshStatus {
    guard(|| {
        if out.is_null() {
            return Err(CapiError::invalid_arg("null out"));
        }
        let (opts, host) = unsafe { options(opts) }?;
        let envs = unsafe { crate::spaces::slice_arg(envs, envs_len, "envs") }?;
        if envs.is_empty() {
            return Err(CapiError::invalid_arg("envs must not be empty"));
        }
        let stopped = Arc::new(AtomicBool::new(false));
        let mut claims = Vec::new();
        let mut lanes = Vec::new();
        for &env in envs {
            let e =
                unsafe { env.as_ref() }.ok_or_else(|| CapiError::type_error("null env lane"))?;
            claims.push(Claim::new(&e.leased)?);
            lanes.push(BorrowedEnv {
                inner: Arc::clone(&e.inner),
                stopped: Arc::clone(&stopped),
            });
        }
        let close_env_on_shutdown = opts.close_env_on_shutdown;
        let server = EnvServer::lanes(lanes.clone(), opts)?;
        rlmesh::binding::env_server_binding_host(&server, "rlmesh-capi", "c", host)?;
        output(
            server,
            stopped,
            lanes,
            None,
            claims,
            close_env_on_shutdown,
            out,
        )
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_env_server_new_vector(
    env: *mut RLMeshVectorEnv,
    opts: *const RLMeshEnvServerOptions,
    out: *mut *mut RLMeshEnvServer,
) -> RLMeshStatus {
    guard(|| {
        if out.is_null() {
            return Err(CapiError::invalid_arg("null out"));
        }
        let (opts, host) = unsafe { options(opts) }?;
        let e = unsafe { env.as_ref() }.ok_or_else(|| CapiError::type_error("null vector env"))?;
        let claims = vec![Claim::new(&e.leased)?];
        let stopped = Arc::new(AtomicBool::new(false));
        let v = BorrowedVectorEnv {
            inner: Arc::clone(&e.inner),
            stopped: Arc::clone(&stopped),
        };
        let close_env_on_shutdown = opts.close_env_on_shutdown;
        let server = EnvServer::vector(v.clone(), opts)?;
        rlmesh::binding::env_server_binding_host(&server, "rlmesh-capi", "c", host)?;
        output(
            server,
            stopped,
            Vec::new(),
            Some(v),
            claims,
            close_env_on_shutdown,
            out,
        )
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_env_server_address(
    server: *const RLMeshEnvServer,
    out: *mut RLMeshBytes,
) -> RLMeshStatus {
    guard(|| {
        ffi::bytes(
            out,
            unsafe {
                // SAFETY: the FFI contract supplies live handles and writable output storage.
                require(server)
            }?
            .server
            .address()
            .to_string(),
        )
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_env_server_env_contract(
    server: *const RLMeshEnvServer,
) -> *const RLMeshEnvContract {
    guard_value(std::ptr::null(), || {
        unsafe {
            // SAFETY: the FFI contract supplies live handles and writable output storage.
            require(server)
        }
        .map_or(std::ptr::null(), |s| std::ptr::from_ref(&s.contract))
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_env_server_repr(
    server: *const RLMeshEnvServer,
    out: *mut RLMeshBytes,
) -> RLMeshStatus {
    guard(|| {
        ffi::bytes(
            out,
            unsafe {
                // SAFETY: the FFI contract supplies live handles and writable output storage.
                require(server)
            }?
            .server
            .to_string(),
        )
    })
}
macro_rules! lifecycle {
    ($name:ident,$method:ident) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $name(server: *mut RLMeshEnvServer) -> RLMeshStatus {
            guard(|| {
                unsafe {
                    // SAFETY: the FFI contract supplies live handles and writable output storage.
                    require(server)
                }?
                .server
                .$method()?;
                Ok(())
            })
        }
    };
}
lifecycle!(rlmesh_env_server_start, start);
lifecycle!(rlmesh_env_server_serve, serve);
lifecycle!(rlmesh_env_server_shutdown, shutdown);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_env_server_wait(
    server: *mut RLMeshEnvServer,
    timeout: *const f64,
    out_stopped: *mut bool,
) -> RLMeshStatus {
    guard(|| {
        if out_stopped.is_null() {
            return Err(CapiError::invalid_arg("null out_stopped"));
        }
        let timeout = unsafe { timeout.as_ref() }
            .map(|&v| ffi::duration(v, "timeout"))
            .transpose()?;
        match rlmesh::binding::env::env_server_wait(
            &unsafe {
                // SAFETY: the FFI contract supplies live handles and writable output storage.
                require(server)
            }?
            .server,
            timeout,
        )? {
            None => unsafe {
                // SAFETY: the FFI contract supplies live handles and writable output storage.
                write_out(out_stopped, false)
            },
            Some(result) => {
                unsafe {
                    // SAFETY: the FFI contract supplies live handles and writable output storage.
                    write_out(out_stopped, true)
                }?;
                result.map_err(Into::into)
            }
        }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_env_server_free(server: *mut RLMeshEnvServer) {
    guard_value((), || {
        if server.is_null() {
            return;
        }
        let RLMeshEnvServer(served) = *unsafe { Box::from_raw(server) };
        if rlmesh::binding::env_server_in_callback(&served.server) {
            // The callback is what a release waits for, so another thread waits for it.
            let _ = std::thread::Builder::new()
                .name("rlmesh-server-free".to_string())
                .spawn(move || {
                    let _ = served.server.shutdown();
                    drop(served);
                });
        }
    });
}
