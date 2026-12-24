use crate::facade::{PyFacadeHooks, value_to_py};
use crate::model::LastPyError;
use crate::spaces::{
    ValueBackend, action_misfit, env_contract_to_py, meta_map_to_pydict, py_any_to_meta_map,
    py_any_to_space_value_with_backend,
};
use crate::types::to_py_err;
use pyo3::prelude::*;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use rlmesh::binding::lock::Mutex;
use std::sync::Arc;

#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh")]
pub struct PyBinding {
    /// `None` while a call is using it.
    inner: Mutex<Option<rlmesh::Binding<'static>>>,
    made_in: u32,
    contract: Py<PyAny>,
    action_space: rlmesh_spaces::SpaceSpec,
    last_error: LastPyError,
    done: Arc<std::sync::atomic::AtomicBool>,
    render: Arc<dyn Fn() -> rlmesh::Result<rlmesh::Value> + Send + Sync>,
}
impl PyBinding {
    pub(crate) fn from_binding(
        py: Python<'_>,
        binding: rlmesh::Binding<'static>,
        last_error: LastPyError,
    ) -> PyResult<Self> {
        let contract =
            rlmesh::binding::env_contract_to_wire(binding.contract()).map_err(to_py_err)?;
        let action_space = contract.action_space.clone().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("the env publishes no action space")
        })?;
        let done = rlmesh::binding::model::binding_done_flag(&binding);
        let render = rlmesh::binding::model::binding_renderer(&binding).map_err(to_py_err)?;
        Ok(Self {
            done,
            render,
            contract: env_contract_to_py(py, &contract)?,
            action_space,
            inner: Mutex::new(Some(binding)),
            made_in: std::process::id(),
            last_error,
        })
    }

    fn with<R: Send>(
        &self,
        py: Python<'_>,
        call: impl FnOnce(&mut rlmesh::Binding<'static>) -> rlmesh::Result<R> + Send,
    ) -> PyResult<R> {
        if self.made_in != std::process::id() {
            return Err(crate::types::inherited("Binding"));
        }
        crate::gate::check_open("Binding")?;
        let outcome = crate::gate::detach(py, || {
            rlmesh::binding::lock::lend(&self.inner, |binding| {
                self.last_error.take();
                let cancel = rlmesh::binding::model::binding_cancellation(binding);
                let signalled = LastPyError::default();
                let poll = crate::facade::signal_poll(signalled.clone(), move || cancel.cancel());
                let out = rlmesh::binding::model::with_caller_poll(poll, || call(binding));
                (out, signalled.take(), self.last_error.take())
            })
        });
        let (out, signalled, kept) = outcome.ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("a binding operation is already in progress")
        })?;
        // A Ctrl-C the env took while it closed outlives a binding's close.
        let kept = kept.filter(|kept| out.is_err() || crate::types::ends_program(py, kept));
        match (out, crate::model::what_ends(py, signalled, kept)) {
            (_, Some(raised)) => Err(raised),
            (Ok(out), None) => Ok(out),
            (Err(err), None) => Err(to_py_err(err)),
        }
    }
}
#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyBinding {
    #[getter]
    fn env_contract(&self, py: Python<'_>) -> Py<PyAny> {
        self.contract.clone_ref(py)
    }
    #[getter]
    fn done(&self) -> bool {
        self.done.load(std::sync::atomic::Ordering::Acquire)
    }
    fn observe(&self, py: Python<'_>, relay: Py<PyAny>) -> PyResult<()> {
        let hooks = PyFacadeHooks::new(relay, self.last_error.clone());
        self.with(py, |b| {
            rlmesh::binding::model::observe_binding(b, Box::new(hooks.clone()), Box::new(hooks))
        })
    }
    #[pyo3(signature = (seed=None, options=None))]
    #[gen_stub(override_return_type(type_repr = "tuple[typing.Any, builtins.dict[builtins.str, typing.Any]]", imports = ("builtins", "typing")))]
    fn reset<'py>(
        &self,
        py: Python<'py>,
        seed: Option<i64>,
        options: Option<Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, pyo3::types::PyDict>)> {
        let options = options
            .map(|v| py_any_to_meta_map(&v).map(rlmesh::binding::metadata_from_wire))
            .transpose()?;
        let (obs, info) = self.with(py, |b| {
            rlmesh::binding::model::binding_reset(b, seed, options.as_ref())
        })?;
        Ok((value_to_py(py, &obs)?, meta_map_to_pydict(py, &info)?))
    }
    #[pyo3(signature = (action=None))]
    #[gen_stub(override_return_type(type_repr = "tuple[typing.Any, builtins.float, builtins.bool, builtins.bool, builtins.dict[builtins.str, typing.Any]]", imports = ("builtins", "typing")))]
    #[allow(clippy::type_complexity)]
    fn step<'py>(
        &self,
        py: Python<'py>,
        action: Option<Bound<'py, PyAny>>,
    ) -> PyResult<(
        Bound<'py, PyAny>,
        f64,
        bool,
        bool,
        Bound<'py, pyo3::types::PyDict>,
    )> {
        let action = action
            .map(|a| {
                py_any_to_space_value_with_backend(py, &a, &self.action_space, ValueBackend::Native)
                    .and_then(|a| {
                        rlmesh::binding::value_from_space(&self.action_space, a).map_err(to_py_err)
                    })
                    .map_err(|err| action_misfit(py, &self.action_space, err))
            })
            .transpose()?;
        let (obs, reward, terminated, truncated, info) =
            self.with(py, |b| rlmesh::binding::model::binding_step(b, action))?;
        Ok((
            value_to_py(py, &obs)?,
            reward,
            terminated,
            truncated,
            meta_map_to_pydict(py, &info)?,
        ))
    }
    fn render<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let frame = crate::gate::detach(py, || (self.render)()).map_err(to_py_err)?;
        if matches!(frame, rlmesh::Value::None) {
            Ok(None)
        } else {
            value_to_py(py, &frame).map(Some)
        }
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        if self.made_in != std::process::id() || crate::gate::is_closed() {
            return Ok(());
        }
        self.with(py, |b| b.close())
    }
    /// Closes the binding for a program that ends, and waits at most `seconds` for it: whether it
    /// is closed. One that another thread is using is left to that thread.
    fn close_at_exit(&self, py: Python<'_>, seconds: f64) -> PyResult<bool> {
        let taken = self.inner.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(mut binding) = taken else {
            return Ok(true);
        };
        if self.made_in != std::process::id() {
            std::mem::forget(binding);
            return Ok(true);
        }
        crate::gate::detach(py, || {
            let (closed, wait) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _ = binding.close();
                let _ = closed.send(());
            });
            let limit = std::time::Duration::try_from_secs_f64(seconds).unwrap_or_default();
            let began = std::time::Instant::now();
            loop {
                let left = limit.saturating_sub(began.elapsed());
                let look = left.min(std::time::Duration::from_millis(50));
                if wait.recv_timeout(look).is_ok() {
                    return Ok(true);
                }
                if left.is_zero() {
                    return Ok(false);
                }
                crate::client::check_signals()?;
            }
        })
    }
}

impl Drop for PyBinding {
    fn drop(&mut self) {
        let mut binding = self
            .inner
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if binding.is_none() {
            return;
        }
        // Closing waits for callbacks, which need Python's lock. A forked child's copy is its
        // parent's to close, and past the gate nobody is left who could.
        if self.made_in != std::process::id()
            || crate::gate::is_closed()
            || crate::gate::try_attach(|py| {
                crate::lifecycle::close_dropped(py, || {
                    crate::gate::detach(py, || drop(binding.take()));
                    self.last_error.take_ending()
                });
            })
            .is_none()
        {
            std::mem::forget(binding);
        }
    }
}
