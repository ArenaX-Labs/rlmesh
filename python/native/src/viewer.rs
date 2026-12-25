use rlmesh::binding::lock::{Mutex, MutexGuard};
use std::path::Path;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use rlmesh::recorder::VideoCodec;
use rlmesh::recorder::video::{Encoding, ThreadedVideoWriter};
use rlmesh::viewer::{Backend, FrameFormat, Hud, Viewer};

/// The live viewer behind ``view=``, fed one HWC uint8 frame per step.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh", name = "PyViewer")]
pub struct PyViewer {
    inner: Mutex<Option<Viewer>>,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyViewer {
    #[new]
    #[pyo3(signature = (terminal=true, http_port=None, fps=30, format=None, quality=75))]
    fn new(
        terminal: bool,
        http_port: Option<u16>,
        fps: u32,
        format: Option<String>,
        quality: u8,
    ) -> Self {
        let mut backends = Vec::new();
        if terminal {
            backends.push(Backend::Terminal);
        }
        if let Some(port) = http_port {
            backends.push(Backend::Http(port));
        }
        let format = match format.as_deref() {
            Some(f) if f.eq_ignore_ascii_case("png") => FrameFormat::Png,
            _ => FrameFormat::Jpeg(quality),
        };
        Self {
            inner: Mutex::new(Some(Viewer::new(&backends, fps, format))),
        }
    }

    /// The camera labels to choose from, and the first one.
    fn set_sources(&self, sources: Vec<String>, default: usize) {
        if let Some(viewer) = self.lock().as_ref() {
            viewer.set_sources(sources, default);
        }
    }

    /// The label chosen in the terminal or the browser.
    fn selected_source(&self) -> Option<String> {
        self.lock().as_ref().and_then(Viewer::selected_source)
    }

    /// Whether it would draw now: ask before an expensive frame.
    fn wants_frame(&self) -> bool {
        self.lock().as_ref().is_some_and(Viewer::wants_frame)
    }

    /// Feed one contiguous HWC uint8 frame.
    fn feed_frame(&self, buf: Vec<u8>, width: u32, height: u32, channels: u32) {
        if let Some(viewer) = self.lock().as_ref() {
            viewer.feed_frame(&buf, width, height, channels);
        }
    }

    /// Update the figures it shows. Those left out are not shown.
    #[pyo3(signature = (
        step, reward, outcome, *,
        model_ms=0.0, env_ms=0.0, sps=0.0, elapsed_s=0.0,
        episode=0, episodes=0, seed=-1, width=0, height=0, chunk_pos=0, chunk_len=0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn feed_hud(
        &self,
        step: i64,
        reward: f64,
        outcome: &str,
        model_ms: f64,
        env_ms: f64,
        sps: f64,
        elapsed_s: f64,
        episode: i64,
        episodes: i64,
        seed: i64,
        width: u32,
        height: u32,
        chunk_pos: i64,
        chunk_len: i64,
    ) {
        if let Some(viewer) = self.lock().as_ref() {
            viewer.feed_hud(Hud {
                step,
                reward,
                outcome: outcome.to_string(),
                model_ms,
                env_ms,
                sps,
                elapsed_s,
                episode,
                episodes,
                seed,
                width,
                height,
                chunk_pos,
                chunk_len,
                ..Default::default()
            });
        }
    }

    /// Whether the user quit in the terminal, whose raw mode swallows the real SIGINT.
    fn should_quit(&self) -> bool {
        self.lock().as_ref().is_some_and(Viewer::should_quit)
    }

    /// Take a request to end only this episode (the ``n`` key or ``/skip``).
    fn take_skip(&self) -> bool {
        self.lock().as_ref().is_some_and(Viewer::take_skip)
    }

    /// What failed to come up.
    fn warnings(&self) -> Vec<String> {
        self.lock()
            .as_ref()
            .map(Viewer::warnings)
            .unwrap_or_default()
    }

    /// Restore the terminal and stop the HTTP server.
    fn close(&self) {
        *self.lock() = None;
    }
}

impl PyViewer {
    fn lock(&self) -> MutexGuard<'_, Option<Viewer>> {
        self.inner.lock().unwrap_or_else(|err| err.into_inner())
    }
}

/// Encodes HWC uint8 frames to an ``.mp4`` on a thread of its own (AV1, or H.264 through ffmpeg).
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh", name = "PyVideoWriter")]
pub struct PyVideoWriter {
    inner: Mutex<Option<ThreadedVideoWriter>>,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyVideoWriter {
    #[new]
    #[pyo3(signature = (path, width, height, fps=30, quality=60, codec="av1", ffmpeg=None))]
    fn new(
        path: String,
        width: u32,
        height: u32,
        fps: u32,
        quality: u8,
        codec: &str,
        ffmpeg: Option<String>,
    ) -> PyResult<Self> {
        let encoding = encoding(codec, quality, ffmpeg)?;
        let writer = ThreadedVideoWriter::create(Path::new(&path), width, height, fps, &encoding)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Mutex::new(Some(writer)),
        })
    }

    /// Raise unless ``codec`` can record here: H.264 needs an ``ffmpeg`` with libx264.
    #[staticmethod]
    #[pyo3(signature = (codec, ffmpeg=None))]
    fn check_codec(codec: &str, ffmpeg: Option<String>) -> PyResult<()> {
        encoding(codec, 60, ffmpeg).map(drop)
    }

    /// Queue a copy of one contiguous HWC uint8 frame of 1, 3 or 4 channels, so that the env steps
    /// while it is encoded. A later call or ``finish`` raises a failure to encode it.
    fn write_frame(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(
            type_repr = "builtins.bytes | builtins.bytearray | builtins.memoryview",
            imports = ("builtins")
        ))]
        buf: PyBuffer<u8>,
        width: u32,
        height: u32,
        channels: u32,
    ) -> PyResult<()> {
        let owned = buf.to_vec(py)?;
        crate::gate::detach(py, || {
            let mut guard = self.lock();
            let writer = guard
                .as_mut()
                .ok_or_else(|| PyRuntimeError::new_err("video writer already finished"))?;
            writer
                .push(owned, width, height, channels)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        })
    }

    /// Finish the file; returns ``(frame_count, width, height)``.
    fn finish(&self, py: Python<'_>) -> PyResult<(u32, u32, u32)> {
        crate::gate::detach(py, || {
            let mut writer = self
                .lock()
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("video writer already finished"))?;
            let stats = writer
                .finish()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            Ok((stats.frame_count, stats.width, stats.height))
        })
    }
}

fn codec(codec: &str) -> PyResult<VideoCodec> {
    match codec {
        "av1" => Ok(VideoCodec::Av1),
        "h264" => Ok(VideoCodec::H264),
        other => Err(PyValueError::new_err(format!(
            "codec must be 'av1' or 'h264'; got {other:?}"
        ))),
    }
}

fn encoding(name: &str, quality: u8, ffmpeg: Option<String>) -> PyResult<Encoding> {
    Encoding::resolve(codec(name)?, quality, ffmpeg.as_deref().map(Path::new))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

impl PyVideoWriter {
    fn lock(&self) -> MutexGuard<'_, Option<ThreadedVideoWriter>> {
        self.inner.lock().unwrap_or_else(|err| err.into_inner())
    }
}

/// The files of each episode of a workload (``episodes/epNNNNNN/``).
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh", name = "PyEpisodeArtifacts")]
pub struct PyEpisodeArtifacts {
    pub(crate) tap: rlmesh::binding::artifacts::ArtifactTap,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyEpisodeArtifacts {
    /// ``record`` is the plan's ``record`` block as JSON; the ids go into each ``episode.json``.
    #[new]
    #[pyo3(signature = (root, record, task_id, workload_id, quality=60, codec="av1", ffmpeg=None))]
    fn new(
        root: String,
        record: &str,
        task_id: String,
        workload_id: String,
        quality: u8,
        codec: &str,
        ffmpeg: Option<String>,
    ) -> PyResult<Self> {
        use rlmesh::binding::artifacts::{ArtifactOptions, EpisodeArtifacts};
        let record = serde_json::from_str(record)
            .map_err(|e| PyValueError::new_err(format!("record: {e}")))?;
        let options = ArtifactOptions {
            record,
            task_id,
            workload_artifact_id: workload_id.clone(),
            workload_id,
            encoding: encoding(codec, quality, ffmpeg)?,
            ..ArtifactOptions::default()
        };
        Ok(Self {
            tap: std::sync::Arc::new(Mutex::new(EpisodeArtifacts::new(root, options))),
        })
    }

    /// Number the next run's episodes after `offset`.
    fn set_episode_offset(&self, offset: u32) {
        self.lock().set_episode_offset(offset);
    }

    /// The oldest closed episode's ``episode.json`` not yet taken.
    fn take_finished(&self) -> PyResult<Option<String>> {
        self.lock()
            .take_finished()
            .map(|record| serde_json::to_string(&record))
            .transpose()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// The run's phase marks (`warmup`) as a JSON list.
    fn phases(&self) -> PyResult<String> {
        serde_json::to_string(self.lock().phases())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// This machine's hardware as JSON (runs nvidia-smi).
    #[staticmethod]
    fn stamp(py: Python<'_>) -> PyResult<String> {
        crate::gate::detach(py, || {
            serde_json::to_string(&rlmesh::binding::artifacts::collect_stamp())
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

impl PyEpisodeArtifacts {
    fn lock(&self) -> MutexGuard<'_, rlmesh::binding::artifacts::EpisodeArtifacts> {
        self.tap.lock().unwrap_or_else(|err| err.into_inner())
    }
}
