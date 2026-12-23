use pyo3::prelude::*;
use rlmesh::Error as RLMeshError;
use rlmesh::binding::model::{Corner, EpisodeInfo, Preprocessed};
use rlmesh_adapters::v1::Value;

use super::PyPredict;
use super::predict::{decode_rows, episode_context_dict};
use crate::adapters::{decode_value, encode_value};

/// A model's preprocess callables, one per corner they preprocess for. A corner with one takes
/// what it returns in place of its observations.
#[derive(Default)]
pub(crate) struct PreprocessFns {
    pub(crate) predict: Option<Py<PyAny>>,
    pub(crate) chunk: Option<Py<PyAny>>,
    pub(crate) batch: Option<Py<PyAny>>,
    pub(crate) chunk_batch: Option<Py<PyAny>>,
}

impl PreprocessFns {
    pub(crate) fn clone_ref(&self, py: Python<'_>) -> Self {
        let copy = |f: &Option<Py<PyAny>>| f.as_ref().map(|f| f.clone_ref(py));
        Self {
            predict: copy(&self.predict),
            chunk: copy(&self.chunk),
            batch: copy(&self.batch),
            chunk_batch: copy(&self.chunk_batch),
        }
    }

    pub(crate) fn get(&self, corner: Corner) -> Option<&Py<PyAny>> {
        match corner {
            Corner::Predict => self.predict.as_ref(),
            Corner::PredictChunk => self.chunk.as_ref(),
            Corner::PredictBatch => self.batch.as_ref(),
            Corner::PredictChunkBatch => self.chunk_batch.as_ref(),
        }
    }

    pub(crate) fn any(&self) -> bool {
        self.predict.is_some()
            || self.chunk.is_some()
            || self.batch.is_some()
            || self.chunk_batch.is_some()
    }
}

struct PyPreprocessed(Py<PyAny>);

impl PyPredict {
    /// What `corner`'s forward receives for `observation`: its preprocess's result, else the
    /// observation itself.
    pub(super) fn preprocessed_arg<'py>(
        &self,
        py: Python<'py>,
        corner: Corner,
        observation: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        match self.preprocess_fns.get(corner) {
            Some(preprocess) => preprocess.bind(py).call1((observation,)),
            None => Ok(observation),
        }
    }

    pub(super) fn preprocess_inputs(
        &self,
        corner: Corner,
        inputs: Vec<Value>,
    ) -> rlmesh::Result<Preprocessed> {
        rlmesh::binding::check_model_call()?;
        let Some(preprocess) = self.preprocess_fns.get(corner) else {
            return Err(RLMeshError::Internal(format!(
                "{} has no preprocess stage",
                corner.name()
            )));
        };
        Python::attach(|py| -> PyResult<Py<PyAny>> {
            let argument = if corner.is_batched() {
                let list = pyo3::types::PyList::empty(py);
                for input in &inputs {
                    list.append(encode_value(py, input)?)?;
                }
                list.into_any()
            } else {
                let input = inputs.first().ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err("preprocess received no lane")
                })?;
                encode_value(py, input)?
            };
            preprocess.call1(py, (argument,))
        })
        .map(|preprocessed| Preprocessed::new(PyPreprocessed(preprocessed)))
        .map_err(|err| self.internal(err))
    }

    pub(super) fn forward_preprocessed(
        &self,
        corner: Corner,
        preprocessed: Preprocessed,
        horizon: u32,
        episodes: &[EpisodeInfo],
    ) -> rlmesh::Result<Vec<Value>> {
        rlmesh::binding::check_model_call()?;
        let Ok(PyPreprocessed(preprocessed)) = preprocessed.downcast::<PyPreprocessed>() else {
            return Err(RLMeshError::Internal(format!(
                "{} received a value its preprocess did not return",
                corner.name()
            )));
        };
        let forward = match corner {
            Corner::Predict => Some(&self.predict_fn),
            Corner::PredictChunk => self.predict_chunk_fn.as_ref(),
            Corner::PredictBatch => self.predict_batch_fn.as_ref(),
            Corner::PredictChunkBatch => self.predict_chunk_batch_fn.as_ref(),
        }
        .ok_or_else(|| RLMeshError::Internal(format!("{} is not defined", corner.name())))?;
        Python::attach(|py| -> PyResult<Vec<Value>> {
            if corner.is_batched() {
                let contexts = pyo3::types::PyList::empty(py);
                for episode in episodes {
                    contexts.append(episode_context_dict(py, Some(episode), &self.envs)?)?;
                }
                let result = if corner == Corner::PredictChunkBatch {
                    forward.call1(py, (preprocessed, horizon, contexts))?
                } else {
                    forward.call1(py, (preprocessed, contexts))?
                };
                return decode_rows(result.bind(py), episodes.len());
            }
            let context = episode_context_dict(py, episodes.first(), &self.envs)?;
            let result = if corner == Corner::PredictChunk {
                forward.call1(py, (preprocessed, horizon, context))?
            } else {
                forward.call1(py, (preprocessed, context))?
            };
            Ok(vec![decode_value(result.bind(py))?])
        })
        .map_err(|err| self.internal(err))
    }
}
