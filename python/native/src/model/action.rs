use pyo3::prelude::*;
use rlmesh::Error as RLMeshError;
use rlmesh::binding::model::ModelObservation;
use rlmesh_spaces::SpaceValue;

use super::PyPredict;
use crate::spaces::{ValueBackend, value_at_edge, values_at_edge};

impl PyPredict {
    fn label(&self) -> String {
        match &self.name {
            Some(name) => format!("model {name:?}"),
            None => "the model".to_owned(),
        }
    }

    fn misfit(&self, what: &str, space: &rlmesh_spaces::SpaceSpec, err: &PyErr) -> RLMeshError {
        let detail = crate::types::py_err_text(err);
        let detail = detail
            .strip_prefix("invalid box value: ")
            .unwrap_or(&detail);
        let model = self.label();
        RLMeshError::invalid_argument(format!(
            "{model} returned {what} that doesn't fit the action space {space}: {detail}"
        ))
    }

    fn chunk_misfit(
        &self,
        action: &Bound<'_, PyAny>,
        space: &rlmesh_spaces::SpaceSpec,
    ) -> Option<RLMeshError> {
        use rlmesh_spaces::SpaceKind;
        if !matches!(
            space.spec,
            Some(
                SpaceKind::Box(_)
                    | SpaceKind::Discrete(_)
                    | SpaceKind::MultiBinary(_)
                    | SpaceKind::MultiDiscrete(_)
            )
        ) {
            return None;
        }
        let shape: Vec<i64> = action.getattr("shape").ok()?.extract().ok()?;
        let (&k, rest) = shape.split_first()?;
        if k < 2 || rest != space.shape.as_slice() {
            return None;
        }
        let model = self.label();
        Some(RLMeshError::invalid_argument(format!(
            "{model} returned {k} actions from predict for the action space {space}: \
             predict returns one action per call; return several from predict_chunk"
        )))
    }

    pub(super) fn encode_action(
        &self,
        py: Python<'_>,
        action: &Bound<'_, PyAny>,
        space: &rlmesh_spaces::SpaceSpec,
        from_predict: bool,
    ) -> rlmesh::Result<SpaceValue> {
        if action.is_instance_of::<pyo3::exceptions::PyBaseException>() {
            return Err(self.internal(PyErr::from_value(action.clone())));
        }
        let edge = Some(&self.edge);
        let action =
            value_at_edge(py, action, space, ValueBackend::Native, edge).map_err(|err| {
                from_predict
                    .then(|| self.chunk_misfit(action, space))
                    .flatten()
                    .unwrap_or_else(|| self.misfit("an action", space, &err))
            })?;
        self.told(py, action)
    }

    pub(super) fn told<T>(&self, py: Python<'_>, encoded: T) -> rlmesh::Result<T> {
        for note in self.edge.take_notes() {
            let text = format!("{}: {note}", self.label());
            py.detach(|| {
                rlmesh::binding::emit_warning(rlmesh::WarningCategory::UserWarning, text)
            })?;
        }
        Ok(encoded)
    }

    /// One lane's native chunk as its executed frames: checked against a declared
    /// `native_chunk`, warned once per episode when short, cut to `horizon`.
    pub(super) fn chunk_frames(
        &self,
        py: Python<'_>,
        chunk: &Bound<'_, PyAny>,
        action_space: &rlmesh_spaces::SpaceSpec,
        horizon: usize,
        warn_key: &str,
    ) -> rlmesh::Result<Vec<SpaceValue>> {
        let frames_len = leading_axis_len(chunk).unwrap_or(horizon);
        let frames = values_at_edge(
            py,
            chunk,
            action_space,
            frames_len,
            ValueBackend::Native,
            Some(&self.edge),
        )
        .map_err(|err| self.misfit("an action chunk", action_space, &err))?;
        let frames = self.told(py, frames)?;
        if let Some(native) = self.native_chunk
            && frames.len() != native as usize
        {
            return Err(RLMeshError::invalid_argument(
                rlmesh::binding::model::chunk_length_text(native, frames.len(), horizon),
            ));
        }
        if self.native_chunk.is_none() && frames.len() < horizon {
            let first = self
                .short_warned
                .lock()
                .expect("short-chunk set poisoned")
                .insert(warn_key.to_string());
            if first {
                let message = rlmesh::binding::model::short_chunk_text(frames.len(), horizon);
                py.detach(|| {
                    rlmesh::binding::emit_warning(rlmesh::WarningCategory::RuntimeWarning, message)
                })?;
            }
        }
        if frames.is_empty() {
            return Err(RLMeshError::invalid_argument(
                "predict_chunk returned an empty chunk; return at least one action",
            ));
        }
        Ok(frames.into_iter().take(horizon).collect())
    }
}

fn leading_axis_len(value: &Bound<'_, PyAny>) -> Option<usize> {
    if let Ok(shape) = value.getattr("shape")
        && let Ok(first) = shape.get_item(0)
        && let Ok(len) = first.extract::<usize>()
    {
        return Some(len);
    }
    if let Ok(dict) = value.cast::<pyo3::types::PyDict>() {
        let (_, first) = dict.iter().next()?;
        return leading_axis_len(&first);
    }
    if value.is_instance_of::<pyo3::types::PyList>()
        || value.is_instance_of::<pyo3::types::PyTuple>()
    {
        return value.len().ok();
    }
    None
}

pub(super) fn short_chunk_key(observation: &ModelObservation, lane: usize) -> String {
    observation
        .route
        .episodes
        .get(lane)
        .map(|episode| episode.episode_id.clone())
        .filter(|id| !id.is_empty())
        .unwrap_or_else(|| format!("route:{}", observation.route.env_id))
}
