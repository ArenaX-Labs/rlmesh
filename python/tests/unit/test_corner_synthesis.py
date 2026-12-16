from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
import rlmesh
import rlmesh.numpy
from rlmesh._models._corners import _synthesize_corners
from rlmesh._value_conversion import identity_bridge
from rlmesh.numpy import _numpy_bridge as bridge


def _pcb(observations, horizon):
    n = observations["x"].shape[0]
    return np.stack(
        [np.stack([[lane, frame] for frame in range(horizon)]) for lane in range(n)]
    )


def _pc(observations, horizon):
    return np.stack([[0, frame] for frame in range(horizon)])


def _pb(observations):
    n = observations["x"].shape[0]
    return np.stack([[lane, -1] for lane in range(n)])


def _p(observations):
    return np.array([0, -1])


SINGLE = {"x": np.zeros(3)}
FUSED = {"x": np.zeros((4, 3))}


CHUNK_FRAMES = [[0, frame] for frame in range(5)]
BATCH_FROM_CHUNK = [[lane, 0] for lane in range(4)]
BATCH_LANES = [[lane, -1] for lane in range(4)]


@pytest.mark.parametrize(
    ("given", "predict", "chunk", "batch"),
    [
        pytest.param(
            (None, None, None, _pcb),
            [0, 0],
            CHUNK_FRAMES,
            BATCH_FROM_CHUNK,
            id="chunk-batch-alone-yields-all-four",
        ),
        pytest.param(
            (None, _pc, None, None),
            [0, 0],
            CHUNK_FRAMES,
            None,
            id="chunk-alone-yields-predict-only",
        ),
        pytest.param(
            (None, None, _pb, None),
            [0, -1],
            None,
            BATCH_LANES,
            id="batch-alone-yields-predict-no-chunk",
        ),
        pytest.param(
            (_p, None, None, None),
            [0, -1],
            None,
            None,
            id="predict-alone-synthesizes-nothing",
        ),
        pytest.param(
            (_p, _pc, _pb, _pcb),
            [0, -1],
            CHUNK_FRAMES,
            BATCH_LANES,
            id="explicit-corners-are-never-overwritten",
        ),
    ],
)
def test_synthesis_fills_only_the_derivable_corners(
    given: tuple[Any, Any, Any, Any],
    predict: list[int],
    chunk: list[list[int]] | None,
    batch: list[list[int]] | None,
) -> None:
    corners = _synthesize_corners(bridge, *given)
    for supplied, corner in zip(given, corners, strict=True):
        if supplied is not None:
            assert corner is supplied
    p, pc, pb, pcb = corners
    assert p is not None
    assert cast("Any", p(SINGLE)).tolist() == predict
    if chunk is None:
        assert pc is None
    else:
        assert cast("Any", pc)(SINGLE, 5).tolist() == chunk
    if batch is None:
        assert pb is None
    else:
        assert cast("Any", pb)(FUSED).tolist() == batch
    assert (pcb is None) == (given[3] is None)


def test_tie_predict_prefers_batch_over_chunk() -> None:
    p, pc, pb, pcb = _synthesize_corners(bridge, None, _pc, _pb, None)
    assert p is not None
    assert cast("Any", p(SINGLE)).tolist() == [
        0,
        -1,
    ]


def test_identity_bridge_cannot_dechunk() -> None:
    p, pc, pb, pcb = _synthesize_corners(identity_bridge, None, None, None, _pcb)
    assert pc is not None
    assert pb is None and p is None


def test_subclass_with_only_chunk_batch_constructs_and_runs() -> None:
    class M(rlmesh.numpy.Model):
        spec = rlmesh.NO_ADAPTER

        def predict_chunk_batch(self, observations, horizon):
            return _pcb(observations, horizon)

    m = M()
    assert m._raw_predict is not None
    assert m._raw_predict_chunk is not None
    assert m._raw_predict_batch is not None
    assert m._raw_predict_chunk_batch is not None
    assert cast("Any", m._raw_predict)(SINGLE).tolist() == [0, 0]
    assert cast("Any", m._raw_predict_batch)(FUSED)[:, 0].tolist() == [0, 1, 2, 3]
    assert cast("Any", m._raw_predict_chunk)(SINGLE, 3).shape == (3, 2)


def test_subclass_with_no_corner_still_errors() -> None:
    with pytest.raises(TypeError):

        class M(rlmesh.numpy.Model):
            spec = rlmesh.NO_ADAPTER

        M()


def test_synthesized_chunk_corner_accepts_keyword_horizon() -> None:
    _, pc, _, _ = _synthesize_corners(bridge, None, None, None, _pcb)
    assert cast("Any", pc)(SINGLE, horizon=4).shape == (4, 2)


def test_horizon_mode_detects_positional_and_keyword_spellings() -> None:
    from rlmesh._models._corners import _horizon_mode

    assert _horizon_mode(lambda obs: obs) is None
    assert _horizon_mode(lambda obs, h: obs) == "positional"
    assert _horizon_mode(lambda obs, execution_horizon=1: obs) == "positional"
    assert _horizon_mode(lambda obs, *args: obs) == "positional"
    assert _horizon_mode(lambda obs, *, execution_horizon=1: obs) == "keyword"
    assert _horizon_mode(lambda obs, *, other=1: obs) is None


def _chunk_without_horizon(self: Any, observation: Any) -> Any:
    self.seen.append(None)
    return np.stack([[0, frame] for frame in range(4)])


def _chunk_with_execution_horizon(
    self: Any, observation: Any, execution_horizon: int = 1
) -> Any:
    self.seen.append(execution_horizon)
    return np.stack([[0, frame] for frame in range(execution_horizon)])


def _chunk_keyword_only_execution_horizon(
    self: Any, observation: Any, *, execution_horizon: int = 1
) -> Any:
    self.seen.append(execution_horizon)
    return np.stack([[0, frame] for frame in range(execution_horizon)])


@pytest.mark.parametrize(
    ("predict_chunk", "horizon", "shape", "seen"),
    [
        pytest.param(
            _chunk_without_horizon, 2, (4, 2), [None], id="without-horizon-swallows-it"
        ),
        pytest.param(
            _chunk_with_execution_horizon,
            3,
            (3, 2),
            [3],
            id="execution-horizon-receives-runtime-value",
        ),
        pytest.param(
            _chunk_keyword_only_execution_horizon,
            3,
            (3, 2),
            [3],
            id="keyword-only-execution-horizon-receives-runtime-value",
        ),
    ],
)
def test_predict_chunk_takes_the_horizon_as_it_declares(
    predict_chunk: Any, horizon: int, shape: tuple[int, int], seen: list[int | None]
) -> None:
    model_type = type(
        "M",
        (rlmesh.numpy.Model,),
        {"spec": rlmesh.NO_ADAPTER, "predict_chunk": predict_chunk},
    )
    m = cast("Any", model_type())
    m.seen = []
    chunk = m._raw_predict_chunk(SINGLE, horizon)
    assert chunk.shape == shape
    assert m.seen == seen


def _pc_list(observations, horizon):
    return [10 + frame for frame in range(horizon)]


def test_dechunk_handles_python_list_chunk() -> None:
    p, _, _, _ = _synthesize_corners(bridge, None, _pc_list, None, None)
    assert cast("Any", p)(SINGLE) == 10


def _pc_dict_frames(observations, horizon):
    return [{"arm": np.full(2, frame)} for frame in range(horizon)]


def test_dechunk_handles_list_of_dict_frames() -> None:
    p, _, _, _ = _synthesize_corners(bridge, None, _pc_dict_frames, None, None)
    assert cast("Any", p)(SINGLE)["arm"].tolist() == [0, 0]


def test_dechunk_holds_a_declared_native_chunk_at_horizon_one() -> None:
    def _short(obs: Any, execution_horizon: int = 1) -> Any:
        return np.zeros((execution_horizon, 2), np.float32)

    def _whole(obs: Any, execution_horizon: int = 1) -> Any:
        return np.zeros((8, 2), np.float32)

    obs = np.zeros(2, np.float32)
    p, _, _, _ = _synthesize_corners(bridge, None, _short, None, None, lambda: 8)
    assert p is not None
    with pytest.raises(
        ValueError, match="native_chunk=8 but its chunk corner returned 1"
    ):
        p(obs)
    p, _, _, _ = _synthesize_corners(bridge, None, _whole, None, None, lambda: 8)
    assert p is not None
    assert cast("Any", p(obs)).shape == (2,)


def test_first_frame_recurses_into_dict_action() -> None:
    from rlmesh._models._corners import _first_frame

    chunk = {"arm": np.arange(6).reshape(3, 2), "grip": np.arange(3).reshape(3, 1)}
    frame = cast("Any", _first_frame(chunk))
    assert frame["arm"].tolist() == [0, 1]
    assert frame["grip"].tolist() == [0]


def test_first_frame_rejects_empty_chunk() -> None:
    from rlmesh._models._corners import _first_frame

    with pytest.raises(ValueError, match="empty chunk"):
        _first_frame([])
    with pytest.raises(ValueError, match="empty chunk"):
        _first_frame(np.zeros((0, 2)))


def test_the_default_predict_batch_says_how_predict_meets_a_vector_env() -> None:
    class M(rlmesh.numpy.Model):
        def predict(self, observation):
            return observation

    with pytest.raises(
        NotImplementedError,
        match=r"overlapping predicts.*one lane per predict.*whole batch in predict",
    ):
        M().predict_batch(np.zeros((4, 3)))
