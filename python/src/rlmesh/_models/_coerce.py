from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple


class _RandomSample:
    def __repr__(self) -> str:
        return "RANDOM_SAMPLE"


RANDOM_SAMPLE = _RandomSample()
"""Pass as the model to :func:`rlmesh.run` to sample actions."""


class CoercedModel(NamedTuple):
    predict: Callable[[Any], Any]
    spec: object | None
    on_episode_end: Callable[..., None] | None
    on_close: Callable[[], None] | None
    policy: Any
    predict_chunk: Callable[..., Any] | None = None
    predict_batch: Callable[..., Any] | None = None
    predict_chunk_batch: Callable[..., Any] | None = None
    preprocess: Callable[[Any], Any] | None = None
    preprocess_batch: Callable[[Any], Any] | None = None


def coerce_model(
    source: Any,
    *,
    spec: object | None,
) -> CoercedModel:
    from .._bootstrap.loaders import construct_authored_model, looks_like_policy

    # A policy *class* is also callable, so check the policy shape first.
    if looks_like_policy(source):
        inst = construct_authored_model(source)
        return CoercedModel(
            inst.predict,
            spec if spec is not None else getattr(inst, "spec", None),
            getattr(inst, "reset", None),
            getattr(inst, "close", None),
            inst,
            predict_chunk=getattr(inst, "predict_chunk", None),
            predict_batch=getattr(inst, "predict_batch", None),
            predict_chunk_batch=getattr(inst, "predict_chunk_batch", None),
            preprocess=getattr(inst, "preprocess", None),
            preprocess_batch=getattr(inst, "preprocess_batch", None),
        )
    if callable(source):
        return CoercedModel(
            source,
            spec,
            getattr(source, "reset", None),
            getattr(source, "close", None),
            None,
        )
    raise TypeError(
        "Model source must be a predict callable or a policy object with predict(); "
        f"got {type(source).__name__}"
    )
