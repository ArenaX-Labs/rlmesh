from __future__ import annotations

from typing import TYPE_CHECKING

from ._adapter_mode import NO_ADAPTER

if TYPE_CHECKING:
    from ..adapters import Adapter
    from ..specs import EnvContract

__all__ = ["resolve_adapter"]


def resolve_adapter(
    spec: object | None, contract: EnvContract | None, trust_entrypoints: bool
) -> Adapter | None:
    """``None`` for a model that takes the env's observations as they are.

    A tagged env with ``spec=None`` is refused: that model would predict on observations it does not expect.
    """
    from ..adapters import (
        ENV_METADATA_KEY,
        AdapterResolutionError,
        ModelSpec,
        resolve_from_contract,
    )

    if spec is NO_ADAPTER:
        return None
    metadata = contract.metadata if contract is not None else None
    tagged = ENV_METADATA_KEY in (metadata or {})
    if spec is None:
        if tagged:
            raise AdapterResolutionError(
                "the env publishes adapter tags but this model has spec=None; "
                "pass spec=<ModelSpec> to adapt, or spec=NO_ADAPTER if the model "
                "adapts its own observations"
            )
        return None
    if not isinstance(spec, ModelSpec):
        raise AdapterResolutionError(
            f"a model spec must be a ModelSpec or NO_ADAPTER; got {type(spec).__name__}"
        )
    if contract is None:
        raise AdapterResolutionError(
            "resolving a spec'd adapter requires an env contract, but the env exposes none"
        )
    return resolve_from_contract(contract, spec, trust_entrypoints=trust_entrypoints)
