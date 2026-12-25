from __future__ import annotations

from pathlib import Path


def test_the_root_lacks_names_that_are_gone_or_live_elsewhere() -> None:
    import rlmesh

    for name in (
        "Recipe",
        "register",
        "serving",
        "server",
        "client",
        "sandbox",
        "models",
        "Box",
        "Discrete",
        "Dict",
        "Space",
        "SpaceSpec",
        "EnvContract",
        "RemoteShutdown",
        "Value",
        "PrimitiveValue",
        "EnvLike",
        "VectorEnvLike",
        "SpaceLike",
    ):
        assert not hasattr(rlmesh, name)


def test_lazy_exports_are_discoverable() -> None:
    import rlmesh

    listing = dir(rlmesh)
    assert "describe" in listing
    assert "describe_json" in listing


def test_exception_family_is_public() -> None:
    import rlmesh
    from rlmesh import _rlmesh

    assert rlmesh.RLMeshException is _rlmesh.RLMeshException
    assert issubclass(rlmesh.EnvironmentException, rlmesh.RLMeshException)
    assert issubclass(rlmesh.ProtocolException, rlmesh.RLMeshException)
    assert issubclass(
        rlmesh.RecoverableEnvironmentException, rlmesh.EnvironmentException
    )
    assert issubclass(rlmesh.ModelException, rlmesh.RLMeshException)
    assert rlmesh.ModelException is _rlmesh.ModelException


def test_the_tensor_is_no_typing_contract() -> None:
    from rlmesh import types

    assert not hasattr(types, "Tensor")


def test_backend_namespaces_do_not_export_adapters() -> None:
    import rlmesh.numpy as rlmesh_numpy
    import rlmesh.torch as rlmesh_torch

    assert "NumpyAdapter" not in rlmesh_numpy.__all__
    assert not hasattr(rlmesh_numpy, "NumpyAdapter")

    assert "TorchAdapter" not in rlmesh_torch.__all__
    assert not hasattr(rlmesh_torch, "TorchAdapter")


def test_api_key_never_appears_in_repr_or_errors() -> None:
    import importlib
    import inspect
    import json

    import pytest
    import rlmesh

    for cls in (rlmesh.RemoteEnv, rlmesh.RemoteVectorEnv):
        parameters = inspect.signature(cls.__init__).parameters
        assert "api_key" not in parameters, cls.__name__
        assert "tls_ca_file" not in parameters, cls.__name__
        for name in ("token", "bearer", "auth"):
            assert name not in parameters, (cls.__name__, name)

    for bad in ("hidden-key\n", " hidden-key", "hidden\u00e9key"):
        with pytest.raises(TypeError) as raised:
            rlmesh.RemoteEnv("https://localhost:1", api_key=bad)
        assert "hidden" not in str(raised.value), str(raised.value)

    snapshot = Path(__file__).parents[2] / "surface/api_surface.json"
    for module_name in json.loads(snapshot.read_text(encoding="utf-8")):
        module = importlib.import_module(module_name)
        for export in module.__all__:
            lowered = export.lower()
            for needle in ("token", "auth", "credential"):
                assert needle not in lowered, (module_name, export)
