from __future__ import annotations


def test_root_namespace_is_small() -> None:
    import rlmesh

    assert rlmesh.__all__ == [
        "DESCRIBE_METADATA_KEY",
        "DESCRIBE_SCHEMA_VERSION",
        "ENV_CHUNK_KEY",
        "ENV_RESET_OPTIONS_KEY",
        "ENV_TICK_HZ_KEY",
        "NO_ADAPTER",
        "RANDOM_SAMPLE",
        "BatchOptions",
        "Binding",
        "BoardData",
        "BuildInfo",
        "Clock",
        "ClockSummary",
        "EndEpisode",
        "EnvFactory",
        "EnvServer",
        "EnvTransport",
        "EnvironmentException",
        "EpisodeResult",
        "EvalReport",
        "FrameSources",
        "Host",
        "Interrupted",
        "Model",
        "ModelException",
        "Param",
        "ParamSpec",
        "ProtocolException",
        "RLMeshException",
        "Rate",
        "Reader",
        "Recorder",
        "RecoverableEnvironmentException",
        "RemoteEnv",
        "RemoteVectorEnv",
        "Robot",
        "RunContext",
        "RunHooks",
        "RunResult",
        "SandboxBuild",
        "SandboxEnv",
        "SandboxModel",
        "SandboxRuntime",
        "SandboxVectorEnv",
        "ServeOptions",
        "SessionException",
        "SessionRefused",
        "StepEvent",
        "StopRun",
        "TelemetryRow",
        "Tensor",
        "UnsafeError",
        "Variant",
        "Vector",
        "View",
        "WallRun",
        "WorkflowEditionWarning",
        "__version__",
        "adapters",
        "build_info",
        "current_workflow_edition",
        "describe",
        "describe_json",
        "params",
        "parts",
        "predict_seed",
        "run",
        "sanitize_metadata",
        "spaces",
        "specs",
        "trial_index",
        "types",
    ]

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


def test_spaces_namespace_contains_space_family() -> None:
    from rlmesh import spaces

    assert spaces.__all__ == [
        "Box",
        "Dict",
        "Discrete",
        "MultiBinary",
        "MultiDiscrete",
        "Space",
        "SpaceSpec",
        "Text",
        "Tuple",
        "from_gymnasium_space",
        "space_from_spec",
        "to_gymnasium_space",
    ]


def test_types_namespace_contains_typing_contracts_only() -> None:
    from rlmesh import types

    assert types.__all__ == [
        "BatchPredictContext",
        "EdgeStats",
        "EnvLike",
        "EnvTarget",
        "HasAddress",
        "HasEnvContract",
        "Health",
        "Held",
        "HostLink",
        "InfoDict",
        "LocalEnvTarget",
        "Metadata",
        "PredictContext",
        "PrimitiveValue",
        "SpaceLike",
        "SpecArg",
        "SupportsMake",
        "SupportsResetStep",
        "Value",
        "VectorEnvLike",
        "ViewArg",
    ]
    assert not hasattr(types, "Tensor")


def test_backend_namespaces_do_not_export_adapters() -> None:
    import rlmesh.numpy as rlmesh_numpy
    import rlmesh.torch as rlmesh_torch

    assert rlmesh_numpy.__all__ == [
        "EnvFactory",
        "Model",
        "NumpyValue",
        "RemoteEnv",
        "RemoteModel",
        "RemoteVectorEnv",
        "Robot",
        "SandboxBuild",
        "SandboxEnv",
        "SandboxInfo",
        "SandboxModel",
        "SandboxRuntime",
        "SandboxVectorEnv",
        "asarray",
        "ensure_available",
        "from_array",
        "space_from_spec",
    ]
    assert "NumpyAdapter" not in rlmesh_numpy.__all__
    assert not hasattr(rlmesh_numpy, "NumpyAdapter")

    assert rlmesh_torch.__all__ == [
        "EnvFactory",
        "Model",
        "RemoteEnv",
        "RemoteModel",
        "RemoteVectorEnv",
        "Robot",
        "SandboxBuild",
        "SandboxEnv",
        "SandboxInfo",
        "SandboxModel",
        "SandboxRuntime",
        "SandboxVectorEnv",
        "TorchValue",
        "as_tensor",
        "ensure_available",
        "from_tensor",
        "space_from_spec",
    ]
    assert "TorchAdapter" not in rlmesh_torch.__all__
    assert not hasattr(rlmesh_torch, "TorchAdapter")


def test_api_key_never_appears_in_repr_or_errors() -> None:
    import importlib
    import inspect
    import json

    import pytest
    import rlmesh
    from rlmesh_api_surface.api_surface import CONTRACT_SNAPSHOT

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

    for module_name in json.loads(CONTRACT_SNAPSHOT.read_text(encoding="utf-8")):
        module = importlib.import_module(module_name)
        for export in module.__all__:
            lowered = export.lower()
            for needle in ("token", "auth", "credential"):
                assert needle not in lowered, (module_name, export)
