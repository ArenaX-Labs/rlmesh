from __future__ import annotations

import importlib.metadata

import pytest
from rlmesh._peer_info import collect_peer_info


def test_collect_peer_info_normalizes_os_to_rust_vocabulary() -> None:
    import platform

    info = collect_peer_info()
    system = platform.system().strip().lower()
    expected = {"darwin": "macos", "linux": "linux", "windows": "windows"}.get(
        system, system
    )
    assert info["os"] == expected


def test_framework_versions_skip_uninstalled_without_importing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_version = importlib.metadata.version

    def fake_version(name: str) -> str:
        if name == "torch":
            raise importlib.metadata.PackageNotFoundError(name)
        return real_version(name)

    import rlmesh._peer_info as peer_info_mod

    monkeypatch.setattr(peer_info_mod, "_dist_version", fake_version)

    frameworks = collect_peer_info()["framework_versions"]
    assert isinstance(frameworks, dict)
    assert "torch" not in frameworks
    assert "numpy" in frameworks
    assert frameworks["numpy"]


def test_collect_peer_info_says_what_runs() -> None:
    info = collect_peer_info()
    assert info["component"] == "rlmesh-python"
    assert info["language"] == "python"
    assert info["language_version"]
    assert info["arch"]
