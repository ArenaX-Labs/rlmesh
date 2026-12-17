from __future__ import annotations

from pathlib import Path
from typing import Any

from rlmesh_api_surface import ApiExport, ApiModule, ApiSurface
from rlmesh_api_surface.capabilities import catalogue, check, public_modules

IDS = {"env.author", "env.errors"}


def surface(**exports: str | None) -> ApiSurface:
    tags = {name: () if c is None else (c,) for name, c in exports.items()}
    return ApiSurface(
        modules=[
            ApiModule(
                name="pkg",
                title="pkg",
                description="",
                stability="Stable",
                status="",
                documentation="",
                exports=[
                    ApiExport(name=name, kind="class", stability="Stable", capability=c)
                    for name, c in tags.items()
                ],
            )
        ],
        native_exports=[],
    )


def metadata(**overrides: Any) -> dict[str, Any]:
    return {
        "module_order": ["pkg"],
        "exports": {},
        "capability_pending": [],
        "capability_pending_max": 3,
        **overrides,
    }


def test_tagged_and_pending_exports_pass_and_are_counted() -> None:
    report = check(
        surface(Env="env.author", Model=None),
        metadata(
            exports={"pkg.Env": {"capability": "env.author"}},
            capability_pending=["pkg.Model"],
        ),
        {"pkg"},
        IDS,
    )
    assert report.errors == []
    assert report.summary() == "capabilities: 1 tagged, 1 pending"


def test_unknown_capability_id_fails() -> None:
    report = check(
        surface(Env="env.nope"),
        metadata(
            exports={
                "pkg.Env": {
                    "capability": "env.nope",
                    "members": {"close": {"capability": "env.gone"}},
                }
            }
        ),
        {"pkg"},
        IDS,
    )
    assert report.errors == [
        "pkg.Env: unknown capability 'env.nope'",
        "pkg.Env.close: unknown capability 'env.gone'",
    ]


def test_each_id_of_a_list_is_checked() -> None:
    report = check(
        surface(Env="env.author"),
        metadata(exports={"pkg.Env": {"capability": ["env.author", "env.nope"]}}),
        {"pkg"},
        IDS,
    )
    assert report.errors == ["pkg.Env: unknown capability 'env.nope'"]


def test_pending_list_may_not_grow_past_its_max() -> None:
    report = check(
        surface(A=None, B=None),
        metadata(capability_pending=["pkg.A", "pkg.B"], capability_pending_max=1),
        {"pkg"},
        IDS,
    )
    assert report.errors == [
        "capability_pending: 2 entries, more than capability_pending_max 1; tag the new exports instead"
    ]


def test_untagged_export_that_is_not_pending_fails() -> None:
    report = check(surface(Model=None), metadata(), {"pkg"}, IDS)
    assert report.errors == [
        "pkg.Model: no capability; tag it in api_metadata.json or add it to capability_pending"
    ]


def test_stale_pending_entries_fail() -> None:
    report = check(
        surface(Env="env.author"),
        metadata(
            exports={"pkg.Env": {"capability": "env.author"}},
            capability_pending=["pkg.Env", "pkg.Removed", "pkg"],
        ),
        {"pkg"},
        IDS,
    )
    assert report.errors == [
        "capability_pending: pkg.Env is tagged; remove it",
        "capability_pending: pkg.Removed is no export",
        "capability_pending: pkg is a module; list its untagged exports by name",
    ]


def test_none_needs_a_reason() -> None:
    def errors(entry: dict[str, Any]) -> list[str]:
        return check(
            surface(Env="none"), metadata(exports={"pkg.Env": entry}), {"pkg"}, IDS
        ).errors

    assert errors({"capability": "none"}) == [
        'pkg.Env: "capability": "none" needs a capability_reason'
    ]
    assert errors({"capability": "none", "capability_reason": "plumbing"}) == []


def test_public_module_missing_from_module_order_fails(tmp_path: Path) -> None:
    package = tmp_path / "pkg"
    (package / "_private").mkdir(parents=True)
    (package / "__init__.py").write_text("__all__ = []\n")
    (package / "listed.py").write_text("__all__: list[str] = []\n")
    (package / "missing.py").write_text("__all__ = ['x']\n")
    (package / "no_all.py").write_text("x = 1\n")
    (package / "_hidden.py").write_text("__all__ = []\n")
    (package / "_private" / "inner.py").write_text("__all__ = []\n")

    modules = public_modules(package)
    report = check(
        surface(),
        metadata(module_order=["pkg", "pkg.listed"]),
        modules,
        IDS,
    )

    assert modules == {"pkg", "pkg.listed", "pkg.missing"}
    assert report.errors == [
        "pkg.missing: public module with __all__ missing from module_order "
        "(or implementation_modules if a listed parent re-exports it)"
    ]


def test_stale_implementation_module_fails() -> None:
    report = check(
        surface(),
        metadata(implementation_modules=["pkg", "pkg.gone"]),
        {"pkg"},
        IDS,
    )
    assert report.errors == [
        "implementation_modules: pkg is not an unlisted public module",
        "implementation_modules: pkg.gone is not an unlisted public module",
    ]


def test_catalogue_reads_capability_tables_of_every_toml(tmp_path: Path) -> None:
    (tmp_path / "env.toml").write_text('[capability."env.author"]\ntitle = "a"\n')
    (tmp_path / "values.toml").write_text('[capability."values.box"]\ntitle = "b"\n')
    (tmp_path / "scopes.toml").write_text('[scope.client]\ntitle = "c"\n')
    assert catalogue(tmp_path) == {"env.author", "values.box"}
