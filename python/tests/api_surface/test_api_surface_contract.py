from __future__ import annotations

import functools
import json

from rlmesh_api_surface import (
    api_surface_contract_json,
    collect_python_api_surface,
    docs_api_surface_payload,
)
from rlmesh_api_surface.api_surface import CONTRACT_SNAPSHOT

# One collection reads every module and takes tens of seconds.
python_surface = functools.cache(collect_python_api_surface)


def test_api_surface_contract() -> None:
    expected = json.loads(CONTRACT_SNAPSHOT.read_text(encoding="utf-8"))

    surface = python_surface()

    assert surface.to_contract() == expected


def test_stable_public_api_has_documentation() -> None:
    surface = python_surface()

    assert surface.missing_stable_documentation() == []


def test_bridge_and_deferred_parameter_labels() -> None:
    objects = python_surface().to_contract()["rlmesh"]["objects"]
    assert objects["sanitize_metadata"]["stability"] == "Bridge"
    assert objects["params"]["stability"] == "Experimental"
    for name in ("Model", "EnvFactory"):
        assert objects[name]["members"]["params"]["stability"] == "Experimental"


def test_adapter_function_and_plumbing_labels() -> None:
    objects = python_surface().to_contract()["rlmesh.adapters"]["objects"]
    assert objects["tag"]["kind"] == "function"
    assert "validate: bool = True" in objects["tag"]["signature"]
    assert "signature" not in objects["Adapter"]
    members = objects["Adapter"]["members"]
    assert members["__init__"]["stability"] == "Internal"
    assert members["serve_route"]["stability"] == "Internal"
    assert members["transform_obs_value"]["stability"] == "Bridge"
    assert members["transform_action_value"]["stability"] == "Bridge"


def test_recording_types_are_stable_with_internal_helpers() -> None:
    contract = python_surface().to_contract()
    assert contract["rlmesh"]["objects"]["FrameSources"]["stability"] == "Stable"
    objects = contract["rlmesh.recorder"]["objects"]
    for name in ("SCHEMA", "MediaRef", "EpisodeRecord", "WorkloadRecord", "Recorder"):
        assert objects[name]["stability"] == "Stable"
    assert objects["ResultSet"]["stability"] == "Internal"
    assert objects["EpisodeRecord"]["members"]["from_result"]["stability"] == "Internal"


def test_members_name_a_capability_only_where_it_differs() -> None:
    contract = python_surface().to_contract()
    server = contract["rlmesh"]["objects"]["EnvServer"]
    assert server["capability"] == ["env.serve.background"]
    assert server["members"]["serve"]["capability"] == ["env.serve.foreground"]
    assert "capability" not in server["members"]["start"]
    factory = contract["rlmesh.numpy"]["objects"]["EnvFactory"]
    assert factory["capability"] == ["env.factory"]
    assert factory["members"]["tags_for"]["capability"] == ["env.factory.variants"]
    assert "capability" not in factory["members"]["make"]


def test_a_reexport_takes_the_tag_of_the_object_it_names() -> None:
    contract = python_surface().to_contract()
    assert contract["rlmesh.spaces"]["objects"]["SpaceSpec"]["capability"] == [
        "values.space_specs"
    ]
    assert contract["rlmesh.specs"]["objects"]["SpaceSpec"]["capability"] == [
        "values.space_specs"
    ]


def test_conformance_exemptions_stay_out_of_the_snapshot() -> None:
    surface = python_surface()
    assert "conformance_exempt" not in api_surface_contract_json(surface)
    docs = docs_api_surface_payload(surface, package_version="0", metadata={})
    assert "conformance_exempt" not in json.dumps(docs)
    assert "conformance_exempt" not in CONTRACT_SNAPSHOT.read_text(encoding="utf-8")
