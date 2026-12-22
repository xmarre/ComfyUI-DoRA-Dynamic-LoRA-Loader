import asyncio
import importlib
import json
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("DORA_REPO_ROOT", Path(__file__).resolve().parents[1])).resolve()


@pytest.fixture(scope="module")
def modules():
    name = "dora_group_preset_testpkg"
    package = types.ModuleType(name)
    package.__path__ = [str(ROOT)]
    sys.modules[name] = package
    yield types.SimpleNamespace(**{key: importlib.import_module(f"{name}.{module}") for key, module in (
        ("presets", "state_manager_group_presets"), ("api", "state_manager_api"),
        ("store", "state_manager_store"), ("semantic", "state_manager_semantic_document"),
        ("bridge", "state_manager_prompt_bridge"))})


def fragment(text, **mark):
    return {"text": text, "marks": [{"from": 0, "to": len(text.encode("utf-16-le")) // 2, "mode": "selected", **mark}]}


def test_presets_round_trip_and_reject_stale_edits(modules, tmp_path):
    path = tmp_path / "user" / "group-presets.json"
    store = modules.presets.GroupPresetStore(str(path))
    assert store.snapshot() == {"version": 1, "revision": 0, "presets": []}
    assert not path.exists()
    dark = store.create("camera", "  Dark 👩‍🚀 ", [fragment("low-key 😀, EI 3200")])["preset_id"]
    result = store.create("camera", "Bright", [fragment("high-key")])
    assert [(p["name"], p["revision"]) for p in result["presets"]] == [("Dark 👩‍🚀", 1), ("Bright", 1)]
    assert modules.presets.GroupPresetStore(str(path)).snapshot()["presets"] == result["presets"]
    store.create("lighting", "Bright", [fragment("sun")])
    with pytest.raises(ValueError, match="already has"):
        store.create("camera", "bright", [fragment("x")])
    with pytest.raises(ValueError, match="already has"):
        store.update(dark, 1, {"name": "Bright"})
    updated = store.update(dark, 1, {"fragments": [fragment("new")]})["presets"][0]
    assert (updated["revision"], updated["name"], updated["fragments"][0]["text"]) == (2, "Dark 👩‍🚀", "new")
    with pytest.raises(modules.presets.GroupPresetConflict):
        store.update(dark, 1, {"name": "Stale"})
    with pytest.raises(modules.presets.GroupPresetConflict):
        store.delete(dark, 1)
    assert [p["name"] for p in store.delete(dark, 2)["presets"]] == ["Bright", "Bright"]
    with pytest.raises(modules.store.StatePresetNotFound):
        store.update(dark, 2, {"name": "Gone"})
    assert [p.name for p in path.parent.iterdir()] == [path.name]


@pytest.mark.parametrize("group,name,fragments", [
    ("two words", "n", [fragment("x")]), ("g", " ", [fragment("x")]), ("g", "a\nb", [fragment("x")]),
    ("g", "\ud800", [fragment("x")]), ("g", "n", []), ("g", "n", None), ("g", "n", [fragment("  ")]),
    ("g", "n", [fragment("a\r\nb")]), ("g", "n", [{"text": "x", "marks": []}]),
    ("g", "n", [fragment("x", group="other")]), ("g", "n", [fragment("x", mode="none")]),
    ("g", "n", [fragment("x", to=2)]), ("g", "n", [fragment("😀", to=1)]), ("g", "n", [fragment("x", to=None)]),
    ("g", "n", [{"text": "\ud800", "marks": [{"from": 0, "to": 1, "mode": "selected"}]}]),
])
def test_invalid_presets_never_reach_the_file(modules, tmp_path, group, name, fragments):
    path = tmp_path / "group-presets.json"
    with pytest.raises(ValueError):
        modules.presets.GroupPresetStore(str(path)).create(group, name, fragments)
    assert not path.exists()


@pytest.mark.parametrize("content", ["{", "[]", '{"version":2,"revision":1,"presets":[]}',
                                     '{"version":true,"revision":1,"presets":[]}',
                                     '{"version":1,"revision":true,"presets":[]}',
                                     '{"version":1,"revision":-1,"presets":[]}',
                                     '{"version":1,"revision":1.5,"presets":[]}',
                                     '{"version":1,"revision":1,"presets":[{"id":"x"}]}'])
def test_unreadable_preset_file_is_preserved(modules, tmp_path, content):
    path = tmp_path / "group-presets.json"
    path.write_text(content)
    store = modules.presets.GroupPresetStore(str(path))
    for action in (store.snapshot, lambda: store.create("g", "n", [fragment("x")])):
        with pytest.raises(modules.store.InvalidStateLibrary, match="left unchanged"):
            action()
    assert path.read_text() == content


def test_preset_routes_use_the_request_user_and_report_conflicts(modules, tmp_path, monkeypatch):
    handlers = {}

    class Routes:
        def __getattr__(self, method):
            return lambda path: lambda fn: handlers.setdefault((method.upper(), path), fn)

    server = types.SimpleNamespace(instance=types.SimpleNamespace(
        routes=Routes(), user_manager=types.SimpleNamespace(get_request_user_id=lambda request: request.user)))
    web = types.SimpleNamespace(json_response=lambda data, status=200: (status, json.loads(json.dumps(data))))
    folders = types.SimpleNamespace(get_user_directory=lambda: str(tmp_path))
    monkeypatch.setattr(modules.api, "_ROUTES_REGISTERED", False)
    modules.api.register_routes(folders, server, web, lambda x: x, lambda: {})

    def call(method, payload=None, preset_id=None, user="alice"):
        async def body():
            return payload
        base = "/dora_dynamic_lora/group-presets"
        request = types.SimpleNamespace(method=method, user=user, json=body, match_info={"preset_id": preset_id})
        return asyncio.run(handlers[method, base + ("/{preset_id}" if preset_id else "")](request))

    status, created = call("POST", {"group": "camera", "name": "Dark", "fragments": [fragment("dark")]})
    assert status == 200
    assert call("GET") == (200, {key: created[key] for key in ("version", "revision", "presets")})
    assert call("GET", user="bob")[1]["presets"] == []
    preset_id = created["preset_id"]
    assert call("PUT", {"name": "Night", "expected_revision": 1}, preset_id)[1]["presets"][0]["name"] == "Night"
    status, error = call("DELETE", {"expected_revision": 1}, preset_id)
    assert (status, error["code"]) == (409, "preset_conflict")
    assert call("DELETE", {"expected_revision": 2}, preset_id)[1]["presets"] == []
    assert call("DELETE", {"expected_revision": 2}, preset_id)[0] == 404
    assert call("POST", [])[0] == 400


def document(**extra):
    return {"version": 1, "id": "d", "encoder": {}, "options": {}, "groups": [
        {"id": name, "name": name, "color": "#112233", "enabled": True, "overrides": {}} for name in ("camera", "light")],
        "anchors": [{"id": "a", "group": "light", "mode": "selected", "from": 0, "to": 3}], **extra}


def test_vacant_positions_are_opaque_to_execution(modules):
    slot = {"group": "camera", "from": 3, "before": ", ", "after": "", "prev": "n", "next": ""}
    plain = modules.bridge._semantic_projections("sun", document(), {})
    linked = document(slots=[slot, {**slot, "from": 99, "within": ["a"]}])
    linked["groups"][0]["preset"] = "preset-id"
    assert modules.bridge._semantic_projections("sun", linked, {}) == plain
    for bad in ({**slot, "group": "x"}, {**slot, "from": -1}, {**slot, "from": True}, {**slot, "next": None},
                {**slot, "within": [1]}, {**slot, "across": "a"}, "slot"):
        assert modules.bridge._semantic_projections("sun", document(slots=[bad]), {}) == plain
    assert modules.bridge._semantic_projections("sun", document(slots={}, slots_text=1), {}) == plain


@pytest.mark.parametrize("managed", [True, False])
def test_freeze_ignores_deleted_slot_but_validates_targets(modules, managed):
    doc = document(slots=[{"group": "removed", "from": 9}], slots_text="stale")
    box = dict(text="sun", role="positive", slot="default", semantic_document=doc)
    owners = {"2": dict(role="positive", slot="default", snapshot=dict(payload={"text_boxes": [box]}))}

    def freeze():
        inputs = dict(text="sun", semantic_snapshot=json.dumps({"document": doc}))
        if managed:
            inputs["state_control"] = ["1", 7]
            inputs.pop("semantic_snapshot")
        output = dict(semantic_selection=["2", 1], semantic_policy=["2", 2])
        graph = {"2": dict(class_type="State Manager Text Box", inputs=inputs),
                 "3": dict(class_type="Encoder", inputs=output)}
        modules.bridge._freeze_semantic_inputs(graph, owners if managed else {})
        return output["semantic_selection"], output["semantic_policy"]

    assert freeze() == modules.bridge._semantic_projections("sun", document(), {})
    doc["anchors"][0]["group"] = "removed"
    with pytest.raises(ValueError, match="unknown group"):
        freeze()


def test_failed_preset_replace_preserves_file(modules, tmp_path, monkeypatch):
    path = tmp_path / "presets.json"
    store = modules.presets.GroupPresetStore(str(path))
    pid = store.create("camera", "Dark", [fragment("dark")])["preset_id"]
    before = path.read_bytes()

    def fail(*args):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        store.update(pid, 1, {"name": "Night"})
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("names,expected", [("camera, light", "light"), ("light", "light"), ("", ""), ("camera", "camera")])
def test_emptied_groups_leave_the_counterfactual_selection(modules, names, expected):
    doc = document(encoder={"counterfactual": "remove", "counterfactual_groups": names})
    selection, policy = map(json.loads, modules.bridge._semantic_projections("sun", doc, {}))
    assert selection["options"]["counterfactual_groups"] == expected
    assert policy["selection"] == selection
    assert doc["encoder"]["counterfactual_groups"] == names
