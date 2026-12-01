import asyncio
import copy
import importlib
import inspect
import json
import os
import pathlib
import sys
import time
import uuid

import pytest


LOADER = "102"
MANAGER = "249"
TEXT_BOX = "250"
MODEL_SOURCE = "10"
SOURCE_KEY = "__dsm_loader_state_source_v1"


class _ModelSource:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"ckpt_name": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("MODEL", "CLIP")
    FUNCTION = "load"
    CATEGORY = "testing"

    def load(self, ckpt_name):
        raise AssertionError("cache-key tests never execute nodes")


def _row(name, strength_model=1.0, strength_clip=None, enabled=True):
    return {
        "enabled": enabled,
        "name": name,
        "strength_model": strength_model,
        "strength_clip": strength_model if strength_clip is None else strength_clip,
    }


def _character(text="a portrait", rows=None, loader_globals=None, extra_stacks=()):
    rows = [_row("character.safetensors", 0.8, 0.6)] if rows is None else rows
    return {
        "id": str(uuid.uuid4()),
        "name": "Character",
        "thumbnail": {},
        "loader_stacks": [
            {
                "slot": "default",
                "label": "Default loader",
                "loras": rows,
                "loader_globals": {"auto_strength_enabled": True} if loader_globals is None else loader_globals,
            },
            *extra_stacks,
        ],
        "loras": [],
        "loader_globals": {},
        "prompts": [{
            "id": str(uuid.uuid4()),
            "name": "Prompt",
            "positive": text,
            "negative": "",
            "text_boxes": [
                {"role": "positive", "slot": "default", "label": "Positive", "text": text},
                {"role": "negative", "slot": "default", "label": "Negative", "text": ""},
            ],
            "settings": {"seed": 42},
            "reference_image": {},
            "fileimage_prefix": "",
        }],
    }


@pytest.fixture
def bridge(dora_modules):
    return importlib.import_module("dora_loader_testpkg.state_manager_prompt_bridge")


@pytest.fixture
def configured_nodes(dora_modules, tmp_path, monkeypatch):
    nodes, _ = dora_modules
    store_module = importlib.import_module("dora_loader_testpkg.state_manager_store")
    store_module.reset_state_manager_store_for_tests()
    monkeypatch.setattr(nodes.folder_paths, "get_user_directory", lambda: str(tmp_path))
    lora_dir = tmp_path / "loras"
    lora_dir.mkdir()
    for name in ("character.safetensors", "style.safetensors", "detail.safetensors"):
        (lora_dir / name).write_bytes(b"adapter " + name.encode())
    monkeypatch.setattr(
        nodes.folder_paths,
        "get_full_path",
        lambda category, name: str(lora_dir / name) if (lora_dir / name).is_file() else None,
    )
    yield nodes
    store_module.reset_state_manager_store_for_tests()


@pytest.fixture
def comfy_signature(dora_modules, monkeypatch):
    """ComfyUI's own execution-cache signature for one node of a queued prompt."""
    # Other tests put this repository's own nodes.py on sys.path or leave a stub
    # "nodes" module behind; import ComfyUI's nodes.py from the checkout in use.
    comfy_root = pathlib.Path(importlib.import_module("comfy").__path__[0]).resolve().parent
    loaded = sys.modules.get("nodes")
    if pathlib.Path(getattr(loaded, "__file__", None) or "").resolve() != comfy_root / "nodes.py":
        monkeypatch.delitem(sys.modules, "nodes", raising=False)
        monkeypatch.syspath_prepend(str(comfy_root))
    comfy_nodes = importlib.import_module("nodes")
    caching = pytest.importorskip("comfy_execution.caching")
    graph = pytest.importorskip("comfy_execution.graph")
    execution = pytest.importorskip("execution")
    monkeypatch.setattr(caching, "nodes", comfy_nodes)
    monkeypatch.setattr(execution, "nodes", comfy_nodes)
    _, runtime = dora_modules
    nodes_module = importlib.import_module("dora_loader_testpkg.nodes")
    for class_type, class_def in {
        "DoRA Power LoRA Loader": runtime.RuntimeBypassDoraPowerLoraLoader,
        "State Manager": nodes_module.StateManager,
        "State Manager Text Box": nodes_module.StateManagerTextBox,
        "TestModelSource": _ModelSource,
    }.items():
        monkeypatch.setitem(comfy_nodes.NODE_CLASS_MAPPINGS, class_type, class_def)

    async def _resolve(value):
        return await value if inspect.isawaitable(value) else value

    async def _signature(prompt, node_id):
        prompt = copy.deepcopy(prompt)
        dynprompt = graph.DynamicPrompt(prompt)
        is_changed = execution.IsChangedCache("test", dynprompt, None)
        keys = caching.CacheKeySetInputSignature(dynprompt, list(prompt.keys()), is_changed)
        await _resolve(keys.add_keys(list(prompt.keys())))
        return keys.get_data_key(node_id)

    return lambda prompt, node_id: asyncio.run(_signature(prompt, node_id))


def _queued_prompt(nodes, character, *, loader_inputs=None):
    loader = {
        "model": [MODEL_SOURCE, 0],
        "clip": [MODEL_SOURCE, 1],
        "state_control": [MANAGER, 7],
        "state_slot": "default",
        "auto_strength_enabled": False,
    }
    loader.update(loader_inputs or {})
    loader = {key: value for key, value in loader.items() if value is not None}
    return {
        "prompt": {
            MODEL_SOURCE: {"class_type": "TestModelSource", "inputs": {"ckpt_name": "base.safetensors"}},
            MANAGER: {
                "class_type": "State Manager",
                "inputs": {
                    "state_json": json.dumps(nodes._state_manager_default_binding()),
                    "ui_state_json": "",
                    "selected_character_id": character["id"],
                    "selected_prompt_id": character["prompts"][0]["id"],
                },
            },
            TEXT_BOX: {
                "class_type": "State Manager Text Box",
                "inputs": {"role": "positive", "text": "", "state_slot": "default", "state_control": [MANAGER, 7]},
            },
            LOADER: {"class_type": "DoRA Power LoRA Loader", "inputs": loader},
        }
    }


def _bridge(bridge, nodes, payload, **overrides):
    kwargs = {
        "resolve_payload": nodes._resolve_dora_state_payload,
        "resolve_snapshot": nodes._resolve_dora_state_payload_snapshot,
        "library_user_from_ui_state": nodes._queued_library_user_from_ui_state,
        "text_for_box": nodes._state_payload_text_for_box,
        "loader_state_inputs": nodes._queued_loader_state_inputs,
    }
    kwargs.update(overrides)
    bridge.materialize_state_manager_impact_prompts(payload, **kwargs)
    return payload


def _store(nodes):
    return nodes._get_state_manager_store()


def _replace_character(nodes, character):
    store = _store(nodes)
    store.replace([character], store.revision())


def _queue(bridge, nodes, character, **prompt_kwargs):
    return _bridge(bridge, nodes, _queued_prompt(nodes, character, **prompt_kwargs))["prompt"]


def test_prompt_edit_keeps_loader_signature_and_updates_text(configured_nodes, bridge, comfy_signature):
    nodes = configured_nodes
    character = _character("a portrait")
    _replace_character(nodes, character)
    first = _queue(bridge, nodes, character)

    store = _store(nodes)
    store.update_prompt_text_box(
        character["id"], character["prompts"][0]["id"], "positive", "default",
        "a portrait, golden hour", store.revision(),
    )
    edited = _queue(bridge, nodes, character)

    assert edited[TEXT_BOX]["inputs"]["text"] == "a portrait, golden hour"
    assert comfy_signature(first, TEXT_BOX) != comfy_signature(edited, TEXT_BOX)
    assert comfy_signature(first, MANAGER) != comfy_signature(edited, MANAGER)
    assert comfy_signature(first, LOADER) == comfy_signature(edited, LOADER)


def test_unchanged_repeated_queues_keep_loader_signature(configured_nodes, bridge, comfy_signature):
    nodes = configured_nodes
    character = _character("a __wildcard__ portrait")
    _replace_character(nodes, character)
    keys = {comfy_signature(_queue(bridge, nodes, character), LOADER) for _ in range(3)}
    assert len(keys) == 1


def _effective(nodes, runtime, monkeypatch, queued):
    """What the loader does with the State Manager's actual runtime outputs.

    Bridged loader inputs name the manager output they replaced; substitute that
    output so the comparison uses the loader's own input precedence.
    """
    outputs = nodes.StateManager().resolve_state(**queued[MANAGER]["inputs"])
    kwargs = {}
    for name, value in queued[LOADER]["inputs"].items():
        if name in {"model", "clip"}:
            continue
        source = value.get(SOURCE_KEY) if isinstance(value, dict) else None
        if source is not None:
            value = outputs[source["output"]]
        elif isinstance(value, list):
            value = outputs[value[1]]
        kwargs[name] = value
    return _run_loader_and_record(nodes, runtime, monkeypatch, kwargs)


WIRINGS = {
    "control-link": {},
    "state-link": {"state_control": None, "dora_state": [MANAGER, 0]},
    "both-links": {"dora_state": [MANAGER, 0]},
    "control-link-and-state-literal": {
        "dora_state": {"kind": "dora_state_manager_state", "loader_stacks": [{"slot": "default", "loras": [_row("detail.safetensors", 0.2)]}]},
    },
    "frontend-override-and-state-link": {
        "dora_state": [MANAGER, 0],
        "state_control": {
            "version": 2,
            "kind": "state_manager_control",
            "loader_override": True,
            "state": {"kind": "dora_state_manager_state", "loader_stacks": [{"slot": "default", "loras": [_row("style.safetensors", 0.3)]}]},
        },
    },
}


def _set_default_rows(rows):
    def apply(character):
        character["loader_stacks"][0]["loras"] = rows
    return apply


def _set_default_globals(loader_globals):
    def apply(character):
        character["loader_stacks"][0]["loader_globals"] = loader_globals
    return apply


def _edit_text(character):
    character["prompts"][0]["text_boxes"][0]["text"] = "a different prompt"


def _edit_other_slot(character):
    character["loader_stacks"][1]["loras"] = [_row("style.safetensors", 0.9)]


def _relabel(character):
    character["loader_stacks"][0]["label"] = "Renamed label"


LIBRARY_MUTATIONS = {
    "prompt-text": _edit_text,
    "other-slot": _edit_other_slot,
    "label": _relabel,
    "model-strength": _set_default_rows([_row("character.safetensors", 0.9, 0.6)]),
    "clip-strength": _set_default_rows([_row("character.safetensors", 0.8, 0.0)]),
    "zero-strength": _set_default_rows([_row("character.safetensors", 0.0, 0.0)]),
    "disabled": _set_default_rows([_row("character.safetensors", 0.8, 0.6, enabled=False)]),
    "emptied": _set_default_rows([]),
    "replaced": _set_default_rows([_row("style.safetensors", 0.8, 0.6)]),
    "duplicated": _set_default_rows([_row("character.safetensors", 0.8, 0.6), _row("character.safetensors", 0.8, 0.6)]),
    "reordered": _set_default_rows([_row("style.safetensors", 0.5), _row("character.safetensors", 0.8, 0.6)]),
    "auto-strength-off": _set_default_globals({"auto_strength_enabled": False}),
    "auto-strength-ceiling": _set_default_globals({"auto_strength_enabled": True, "auto_strength_ratio_ceiling": 2.0}),
    "stack-off": _set_default_globals({"auto_strength_enabled": True, "stack_enabled": False}),
}


def _base_character():
    return _character(extra_stacks=[{"slot": "detail", "label": "Detail", "loras": [_row("detail.safetensors", 0.3)], "loader_globals": {}}])


@pytest.mark.parametrize("mutation", LIBRARY_MUTATIONS)
@pytest.mark.parametrize("wiring", WIRINGS)
def test_library_changes_change_loader_signature_exactly_when_loader_behavior_changes(
    configured_nodes, dora_modules, bridge, comfy_signature, monkeypatch, wiring, mutation,
):
    nodes = configured_nodes
    _, runtime = dora_modules
    loader_inputs = dict(WIRINGS[wiring], lora_1={"on": True, "lora": "character.safetensors", "strength": 0.4, "strengthTwo": 0.4})
    character = _base_character()
    _replace_character(nodes, character)
    before = _queue(bridge, nodes, character, loader_inputs=loader_inputs)

    changed = copy.deepcopy(character)
    LIBRARY_MUTATIONS[mutation](changed)
    _replace_character(nodes, changed)
    after = _queue(bridge, nodes, changed, loader_inputs=loader_inputs)

    behavior_changed = _effective(nodes, runtime, monkeypatch, before) != _effective(nodes, runtime, monkeypatch, after)
    signature_changed = comfy_signature(before, LOADER) != comfy_signature(after, LOADER)
    assert signature_changed == behavior_changed
    if mutation in {"prompt-text", "other-slot", "label"}:
        assert not signature_changed
    if wiring == "state-link" and mutation not in {"prompt-text", "other-slot", "label"}:
        assert behavior_changed


@pytest.mark.parametrize("wiring", WIRINGS)
def test_local_loader_changes_still_change_loader_signature(
    configured_nodes, dora_modules, bridge, comfy_signature, monkeypatch, wiring,
):
    nodes = configured_nodes
    _, runtime = dora_modules
    character = _base_character()
    _replace_character(nodes, character)
    rows = {"on": True, "lora": "character.safetensors", "strength": 0.4, "strengthTwo": 0.4}
    before = _queue(bridge, nodes, character, loader_inputs=dict(WIRINGS[wiring], lora_1=rows))
    after = _queue(bridge, nodes, character, loader_inputs=dict(WIRINGS[wiring], lora_1=dict(rows, strength=0.7)))
    if _effective(nodes, runtime, monkeypatch, before) != _effective(nodes, runtime, monkeypatch, after):
        assert comfy_signature(before, LOADER) != comfy_signature(after, LOADER)


@pytest.mark.parametrize("wiring", WIRINGS)
def test_prompt_wildcard_selection_keeps_loader_signature(
    configured_nodes, dora_modules, bridge, comfy_signature, monkeypatch, wiring,
):
    nodes = configured_nodes
    _, runtime = dora_modules
    character = _base_character()
    second_prompt = copy.deepcopy(character["prompts"][0])
    second_prompt["id"] = str(uuid.uuid4())
    second_prompt["text_boxes"][0]["text"] = "another prompt of the same character"
    character["prompts"].append(second_prompt)
    _replace_character(nodes, character)

    first = _queue(bridge, nodes, character, loader_inputs=WIRINGS[wiring])
    picked = _queued_prompt(nodes, character, loader_inputs=WIRINGS[wiring])
    picked["prompt"][MANAGER]["inputs"]["selected_prompt_id"] = second_prompt["id"]
    picked = _bridge(bridge, nodes, picked)["prompt"]

    assert picked[TEXT_BOX]["inputs"]["text"] == "another prompt of the same character"
    assert _effective(nodes, runtime, monkeypatch, first) == _effective(nodes, runtime, monkeypatch, picked)
    assert comfy_signature(first, LOADER) == comfy_signature(picked, LOADER)


def test_replacing_adapter_file_under_same_name_changes_loader_signature(
    configured_nodes, bridge, comfy_signature,
):
    nodes = configured_nodes
    character = _character()
    _replace_character(nodes, character)
    wiring = WIRINGS["state-link"]
    before = comfy_signature(_queue(bridge, nodes, character, loader_inputs=wiring), LOADER)

    path = nodes.folder_paths.get_full_path("loras", "character.safetensors")
    with open(path, "wb") as handle:
        handle.write(b"retrained adapter with different contents")
    assert comfy_signature(_queue(bridge, nodes, character, loader_inputs=wiring), LOADER) != before


def test_upstream_model_change_still_invalidates_loader(configured_nodes, bridge, comfy_signature):
    nodes = configured_nodes
    character = _character()
    _replace_character(nodes, character)
    queued = _queue(bridge, nodes, character)
    other_model = copy.deepcopy(queued)
    other_model[MODEL_SOURCE]["inputs"]["ckpt_name"] = "other.safetensors"
    assert comfy_signature(queued, LOADER) != comfy_signature(other_model, LOADER)


def test_alternating_configurations_reuse_their_own_signatures(configured_nodes, bridge, comfy_signature):
    nodes = configured_nodes
    wiring = WIRINGS["state-link"]
    config_a = _character("prompt a", rows=[_row("character.safetensors", 0.8)])
    _replace_character(nodes, config_a)
    key_a = comfy_signature(_queue(bridge, nodes, config_a, loader_inputs=wiring), LOADER)

    config_b = copy.deepcopy(config_a)
    config_b["loader_stacks"][0]["loras"] = [_row("style.safetensors", 0.4)]
    config_b["prompts"][0]["text_boxes"][0]["text"] = "prompt b"
    _replace_character(nodes, config_b)
    key_b = comfy_signature(_queue(bridge, nodes, config_b, loader_inputs=wiring), LOADER)

    config_a_again = copy.deepcopy(config_a)
    config_a_again["prompts"][0]["text_boxes"][0]["text"] = "prompt a, edited"
    _replace_character(nodes, config_a_again)
    key_a_again = comfy_signature(_queue(bridge, nodes, config_a_again, loader_inputs=wiring), LOADER)

    assert key_a != key_b
    assert key_a == key_a_again


def test_loaders_on_different_slots_and_managers_stay_independent(
    configured_nodes, dora_modules, bridge, comfy_signature, monkeypatch,
):
    nodes = configured_nodes
    _, runtime = dora_modules
    detail_stack = {"slot": "detail", "label": "Detail", "loras": [_row("detail.safetensors", 0.3)], "loader_globals": {}}
    first = _character("first", extra_stacks=[detail_stack])
    second = _character("second", rows=[_row("style.safetensors", 0.5)])
    store = _store(nodes)
    store.replace([first, second], store.revision())

    def queue(first_character):
        payload = _queued_prompt(nodes, first_character, loader_inputs=WIRINGS["state-link"])
        prompt = payload["prompt"]
        prompt["103"] = {"class_type": "DoRA Power LoRA Loader", "inputs": dict(prompt[LOADER]["inputs"], state_slot="detail")}
        prompt["349"] = copy.deepcopy(prompt[MANAGER])
        prompt["349"]["inputs"]["selected_character_id"] = second["id"]
        prompt["349"]["inputs"]["selected_prompt_id"] = second["prompts"][0]["id"]
        prompt["104"] = {"class_type": "DoRA Power LoRA Loader", "inputs": dict(prompt[LOADER]["inputs"], dora_state=["349", 0])}
        return _bridge(bridge, nodes, payload)["prompt"]

    def rows(prompt, node_id):
        state = nodes._normalize_runtime_dora_state_payload(prompt[node_id]["inputs"]["dora_state"])
        return [entry["lora"] for entry in nodes._parse_dora_state_lora_entries(state, prompt[node_id]["inputs"]["state_slot"])]

    prompt = queue(first)
    assert rows(prompt, LOADER) == ["character.safetensors"]
    assert rows(prompt, "103") == ["detail.safetensors"]
    assert rows(prompt, "104") == ["style.safetensors"]
    keys = {node_id: comfy_signature(prompt, node_id) for node_id in (LOADER, "103", "104")}
    assert len(set(keys.values())) == 3

    edited = copy.deepcopy(first)
    edited["loader_stacks"][1]["loras"] = [_row("detail.safetensors", 0.6)]
    store.replace([edited, second], store.revision())
    prompt = queue(edited)
    assert comfy_signature(prompt, LOADER) == keys[LOADER]
    assert comfy_signature(prompt, "104") == keys["104"]
    assert comfy_signature(prompt, "103") != keys["103"]


def _run_loader_and_record(nodes, runtime, monkeypatch, loader_kwargs):
    calls = []
    decompose_cfg = []

    class _Fake:
        def __init__(self):
            self.model = self
            self.cond_stage_model = self
            self.load_device = "cpu"

        def clone(self):
            return _Fake()

        def state_dict(self):
            return {}

    def record_load_one(self, model, clip, **kwargs):
        calls.append({
            key: value
            for key, value in kwargs.items()
            if key not in {
                "model_state_dict", "model_sd_keys", "model_sd_list",
                "clip_state_dict", "clip_sd_keys", "clip_sd_list",
            }
        })
        return model, clip, None

    monkeypatch.setattr(nodes.DoraPowerLoraLoader, "_load_one", record_load_one)
    monkeypatch.setattr(nodes, "_set_dora_decomp_cfg", lambda **kwargs: decompose_cfg.append(kwargs))
    output = runtime.RuntimeBypassDoraPowerLoraLoader().load_loras(_Fake(), _Fake(), **copy.deepcopy(loader_kwargs))
    return calls, decompose_cfg, output["result"][2:]


@pytest.mark.parametrize("slot", ["default", "detail", "missing"])
@pytest.mark.parametrize("input_name, output_index", [("state_control", 7), ("dora_state", 0)])
def test_loader_only_state_matches_state_manager_runtime_output(
    configured_nodes, dora_modules, bridge, monkeypatch, slot, input_name, output_index,
):
    nodes = configured_nodes
    _, runtime = dora_modules
    detail_stack = {
        "slot": "detail",
        "label": "Detail",
        "loras": [_row("detail.safetensors", 0.3, 0.1), _row("style.safetensors", -0.2, 0.0)],
        "loader_globals": {"dora_slice_fix": False, "broadcast_scale": 0.5},
    }
    character = _character(
        rows=[_row("character.safetensors", 0.8, 0.6), _row("style.safetensors", 0.0), _row("None", 1.0)],
        loader_globals={"auto_strength_enabled": True, "auto_strength_ratio_floor": 0.4, "verbose": False},
        extra_stacks=[detail_stack],
    )
    _replace_character(nodes, character)
    loader_inputs = {
        "state_slot": slot,
        "lora_1": {"on": True, "lora": "style.safetensors", "strength": 0.25, "strengthTwo": 0.25},
    }
    if input_name == "dora_state":
        loader_inputs["state_control"] = None
        loader_inputs["dora_state"] = [MANAGER, 0]
    queued = _queue(bridge, nodes, character, loader_inputs=loader_inputs)
    assert not isinstance(queued[LOADER]["inputs"][input_name], list)

    manager_inputs = queued[MANAGER]["inputs"]
    manager_output = nodes.StateManager().resolve_state(**manager_inputs)[output_index]
    linked_kwargs = {
        key: value for key, value in queued[LOADER]["inputs"].items() if key not in {"model", "clip"}
    }
    linked_kwargs[input_name] = manager_output
    bridged_kwargs = {
        key: value for key, value in queued[LOADER]["inputs"].items() if key not in {"model", "clip"}
    }

    linked = _run_loader_and_record(nodes, runtime, monkeypatch, linked_kwargs)
    bridged = _run_loader_and_record(nodes, runtime, monkeypatch, bridged_kwargs)
    assert linked[0]
    assert linked == bridged


def test_loader_state_carries_only_the_loader_slot(configured_nodes, bridge):
    nodes = configured_nodes
    character = _base_character()
    character["prompts"][0]["text_boxes"][0]["text"] = "secret prompt text"
    _replace_character(nodes, character)
    queued = _queue(bridge, nodes, character, loader_inputs=WIRINGS["state-link"])
    state = queued[LOADER]["inputs"]["dora_state"]
    assert state[SOURCE_KEY] == {"node": MANAGER, "output": 0}
    assert [stack["slot"] for stack in state["loader_stacks"]] == ["default"]
    assert "secret prompt text" not in json.dumps(state)
    assert "detail.safetensors" not in json.dumps(state)


@pytest.mark.parametrize(
    "stacks, slot, expected",
    [
        pytest.param(None, "default", ["character.safetensors"], id="present"),
        pytest.param([{"slot": "main", "loras": [_row("character.safetensors", 0.8)]}], "default", ["style.safetensors"], id="renamed-away"),
        pytest.param([{"slot": "detail", "loras": [_row("detail.safetensors", 0.3)]}], "default", ["style.safetensors"], id="removed"),
        pytest.param([{"slot": "default", "loras": []}], "default", [], id="deliberately-empty"),
        pytest.param([{"slot": "default", "loras": [_row("character.safetensors", 0.8)]}], "missing", ["style.safetensors"], id="missing-slot"),
    ],
)
def test_slot_resolution_matches_state_manager_output(
    configured_nodes, dora_modules, bridge, monkeypatch, stacks, slot, expected,
):
    nodes = configured_nodes
    _, runtime = dora_modules
    character = _character()
    if stacks is not None:
        character["loader_stacks"] = stacks
    _replace_character(nodes, character)
    loader_inputs = dict(
        WIRINGS["state-link"],
        state_slot=slot,
        lora_1={"on": True, "lora": "style.safetensors", "strength": 0.25, "strengthTwo": 0.25},
        broadcast_scale=0.75,
    )
    queued = _queue(bridge, nodes, character, loader_inputs=loader_inputs)
    calls, _, _ = _effective(nodes, runtime, monkeypatch, queued)
    assert [call["lora_name"] for call in calls] == expected

    linked = _queued_prompt(nodes, character, loader_inputs=loader_inputs)
    linked = _bridge(bridge, nodes, linked, loader_state_inputs=None)["prompt"]
    assert linked[LOADER]["inputs"]["dora_state"] == [MANAGER, 0]
    assert _effective(nodes, runtime, monkeypatch, queued) == _effective(nodes, runtime, monkeypatch, linked)


def test_legacy_character_stack_and_globals_match_state_manager_output(
    configured_nodes, dora_modules, bridge, monkeypatch,
):
    nodes = configured_nodes
    _, runtime = dora_modules
    character = _character()
    character["loader_stacks"] = []
    character["loras"] = [_row("detail.safetensors", 0.6, 0.2)]
    character["globals"] = {"broadcast_scale": 0.5}
    character["loader_globals"] = {"auto_strength_enabled": True}
    _replace_character(nodes, character)
    for wiring in ("control-link", "state-link"):
        queued = _queue(bridge, nodes, character, loader_inputs=WIRINGS[wiring])
        linked = _bridge(bridge, nodes, _queued_prompt(nodes, character, loader_inputs=WIRINGS[wiring]), loader_state_inputs=None)["prompt"]
        assert _effective(nodes, runtime, monkeypatch, queued) == _effective(nodes, runtime, monkeypatch, linked)


def test_linked_state_slot_keeps_manager_links(configured_nodes, bridge):
    nodes = configured_nodes
    character = _character()
    _replace_character(nodes, character)
    payload = _queued_prompt(nodes, character, loader_inputs={"state_slot": ["300", 0], "dora_state": [MANAGER, 0]})
    payload["prompt"]["300"] = {"class_type": "PrimitiveString", "inputs": {"value": "default"}}
    queued = _bridge(bridge, nodes, payload)["prompt"]
    assert queued[LOADER]["inputs"]["state_control"] == [MANAGER, 7]
    assert queued[LOADER]["inputs"]["dora_state"] == [MANAGER, 0]


@pytest.mark.parametrize("wiring", ["control-link", "state-link", "both-links"])
def test_resubmitted_prompt_uses_one_current_library_revision(
    configured_nodes, dora_modules, bridge, comfy_signature, monkeypatch, wiring,
):
    nodes = configured_nodes
    _, runtime = dora_modules
    character = _character("first prompt", rows=[_row("character.safetensors", 0.8, 0.8)])
    _replace_character(nodes, character)
    materialized = _queue(bridge, nodes, character, loader_inputs=WIRINGS[wiring])

    changed = copy.deepcopy(character)
    changed["loader_stacks"][0]["loras"] = [_row("character.safetensors", 1.2, 1.2)]
    changed["prompts"][0]["text_boxes"][0]["text"] = "second prompt"
    _replace_character(nodes, changed)

    resubmitted = _bridge(bridge, nodes, {"prompt": copy.deepcopy(materialized)})["prompt"]
    again = _bridge(bridge, nodes, {"prompt": copy.deepcopy(resubmitted)})["prompt"]
    fresh = _queue(bridge, nodes, changed, loader_inputs=WIRINGS[wiring])

    revision = _store(nodes).revision()
    for prompt in (resubmitted, again):
        manager_snapshot = json.loads(prompt[MANAGER]["inputs"]["ui_state_json"])["__dsm_queue_snapshot_v1"]
        assert manager_snapshot["library_revision"] == revision
        assert prompt[TEXT_BOX]["inputs"]["text"] == "second prompt"
        assert prompt[LOADER]["inputs"] == fresh[LOADER]["inputs"]
        assert _effective(nodes, runtime, monkeypatch, prompt) == _effective(nodes, runtime, monkeypatch, fresh)
        assert comfy_signature(prompt, LOADER) == comfy_signature(fresh, LOADER)
    if wiring != "control-link":
        assert _effective(nodes, runtime, monkeypatch, fresh) != _effective(nodes, runtime, monkeypatch, materialized)


def test_resubmission_restores_link_when_manager_cannot_be_frozen(configured_nodes, bridge):
    nodes = configured_nodes
    character = _character()
    _replace_character(nodes, character)
    materialized = _queue(bridge, nodes, character, loader_inputs=WIRINGS["both-links"])
    assert not isinstance(materialized[LOADER]["inputs"]["dora_state"], list)

    _replace_character(nodes, dict(character, prompts=[dict(character["prompts"][0], id=str(uuid.uuid4()))]))
    resubmitted = _bridge(bridge, nodes, {"prompt": copy.deepcopy(materialized)})["prompt"]
    assert resubmitted[LOADER]["inputs"]["state_control"] == [MANAGER, 7]
    assert resubmitted[LOADER]["inputs"]["dora_state"] == [MANAGER, 0]


def test_unmarked_literal_loader_state_is_left_untouched(configured_nodes, bridge):
    nodes = configured_nodes
    character = _character()
    _replace_character(nodes, character)
    literal = copy.deepcopy(WIRINGS["frontend-override-and-state-link"]["state_control"])
    queued = _queue(bridge, nodes, character, loader_inputs={"state_control": copy.deepcopy(literal)})
    assert queued[LOADER]["inputs"]["state_control"] == literal


def test_link_from_other_manager_output_is_left_untouched(configured_nodes, bridge):
    nodes = configured_nodes
    character = _character()
    _replace_character(nodes, character)
    queued = _queue(bridge, nodes, character, loader_inputs={"state_control": [MANAGER, 4]})
    assert queued[LOADER]["inputs"]["state_control"] == [MANAGER, 4]


def test_link_is_kept_when_manager_does_not_run_from_frozen_snapshot(configured_nodes, bridge):
    nodes = configured_nodes
    character = _character()
    _replace_character(nodes, character)

    unresolved = _bridge(bridge, nodes, _queued_prompt(nodes, character), resolve_snapshot=None)["prompt"]
    assert unresolved[LOADER]["inputs"]["state_control"] == [MANAGER, 7]

    linked_selection = _queued_prompt(nodes, character)
    linked_selection["prompt"]["300"] = {"class_type": "PrimitiveString", "inputs": {"value": character["id"]}}
    linked_selection["prompt"][MANAGER]["inputs"]["selected_character_id"] = ["300", 0]
    linked_selection = _bridge(bridge, nodes, linked_selection)["prompt"]
    assert linked_selection[LOADER]["inputs"]["state_control"] == [MANAGER, 7]

    missing = _queued_prompt(nodes, character)
    missing["prompt"][MANAGER]["inputs"]["selected_prompt_id"] = str(uuid.uuid4())
    missing = _bridge(bridge, nodes, missing)["prompt"]
    assert missing[LOADER]["inputs"]["state_control"] == [MANAGER, 7]


def test_bridge_without_loader_state_callback_keeps_loader_link(configured_nodes, bridge):
    nodes = configured_nodes
    character = _character()
    _replace_character(nodes, character)
    queued = _bridge(bridge, nodes, _queued_prompt(nodes, character), loader_state_inputs=None)["prompt"]
    assert queued[LOADER]["inputs"]["state_control"] == [MANAGER, 7]


@pytest.mark.parametrize("ordering_verified", [True, False])
def test_validation_rejects_manager_selection_changed_after_loaders_were_frozen(
    configured_nodes, bridge, ordering_verified,
):
    nodes = configured_nodes
    character = _character()
    other_prompt = dict(copy.deepcopy(character["prompts"][0]), id=str(uuid.uuid4()))
    character["prompts"].append(other_prompt)
    _replace_character(nodes, character)
    queued = _bridge(
        bridge, nodes, _queued_prompt(nodes, character, loader_inputs=WIRINGS["state-link"]),
        ordering_verified=ordering_verified,
    )["prompt"]
    assert nodes.StateManager.VALIDATE_INPUTS(**queued[MANAGER]["inputs"]) is True

    # A later on_prompt handler that re-selects the manager's preset would make it
    # resolve a different state than the one its loaders were given.
    queued[MANAGER]["inputs"]["selected_prompt_id"] = other_prompt["id"]
    result = nodes.StateManager.VALIDATE_INPUTS(**queued[MANAGER]["inputs"])
    assert isinstance(result, str) and "DoRA loaders" in result


def test_validation_without_frozen_loaders_still_reresolves_selection(configured_nodes, bridge):
    nodes = configured_nodes
    character = _character()
    other_prompt = dict(copy.deepcopy(character["prompts"][0]), id=str(uuid.uuid4()))
    character["prompts"].append(other_prompt)
    _replace_character(nodes, character)
    queued = _bridge(bridge, nodes, _queued_prompt(nodes, character, loader_inputs={"state_control": None}))["prompt"]
    queued[MANAGER]["inputs"]["selected_prompt_id"] = other_prompt["id"]
    assert nodes.StateManager.VALIDATE_INPUTS(**queued[MANAGER]["inputs"]) is True


def _file_signature(nodes, name="character.safetensors"):
    return nodes._loader_cache_lora_file_signature(name)


def test_file_signature_is_stable_for_an_untouched_file(configured_nodes):
    nodes = configured_nodes
    assert _file_signature(nodes) == _file_signature(nodes)


def test_file_signature_detects_atomic_replacement_with_same_size_and_mtime(configured_nodes, tmp_path):
    nodes = configured_nodes
    path = pathlib.Path(nodes.folder_paths.get_full_path("loras", "character.safetensors"))
    before = _file_signature(nodes)
    stat = path.stat()
    replacement = tmp_path / "replacement.tmp"
    replacement.write_bytes(bytes(reversed(path.read_bytes())))
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    os.replace(replacement, path)
    after = _file_signature(nodes)
    assert after["size"] == before["size"] and after["mtime_ns"] == before["mtime_ns"]
    assert after != before


def test_file_signature_detects_same_size_rewrite_with_restored_mtime(configured_nodes):
    nodes = configured_nodes
    path = pathlib.Path(nodes.folder_paths.get_full_path("loras", "character.safetensors"))
    before = _file_signature(nodes)
    stat = path.stat()
    time.sleep(0.01)
    path.write_bytes(bytes(reversed(path.read_bytes())))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    after = _file_signature(nodes)
    assert after["mtime_ns"] == before["mtime_ns"]
    assert after != before


def test_file_signature_follows_symlink_retarget(configured_nodes, tmp_path):
    nodes = configured_nodes
    path = pathlib.Path(nodes.folder_paths.get_full_path("loras", "character.safetensors"))
    target_a, target_b = tmp_path / "a.bin", tmp_path / "b.bin"
    target_a.write_bytes(path.read_bytes())
    target_b.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(target_a)
    before = _file_signature(nodes)
    path.unlink()
    path.symlink_to(target_b)
    assert _file_signature(nodes) != before


def test_failing_loader_projection_keeps_links_and_still_materializes_text(configured_nodes, bridge):
    nodes = configured_nodes
    character = _character("managed text")
    _replace_character(nodes, character)

    def failing(inputs, manager_payloads):
        raise ValueError("malformed loader input")

    queued = _bridge(bridge, nodes, _queued_prompt(nodes, character), loader_state_inputs=failing)["prompt"]
    assert queued[LOADER]["inputs"]["state_control"] == [MANAGER, 7]
    assert queued[TEXT_BOX]["inputs"]["text"] == "managed text"
    assert nodes.StateManager.VALIDATE_INPUTS(**queued[MANAGER]["inputs"]) is True
