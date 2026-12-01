import asyncio
import copy
import importlib
import inspect
import json
import pathlib
import sys
import uuid

import pytest


LOADER = "102"
MANAGER = "249"
TEXT_BOX = "250"
MODEL_SOURCE = "10"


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
        "loader_state_for_payload": nodes._loader_state_payload,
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


def _stack_variant(rows=None, loader_globals=None):
    def apply(character):
        stack = character["loader_stacks"][0]
        if rows is not None:
            stack["loras"] = rows
        if loader_globals is not None:
            stack["loader_globals"] = loader_globals
    return apply


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(_stack_variant(rows=[_row("character.safetensors", 0.9, 0.6)]), id="model-strength"),
        pytest.param(_stack_variant(rows=[_row("character.safetensors", 0.8, 0.0)]), id="clip-strength"),
        pytest.param(_stack_variant(rows=[_row("character.safetensors", 0.0, 0.0)]), id="zero-strength"),
        pytest.param(_stack_variant(rows=[_row("character.safetensors", 0.8, 0.6, enabled=False)]), id="disabled"),
        pytest.param(_stack_variant(rows=[]), id="removed"),
        pytest.param(_stack_variant(rows=[_row("style.safetensors", 0.8, 0.6)]), id="replaced"),
        pytest.param(
            _stack_variant(rows=[_row("character.safetensors", 0.8, 0.6), _row("character.safetensors", 0.8, 0.6)]),
            id="duplicated",
        ),
        pytest.param(_stack_variant(loader_globals={"auto_strength_enabled": False}), id="auto-strength-off"),
        pytest.param(
            _stack_variant(loader_globals={"auto_strength_enabled": True, "auto_strength_ratio_ceiling": 1.5}),
            id="auto-strength-ceiling",
        ),
        pytest.param(_stack_variant(loader_globals={"auto_strength_enabled": True, "stack_enabled": False}), id="stack-off"),
    ],
)
def test_effective_loader_changes_change_loader_signature(configured_nodes, bridge, comfy_signature, mutate):
    nodes = configured_nodes
    character = _character()
    _replace_character(nodes, character)
    before = comfy_signature(_queue(bridge, nodes, character), LOADER)

    changed = copy.deepcopy(character)
    mutate(changed)
    _replace_character(nodes, changed)
    after = comfy_signature(_queue(bridge, nodes, changed), LOADER)
    assert before != after


def test_reordering_adapters_changes_loader_signature(configured_nodes, bridge, comfy_signature):
    nodes = configured_nodes
    first, second = _row("character.safetensors", 0.8), _row("style.safetensors", 0.5)
    character = _character(rows=[first, second])
    _replace_character(nodes, character)
    before = comfy_signature(_queue(bridge, nodes, character), LOADER)

    character["loader_stacks"][0]["loras"] = [second, first]
    _replace_character(nodes, character)
    assert comfy_signature(_queue(bridge, nodes, character), LOADER) != before


def test_replacing_adapter_file_under_same_name_changes_loader_signature(
    configured_nodes, bridge, comfy_signature,
):
    nodes = configured_nodes
    character = _character()
    _replace_character(nodes, character)
    wiring = {"state_control": None, "dora_state": [MANAGER, 0]}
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
    config_a = _character("prompt a", rows=[_row("character.safetensors", 0.8)])
    _replace_character(nodes, config_a)
    key_a = comfy_signature(_queue(bridge, nodes, config_a), LOADER)

    config_b = copy.deepcopy(config_a)
    config_b["loader_stacks"][0]["loras"] = [_row("style.safetensors", 0.4)]
    config_b["prompts"][0]["text_boxes"][0]["text"] = "prompt b"
    _replace_character(nodes, config_b)
    key_b = comfy_signature(_queue(bridge, nodes, config_b), LOADER)

    config_a_again = copy.deepcopy(config_a)
    config_a_again["prompts"][0]["text_boxes"][0]["text"] = "prompt a, edited"
    _replace_character(nodes, config_a_again)
    key_a_again = comfy_signature(_queue(bridge, nodes, config_a_again), LOADER)

    assert key_a != key_b
    assert key_a == key_a_again


def test_loaders_on_different_slots_and_managers_stay_independent(configured_nodes, bridge, comfy_signature):
    nodes = configured_nodes
    detail_stack = {
        "slot": "detail",
        "label": "Detail",
        "loras": [_row("detail.safetensors", 0.3)],
        "loader_globals": {},
    }
    first = _character("first", extra_stacks=[detail_stack])
    second = _character("second", rows=[_row("style.safetensors", 0.5)])
    store = _store(nodes)
    store.replace([first, second], store.revision())

    payload = _queued_prompt(nodes, first)
    prompt = payload["prompt"]
    prompt["103"] = {"class_type": "DoRA Power LoRA Loader", "inputs": dict(prompt[LOADER]["inputs"], state_slot="detail")}
    prompt["349"] = copy.deepcopy(prompt[MANAGER])
    prompt["349"]["inputs"]["selected_character_id"] = second["id"]
    prompt["349"]["inputs"]["selected_prompt_id"] = second["prompts"][0]["id"]
    prompt["104"] = {"class_type": "DoRA Power LoRA Loader", "inputs": dict(prompt[LOADER]["inputs"], state_control=["349", 7])}
    _bridge(bridge, nodes, payload)

    def rows(node_id):
        state = nodes._normalize_runtime_dora_state_payload(prompt[node_id]["inputs"]["state_control"])
        slot = prompt[node_id]["inputs"]["state_slot"]
        return [entry["lora"] for entry in nodes._parse_dora_state_lora_entries(state, slot)]

    assert rows(LOADER) == ["character.safetensors"]
    assert rows("103") == ["detail.safetensors"]
    assert rows("104") == ["style.safetensors"]
    keys = {comfy_signature(prompt, node_id) for node_id in (LOADER, "103", "104")}
    assert len(keys) == 3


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


def test_loader_only_state_excludes_prompt_and_settings(configured_nodes, bridge):
    nodes = configured_nodes
    character = _character("secret prompt text")
    _replace_character(nodes, character)
    state = _queue(bridge, nodes, character)[LOADER]["inputs"]["state_control"]
    assert set(state) == {"version", "kind", "loader_stacks", "loras", "loader_globals"}
    assert "secret prompt text" not in json.dumps(state)


def test_frontend_literal_loader_state_is_left_untouched(configured_nodes, bridge):
    nodes = configured_nodes
    character = _character()
    _replace_character(nodes, character)
    literal = {"version": 2, "kind": "state_manager_control", "state": {"kind": "dora_state_manager_state"}}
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
    queued = _bridge(bridge, nodes, _queued_prompt(nodes, character), loader_state_for_payload=None)["prompt"]
    assert queued[LOADER]["inputs"]["state_control"] == [MANAGER, 7]
