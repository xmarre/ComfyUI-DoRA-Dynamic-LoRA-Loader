import copy
import gc
import importlib
import json
import pathlib
import sys
import types
import uuid
import weakref

import pytest
import torch


SOURCE = "10"
MANAGER = "249"
TEXT_BOX = "250"
LOADER = "102"
RECORDER = "900"

RECORDS = []


def _tiny_model_and_clip():
    import comfy.model_patcher
    import comfy.sd

    generator = torch.Generator().manual_seed(0)
    cpu = torch.device("cpu")

    unet = torch.nn.Module()
    unet.diffusion_model = torch.nn.Module()
    unet.diffusion_model.proj = torch.nn.Linear(4, 4, bias=False)
    unet.diffusion_model.proj.weight.data = torch.randn(4, 4, generator=generator)
    unet.model_config = types.SimpleNamespace(unet_config={})
    model = comfy.model_patcher.ModelPatcher(unet, cpu, cpu)

    text = torch.nn.Module()
    text.transformer = torch.nn.Module()
    text.transformer.proj = torch.nn.Linear(4, 4, bias=False)
    text.transformer.proj.weight.data = torch.randn(4, 4, generator=generator)
    clip = comfy.sd.CLIP(no_init=True)
    clip.cond_stage_model = text
    clip.patcher = comfy.model_patcher.ModelPatcher(text, cpu, cpu)
    clip.tokenizer = None
    clip.layer_idx = None
    clip.tokenizer_options = {}
    clip.tokenizer_metadata = {}
    clip.use_clip_schedule = False
    clip.apply_hooks_to_conds = None
    return model, clip


class _TinySource:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"name": ("STRING", {"default": "tiny"})}}

    RETURN_TYPES = ("MODEL", "CLIP")
    FUNCTION = "load"
    CATEGORY = "testing"

    def load(self, name):
        return _tiny_model_and_clip()


def _patched_weight(patcher, module):
    patcher.patch_model()
    try:
        return module.weight.detach().clone()
    finally:
        patcher.unpatch_model()


class _Recorder:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "clip": ("CLIP",), "text": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "record"
    CATEGORY = "testing"

    def record(self, model, clip, text):
        RECORDS.append({
            "model": weakref.ref(model),
            "clip": weakref.ref(clip),
            "model_weight": _patched_weight(model, model.model.diffusion_model.proj),
            "clip_weight": _patched_weight(clip.patcher, clip.cond_stage_model.transformer.proj),
            "text": text,
        })
        return {}


class _Server:
    client_id = None
    last_node_id = None
    last_prompt_id = None

    def send_sync(self, *args, **kwargs):
        pass


@pytest.fixture
def harness(dora_modules, tmp_path, monkeypatch):
    nodes, runtime = dora_modules
    comfy_root = pathlib.Path(importlib.import_module("comfy").__path__[0]).resolve().parent
    loaded = sys.modules.get("nodes")
    if pathlib.Path(getattr(loaded, "__file__", None) or "").resolve() != comfy_root / "nodes.py":
        monkeypatch.delitem(sys.modules, "nodes", raising=False)
        monkeypatch.syspath_prepend(str(comfy_root))
    comfy_nodes = importlib.import_module("nodes")
    execution = pytest.importorskip("execution")
    caching = importlib.import_module("comfy_execution.caching")
    monkeypatch.setattr(caching, "nodes", comfy_nodes)
    monkeypatch.setattr(execution, "nodes", comfy_nodes)
    for class_type, class_def in {
        "DoRA Power LoRA Loader": runtime.RuntimeBypassDoraPowerLoraLoader,
        "State Manager": nodes.StateManager,
        "State Manager Text Box": nodes.StateManagerTextBox,
        "TinySource": _TinySource,
        "Recorder": _Recorder,
    }.items():
        monkeypatch.setitem(comfy_nodes.NODE_CLASS_MAPPINGS, class_type, class_def)

    store_module = importlib.import_module("dora_loader_testpkg.state_manager_store")
    store_module.reset_state_manager_store_for_tests()
    monkeypatch.setattr(nodes.folder_paths, "get_user_directory", lambda: str(tmp_path))
    lora_dir = tmp_path / "loras"
    lora_dir.mkdir()
    monkeypatch.setattr(
        nodes.folder_paths,
        "get_full_path",
        lambda category, name: str(lora_dir / name) if (lora_dir / name).is_file() else None,
    )
    import safetensors.torch

    adapters = {}
    generator = torch.Generator().manual_seed(1)
    for name in ("a.safetensors", "b.safetensors"):
        up, down = torch.randn(4, 2, generator=generator), torch.randn(2, 4, generator=generator)
        adapters[name] = (up, down)
        safetensors.torch.save_file(
            {
                "diffusion_model.proj.lora_up.weight": up,
                "diffusion_model.proj.lora_down.weight": down,
                "text_encoders.transformer.proj.lora_up.weight": up.clone(),
                "text_encoders.transformer.proj.lora_down.weight": down.clone(),
            },
            str(lora_dir / name),
        )

    loads = []
    original = nodes.DoraPowerLoraLoader.load_loras

    def counted_load_loras(self, model, clip, **kwargs):
        loads.append(kwargs.get("state_slot"))
        return original(self, model, clip, **kwargs)

    monkeypatch.setattr(nodes.DoraPowerLoraLoader, "load_loras", counted_load_loras)
    bridge = importlib.import_module("dora_loader_testpkg.state_manager_prompt_bridge")
    RECORDS.clear()
    yield types.SimpleNamespace(nodes=nodes, execution=execution, bridge=bridge, adapters=adapters, loads=loads)
    RECORDS.clear()
    store_module.reset_state_manager_store_for_tests()


def _character(rows, text="a portrait"):
    return {
        "id": str(uuid.uuid4()),
        "name": "Character",
        "thumbnail": {},
        "loader_stacks": [{"slot": "default", "label": "Default loader", "loras": rows, "loader_globals": {}}],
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
            "settings": {},
            "reference_image": {},
            "fileimage_prefix": "",
        }],
    }


def _row(name, strength_model, strength_clip):
    return {"enabled": True, "name": name, "strength_model": strength_model, "strength_clip": strength_clip}


def _save(h, character):
    store = h.nodes._get_state_manager_store()
    store.replace([character], store.revision())


# Wirings whose State stack drives the loader both with State Manager links
# treated as runtime inputs and with state_control as an editor-only link.
WIRINGS = {
    "both-links": {"state_control": [MANAGER, 7], "dora_state": [MANAGER, 0]},
    "state-link": {"dora_state": [MANAGER, 0]},
}


def _run(h, executor, character, wiring):
    prompt = {
        "prompt": {
            SOURCE: {"class_type": "TinySource", "inputs": {"name": "tiny"}},
            MANAGER: {
                "class_type": "State Manager",
                "inputs": {
                    "state_json": json.dumps(h.nodes._state_manager_default_binding()),
                    "ui_state_json": "",
                    "selected_character_id": character["id"],
                    "selected_prompt_id": character["prompts"][0]["id"],
                },
            },
            TEXT_BOX: {
                "class_type": "State Manager Text Box",
                "inputs": {"role": "positive", "text": "", "state_slot": "default", "state_control": [MANAGER, 7]},
            },
            LOADER: {
                "class_type": "DoRA Power LoRA Loader",
                "inputs": dict({"model": [SOURCE, 0], "clip": [SOURCE, 1], "state_slot": "default"}, **WIRINGS[wiring]),
            },
            RECORDER: {
                "class_type": "Recorder",
                "inputs": {"model": [LOADER, 0], "clip": [LOADER, 1], "text": [TEXT_BOX, 0]},
            },
        }
    }
    h.bridge.materialize_state_manager_impact_prompts(
        prompt,
        resolve_payload=h.nodes._resolve_dora_state_payload,
        resolve_snapshot=h.nodes._resolve_dora_state_payload_snapshot,
        library_user_from_ui_state=h.nodes._queued_library_user_from_ui_state,
        text_for_box=h.nodes._state_payload_text_for_box,
        loader_state_inputs=h.nodes._queued_loader_state_inputs,
    )
    executor.execute(prompt["prompt"], str(uuid.uuid4()), {}, [RECORDER])
    assert executor.success, executor.status_messages
    return RECORDS[-1]


def _expected(h, module_weight, rows, clip=False):
    weight = module_weight.detach().clone()
    for name, strength_model, strength_clip in rows:
        up, down = h.adapters[name]
        weight += (strength_clip if clip else strength_model) * (up @ down)
    return weight


def _executor(h, cache_type):
    return h.execution.PromptExecutor(
        _Server(),
        cache_type=getattr(h.execution.CacheType, cache_type),
        cache_args={"lru": 16, "ram": 0, "ram_inactive": 0},
    )


@pytest.mark.parametrize("wiring", WIRINGS)
@pytest.mark.parametrize("cache_type", ["CLASSIC", "LRU"])
def test_prompt_edit_reuses_cached_loader_and_adapter_changes_rerun_it(harness, cache_type, wiring):
    h = harness
    executor = _executor(h, cache_type)
    base_model, base_clip = _tiny_model_and_clip()
    base_unet = base_model.model.diffusion_model.proj.weight
    base_text = base_clip.cond_stage_model.transformer.proj.weight

    config_a = _character([_row("a.safetensors", 0.8, 0.5)], "a portrait")
    _save(h, config_a)
    first = _run(h, executor, config_a, wiring)
    assert len(h.loads) == 1
    assert torch.allclose(first["model_weight"], _expected(h, base_unet, [("a.safetensors", 0.8, 0.5)]), atol=1e-5)
    assert torch.allclose(first["clip_weight"], _expected(h, base_text, [("a.safetensors", 0.8, 0.5)], clip=True), atol=1e-5)

    edited = copy.deepcopy(config_a)
    edited["prompts"][0]["text_boxes"][0]["text"] = "a portrait, golden hour"
    _save(h, edited)
    second = _run(h, executor, edited, wiring)
    assert second["text"] == "a portrait, golden hour"
    assert len(h.loads) == 1
    assert second["model"]() is first["model"]()
    assert second["clip"]() is first["clip"]()
    assert torch.equal(second["model_weight"], first["model_weight"])

    config_b = copy.deepcopy(edited)
    config_b["loader_stacks"][0]["loras"] = [_row("b.safetensors", 1.2, 0.0)]
    _save(h, config_b)
    third = _run(h, executor, config_b, wiring)
    assert len(h.loads) == 2
    assert third["model"]() is not first["model"]()
    assert torch.allclose(third["model_weight"], _expected(h, base_unet, [("b.safetensors", 1.2, 0.0)]), atol=1e-5)
    assert torch.allclose(third["clip_weight"], base_text, atol=1e-6)

    back_to_a = copy.deepcopy(config_a)
    back_to_a["prompts"][0]["text_boxes"][0]["text"] = "a portrait, at night"
    _save(h, back_to_a)
    fourth = _run(h, executor, back_to_a, wiring)
    assert torch.equal(fourth["model_weight"], first["model_weight"])
    assert torch.equal(fourth["clip_weight"], first["clip_weight"])
    if cache_type == "LRU":
        # The earlier A result is still in ComfyUI's cache and is reused as is.
        assert len(h.loads) == 2
        assert fourth["model"]() is first["model"]()
    else:
        assert len(h.loads) == 3


@pytest.mark.parametrize("wiring", WIRINGS)
def test_replaced_loader_outputs_are_released_with_comfy_cache(harness, wiring):
    h = harness
    executor = _executor(h, "CLASSIC")
    config_a = _character([_row("a.safetensors", 0.8, 0.5)])
    _save(h, config_a)
    first = _run(h, executor, config_a, wiring)

    config_b = copy.deepcopy(config_a)
    config_b["loader_stacks"][0]["loras"] = [_row("b.safetensors", 0.4, 0.4)]
    _save(h, config_b)
    _run(h, executor, config_b, wiring)
    gc.collect()
    # Nothing outside ComfyUI's own output cache keeps the evicted A patchers alive.
    assert first["model"]() is None
    assert first["clip"]() is None
