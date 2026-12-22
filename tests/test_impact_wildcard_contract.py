from __future__ import annotations

import ast
import importlib.util
import os
from pathlib import Path
import sys
import types

import pytest


IMPACT_SOURCE = os.environ.get("IMPACT_PACK_SOURCE")


def _load_real_wildcards(source_root: Path, monkeypatch):
    # Import the reviewed Impact wildcard engine itself while stubbing only the
    # unrelated ComfyUI integration modules required by its module imports.
    for name in ("folder_paths", "nodes"):
        module = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)

    impact = types.ModuleType("impact")
    impact.__path__ = []
    config = types.ModuleType("impact.config")
    utils = types.ModuleType("impact.utils")
    impact.config = config
    impact.utils = utils
    monkeypatch.setitem(sys.modules, "impact", impact)
    monkeypatch.setitem(sys.modules, "impact.config", config)
    monkeypatch.setitem(sys.modules, "impact.utils", utils)

    path = source_root / "modules" / "impact" / "wildcards.py"
    spec = importlib.util.spec_from_file_location("_reviewed_impact_wildcards", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    config.pack_root = str(source_root)
    graph_utils = types.ModuleType("comfy_execution.graph_utils")
    graph_utils.is_link = lambda v: (isinstance(v, list) and len(v) == 2 and isinstance(v[0], str)
                                     and isinstance(v[1], (int, float)))
    monkeypatch.setitem(sys.modules, "comfy_execution.graph_utils", graph_utils)
    spec.loader.exec_module(module)
    impact.wildcards = module
    return impact, module


def _compile_reviewed_defs(path: Path, names: set[str], namespace: dict, optional: set[str] = frozenset()):
    """Compile the named top-level definitions; ``optional`` ones are compiled when the source has them."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    selected = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and (node.name in names or node.name in optional)
    ]
    missing = names - {node.name for node in selected}
    if missing:
        raise AssertionError(f"reviewed Impact source is missing {sorted(missing)}")
    module = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


class _PromptServerInstance:
    def __init__(self):
        self.feedback = []

    def send_sync(self, event, payload, sid=None):
        self.feedback.append((event, payload, sid))


@pytest.fixture()
def impact_contract(monkeypatch):
    if not IMPACT_SOURCE:
        pytest.skip("IMPACT_PACK_SOURCE is required for reviewed Impact integration")
    source_root = Path(IMPACT_SOURCE).resolve()
    impact, wildcards = _load_real_wildcards(source_root, monkeypatch)

    # Controlled dictionary avoids depending on user wildcard assets while still
    # executing Impact's real RNG/traversal implementation.
    wildcards.wildcard_dict.clear()
    wildcards.wildcard_dict.update(
        {
            "managed/scene": [
                "ONE_RED_CUBE_SENTINEL",
                "TWO_GREEN_SPHERE_SENTINEL",
                "THREE_BLUE_PYRAMID_SENTINEL",
            ]
        }
    )
    wildcards.available_wildcards.clear()
    wildcards.loaded_wildcards.clear()
    wildcards._on_demand_mode = False

    prompt_server = types.SimpleNamespace(instance=_PromptServerInstance())
    server_ns = {
        "impact": impact,
        "is_link": getattr(wildcards, "is_link", None),
        "logging": __import__("logging"),
        "PromptServer": prompt_server,
    }
    _compile_reviewed_defs(
        source_root / "modules" / "impact" / "impact_server.py",
        {"find_input_value", "onprompt_populate_wildcards"},
        server_ns,
        # Linked wildcard_text resolution helper of Impact revisions that resolve it at queue time.
        optional={"resolve_wildcard_text_input", "_constant_text"},
    )

    processor_ns = {"impact": impact, "wildcards": wildcards}
    _compile_reviewed_defs(
        source_root / "modules" / "impact" / "impact_pack.py",
        {"ImpactWildcardProcessor"},
        processor_ns,
    )
    return (
        wildcards,
        server_ns["onprompt_populate_wildcards"],
        processor_ns["ImpactWildcardProcessor"],
        prompt_server.instance,
    )


def _processed(processor_cls, wildcards, **inputs):
    """The Processor's processed text; validates the optional expansion-provenance output.

    Impact Pack revisions with expansion provenance return a second output, a JSON record whose
    hash names the processed text; earlier revisions return the text alone.
    """
    result = processor_cls().doit(**inputs)
    assert isinstance(result, tuple) and len(result) in (1, 2)
    text = result[0]
    if len(result) == 2:
        import hashlib
        import json

        record = json.loads(result[1])
        assert record["format"] == "wildcard_provenance" and record["version"] == 1
        assert record["text_sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
        for expansion in record["expansions"]:
            assert text[expansion["start"]:expansion["end"]] == expansion["text"]
    return text


def _payload(*, mode: str, wildcard_text: str, populated_text: str, seed=123):
    return {
        "prompt": {
            "12": {
                "class_type": "ImpactWildcardProcessor",
                "inputs": {
                    "wildcard_text": wildcard_text,
                    "populated_text": populated_text,
                    "mode": mode,
                    "seed": seed,
                },
            }
        }
    }


def test_real_impact_populate_handler_and_processor_match_reviewed_wildcard_engine(impact_contract):
    wildcards, handler, processor_cls, _server = impact_contract
    template = (
        "SHARED_ENV_SENTINEL __managed/scene__\n\n"
        "[0-5s]\nONE_BODY\n\n"
        "[5-10s]\nTWO_BODY"
    )
    expected = wildcards.process(template, 123)
    payload = _payload(
        mode="populate",
        wildcard_text=template,
        populated_text="STALE_POPULATED_TEXT",
        seed=123,
    )

    handler(payload)
    inputs = payload["prompt"]["12"]["inputs"]
    assert inputs["mode"] == "reproduce"
    assert inputs["wildcard_text"] == template
    assert inputs["populated_text"] == expected
    assert "[0-5s]" in expected and "[5-10s]" in expected

    # Impact execution processes populated_text again. Since queue expansion has
    # consumed the controlled wildcard, this must preserve the exact expanded
    # document passed downstream.
    assert _processed(processor_cls, wildcards, **inputs) == expected


def test_real_impact_linked_seed_supported_queue_lookup_matches_literal_seed(impact_contract):
    wildcards, handler, processor_cls, _server = impact_contract
    template = "Linked __managed/scene__"
    expected = wildcards.process(template, 123)
    payload = _payload(
        mode="populate",
        wildcard_text=template,
        populated_text="STALE_POPULATED_TEXT",
        seed=["13", 0],
    )
    payload["prompt"]["13"] = {
        "class_type": "PrimitiveNode",
        "inputs": {"value": 123},
    }

    handler(payload)
    inputs = payload["prompt"]["12"]["inputs"]
    assert inputs["mode"] == "reproduce"
    assert inputs["populated_text"] == expected

    # ComfyUI resolves the linked INT before execution; the Processor then sees
    # the same seed value as the queue handler.
    execution_inputs = {**inputs, "seed": 123}
    assert _processed(processor_cls, wildcards, **execution_inputs) == expected


def test_real_impact_unresolved_linked_seed_preserves_native_queue_skip_and_later_resolution(impact_contract):
    wildcards, handler, processor_cls, _server = impact_contract
    template = "Deferred __managed/scene__"
    payload = _payload(
        mode="populate",
        wildcard_text=template,
        populated_text=template,
        seed=["13", 0],
    )
    payload["prompt"]["13"] = {
        "class_type": "UnsupportedSeedSource",
        "inputs": {"text": "not an integer"},
    }

    handler(payload)
    inputs = payload["prompt"]["12"]["inputs"]
    assert inputs["mode"] == "populate"
    assert inputs["populated_text"] == template

    # Simulate normal executor resolution after Impact intentionally skipped
    # queue-time expansion. No derived/replacement seed is invented.
    execution_inputs = {**inputs, "seed": 123}
    assert _processed(processor_cls, wildcards, **execution_inputs) == wildcards.process(template, 123)


def test_real_impact_fixed_skips_queue_expansion_but_processes_populated_text_at_execution(impact_contract):
    wildcards, handler, processor_cls, _server = impact_contract
    populated = "Fixed __managed/scene__"
    payload = _payload(
        mode="fixed",
        wildcard_text="ignored __managed/scene__",
        populated_text=populated,
        seed=77,
    )

    handler(payload)
    inputs = payload["prompt"]["12"]["inputs"]
    assert inputs["mode"] == "fixed"
    assert inputs["populated_text"] == populated
    assert _processed(processor_cls, wildcards, **inputs) == wildcards.process(populated, 77)


def test_real_impact_reproduce_skips_queue_expansion_and_keeps_execution_semantics(impact_contract):
    wildcards, handler, processor_cls, server = impact_contract
    populated = "Reproduce __managed/scene__"
    payload = _payload(
        mode="reproduce",
        wildcard_text="ignored __managed/scene__",
        populated_text=populated,
        seed=91,
    )

    # The current Impact companion consumes a frontend-only receipt and emits a
    # client-scoped atomic wildcard event. Older upstream handlers leave the
    # unknown receipt alone and still emit their historical widget feedback.
    payload["client_id"] = "test-client"
    payload["prompt"]["12"]["inputs"]["wildcard_feedback_id"] = "a" * 32
    handler(payload)
    inputs = payload["prompt"]["12"]["inputs"]
    scoped = "wildcard_feedback_id" not in inputs
    inputs.pop("wildcard_feedback_id", None)
    assert inputs["mode"] == "reproduce"
    assert inputs["populated_text"] == populated
    assert _processed(processor_cls, wildcards, **inputs) == wildcards.process(populated, 91)
    if scoped:
        assert server.feedback == [("impact-wildcard-feedback", {
            "node_id": "12", "feedback_id": "a" * 32, "mode": "populate"}, "test-client")]
    else:
        assert any(
            event == "impact-node-feedback"
            and item.get("widget_name") == "mode"
            and item.get("value") == "populate"
            for event, item, _ in server.feedback
        )
