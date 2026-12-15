import importlib
import json
import uuid

import pytest


def _persistent_character(text):
    return {
        "id": str(uuid.uuid4()),
        "name": "Managed",
        "thumbnail": {},
        "loader_stacks": [],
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
    yield nodes
    store_module.reset_state_manager_store_for_tests()


def _prompt(nodes, character, *, mode="populate", impact_class="ImpactWildcardProcessor"):
    prompt_id = character["prompts"][0]["id"]
    return {
        "prompt": {
            "249": {
                "class_type": "State Manager",
                "inputs": {
                    "state_json": json.dumps(nodes._state_manager_default_binding()),
                    "ui_state_json": "",
                    "selected_character_id": character["id"],
                    "selected_prompt_id": prompt_id,
                },
            },
            "250": {
                "class_type": "State Manager Text Box",
                "inputs": {
                    "role": "positive",
                    "text": "stale text-box value",
                    "state_slot": "default",
                    "state_control": ["249", 7],
                },
            },
            "251": {
                "class_type": impact_class,
                "inputs": {
                    "wildcard_text": ["250", 0],
                    "populated_text": "stale populated value",
                    "mode": mode,
                    "seed": 123,
                },
            },
        }
    }


@pytest.mark.parametrize("mode", ["populate", "fixed", "reproduce"])
@pytest.mark.parametrize("impact_class", ["ImpactWildcardProcessor", "ImpactWildcardEncode"])
def test_backend_bridge_materializes_authoritative_timeline_for_impact_modes(
    bridge,
    configured_nodes,
    mode,
    impact_class,
):
    nodes = configured_nodes
    timeline = "Global.\n\n[0-7s]\nOne.\n\n[7-14s]\nTwo."
    character = _persistent_character(timeline)
    nodes._get_state_manager_store().replace([character], 0)
    payload = _prompt(nodes, character, mode=mode, impact_class=impact_class)

    changed = bridge.materialize_state_manager_impact_prompts(
        payload,
        resolve_payload=nodes._resolve_dora_state_payload,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box,
    )

    assert changed == 3
    assert payload["prompt"]["250"]["inputs"]["text"] == timeline
    assert payload["prompt"]["251"]["inputs"]["wildcard_text"] == timeline
    assert payload["prompt"]["251"]["inputs"]["populated_text"] == timeline
    assert payload["prompt"]["251"]["inputs"]["mode"] == mode
    assert payload["prompt"]["251"]["inputs"]["seed"] == 123


def test_state_manager_text_ownership_requires_exact_state_control_output(
    configured_nodes, bridge, monkeypatch
):
    nodes = configured_nodes
    _install_fake_continuum_provider(monkeypatch)
    text = "[0-5s]\nManaged."
    character = _persistent_character(text)
    _add_descriptor(
        nodes,
        character,
        text,
        {
            "schema_version": 1,
            "format": "timeline",
            "routing": "logical_chunks",
            "geometry": {"chunks": 1, "chunk_seconds": "5"},
        },
    )
    payload = _prompt(nodes, character)
    payload["prompt"]["250"]["inputs"]["state_control"] = ["249", 6]
    payload["prompt"]["260"] = {
        "class_type": "H3 Continuum Production",
        "inputs": {
            "sequence_prompt": ["251", 0],
            "managed_prompt_source_json": "",
        },
    }

    bridge.materialize_state_manager_impact_prompts(
        payload,
        resolve_payload=nodes._resolve_dora_state_payload,
        resolve_snapshot=nodes._resolve_dora_state_payload_snapshot,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box,
        ordering_verified=True,
    )

    assert payload["prompt"]["250"]["inputs"]["text"] == "stale text-box value"
    assert payload["prompt"]["251"]["inputs"]["wildcard_text"] == ["250", 0]
    assert payload["prompt"]["251"]["inputs"]["populated_text"] == "stale populated value"
    assert payload["prompt"]["260"]["inputs"]["managed_prompt_source_json"] == ""


def test_backend_bridge_recovers_source_after_frontend_literalized_impact_input(configured_nodes, bridge):
    nodes = configured_nodes
    timeline = "[0-7s]\nRecovered from persistent State Manager text."
    character = _persistent_character(timeline)
    nodes._get_state_manager_store().replace([character], 0)
    payload = _prompt(nodes, character)

    # Simulate the previous frontend bridge: it replaced the API-prompt link
    # with a concrete (and potentially stale) string after prompt serialization.
    payload["prompt"]["251"]["inputs"]["wildcard_text"] = "stale frontend literal"
    payload["prompt"]["251"]["inputs"]["populated_text"] = "stale frontend literal"
    payload["extra_data"] = {
        "extra_pnginfo": {
            "workflow": {
                "nodes": [
                    {
                        "id": 250,
                        "type": "State Manager Text Box",
                        "inputs": [
                            {"name": "state_control", "type": "STATE_MANAGER_CONTROL", "link": 12},
                        ],
                    },
                    {
                        "id": 251,
                        "type": "ImpactWildcardProcessor",
                        "inputs": [
                            {"name": "wildcard_text", "type": "STRING", "link": 13},
                        ],
                    },
                ],
                "links": [
                    [12, 249, 7, 250, 0, "STATE_MANAGER_CONTROL"],
                    [13, 250, 0, 251, 0, "STRING"],
                ],
            }
        }
    }

    changed = bridge.materialize_state_manager_impact_prompts(
        payload,
        resolve_payload=nodes._resolve_dora_state_payload,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box,
    )

    assert changed == 3
    assert payload["prompt"]["250"]["inputs"]["text"] == timeline
    assert payload["prompt"]["251"]["inputs"]["wildcard_text"] == timeline
    assert payload["prompt"]["251"]["inputs"]["populated_text"] == timeline


def test_workflow_link_recovery_preserves_exact_output_slot(
    configured_nodes, bridge
):
    nodes = configured_nodes
    timeline = "[0-7s]\nManaged."
    character = _persistent_character(timeline)
    nodes._get_state_manager_store().replace([character], 0)
    payload = _prompt(nodes, character)

    payload["prompt"]["251"]["inputs"]["wildcard_text"] = "stale frontend literal"
    payload["prompt"]["251"]["inputs"]["populated_text"] = "stale frontend literal"
    payload["extra_data"] = {
        "extra_pnginfo": {
            "workflow": {
                "nodes": [
                    {
                        "id": 250,
                        "type": "State Manager Text Box",
                        "inputs": [
                            {"name": "state_control", "type": "STATE_MANAGER_CONTROL", "link": 12},
                        ],
                    },
                    {
                        "id": 251,
                        "type": "ImpactWildcardProcessor",
                        "inputs": [
                            {"name": "wildcard_text", "type": "STRING", "link": 13},
                        ],
                    },
                ],
                "links": [
                    [12, 249, 7, 250, 0, "STATE_MANAGER_CONTROL"],
                    # Invalid provenance: the managed Text Box only owns output 0.
                    [13, 250, 1, 251, 0, "STRING"],
                ],
            }
        }
    }

    bridge.materialize_state_manager_impact_prompts(
        payload,
        resolve_payload=nodes._resolve_dora_state_payload,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box,
    )

    assert payload["prompt"]["250"]["inputs"]["text"] == timeline
    assert payload["prompt"]["251"]["inputs"]["wildcard_text"] == "stale frontend literal"
    assert payload["prompt"]["251"]["inputs"]["populated_text"] == "stale frontend literal"


def test_backend_bridge_uses_queued_library_user(configured_nodes, bridge):
    nodes = configured_nodes
    first = _persistent_character("wrong")
    second_text = "[0-7s]\nCorrect managed timeline."
    second = _persistent_character(second_text)
    nodes._get_state_manager_store("first-user").replace([first], 0)
    nodes._get_state_manager_store("second-user").replace([second], 0)

    payload = _prompt(nodes, second)
    payload["prompt"]["249"]["inputs"]["ui_state_json"] = json.dumps({
        "__dsm_library_user_id": "second-user",
    })

    bridge.materialize_state_manager_impact_prompts(
        payload,
        resolve_payload=nodes._resolve_dora_state_payload,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box,
    )

    assert payload["prompt"]["251"]["inputs"]["populated_text"] == second_text


def test_backend_bridge_reads_frontend_contract_provenance(bridge):
    assert bridge._queued_frontend_contract(json.dumps({
        "__dsm_frontend_prompt_contract_version": 4,
        "__dsm_frontend_prompt_contract_revision": "backend-write-v1",
    })) == (4, "backend-write-v1")
    assert bridge._queued_frontend_contract("{}") == (0, "")


def test_backend_bridge_uses_request_local_selection_metadata(configured_nodes, bridge):
    nodes = configured_nodes
    stale = _persistent_character("stale prompt")
    timeline_text = "[0-7s]\nExact queued managed timeline."
    selected = _persistent_character(timeline_text)
    nodes._get_state_manager_store().replace([stale, selected], 0)

    payload = _prompt(nodes, stale)
    payload["prompt"]["249"]["inputs"]["ui_state_json"] = json.dumps({
        "__dsm_library_user_id": "default",
        "__dsm_queued_runtime_character_id": selected["id"],
        "__dsm_queued_runtime_prompt_id": selected["prompts"][0]["id"],
    })

    bridge.materialize_state_manager_impact_prompts(
        payload,
        resolve_payload=nodes._resolve_dora_state_payload,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box,
    )

    assert payload["prompt"]["250"]["inputs"]["text"] == timeline_text
    assert payload["prompt"]["251"]["inputs"]["wildcard_text"] == timeline_text
    assert payload["prompt"]["251"]["inputs"]["populated_text"] == timeline_text


def test_backend_bridge_leaves_unrelated_impact_node_untouched(configured_nodes, bridge):
    nodes = configured_nodes
    timeline = "[0-7s]\nManaged."
    character = _persistent_character(timeline)
    nodes._get_state_manager_store().replace([character], 0)
    payload = _prompt(nodes, character)
    payload["prompt"]["252"] = {
        "class_type": "ImpactWildcardProcessor",
        "inputs": {
            "wildcard_text": "independent",
            "populated_text": "independent populated",
            "mode": "fixed",
            "seed": 9,
        },
    }

    bridge.materialize_state_manager_impact_prompts(
        payload,
        resolve_payload=nodes._resolve_dora_state_payload,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box,
    )

    assert payload["prompt"]["252"]["inputs"]["wildcard_text"] == "independent"
    assert payload["prompt"]["252"]["inputs"]["populated_text"] == "independent populated"


def test_backend_bridge_fails_open_when_selected_preset_is_missing(configured_nodes, bridge):
    nodes = configured_nodes
    character = _persistent_character("[0-7s]\nManaged.")
    payload = _prompt(nodes, character)
    before = json.loads(json.dumps(payload))

    changed = bridge.materialize_state_manager_impact_prompts(
        payload,
        resolve_payload=nodes._resolve_dora_state_payload,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box,
    )

    assert changed == 0
    assert payload == before


def test_prompt_bridge_registration_is_idempotent(bridge):
    class Server:
        def __init__(self):
            self.handlers = []

        def add_on_prompt_handler(self, handler):
            self.handlers.append(handler)

    class PromptServer:
        instance = Server()

    bridge.register_prompt_bridge(
        PromptServer,
        resolve_payload=lambda *_args: {},
        library_user_from_ui_state=lambda _value: "default",
        text_for_box=lambda *_args: None,
    )
    bridge.register_prompt_bridge(
        PromptServer,
        resolve_payload=lambda *_args: {},
        library_user_from_ui_state=lambda _value: "default",
        text_for_box=lambda *_args: None,
    )

    assert len(PromptServer.instance.handlers) == 1


def _install_fake_continuum_provider(monkeypatch):
    import sys
    import types

    provider = {
        "provider_version": 1,
        "managed_source_schema_versions": [1],
        "prompt_document_schema_versions": [1],
        "formats": ["inherit", "fixed", "list", "timeline"],
        "timeline_routings": ["logical_chunks", "physical_timeline"],
        "chunks": {"min": 1, "max": 16},
        "chunk_seconds": {"min": 4.0, "max": 15.0},
        "classify": lambda text: "timeline" if "[0-" in text else "fixed",
        "inspect": lambda text: {
            "preamble_present": False,
            "sections": [{"kind": "time"}] if "[0-" in text else [],
        },
        "logical_skeleton": lambda *, chunks, chunk_seconds: (
            f"fake-skeleton:{chunks}:{chunk_seconds}"
        ),
    }

    class FakeContinuum:
        H3_CONTINUUM_PROMPT_TRANSPORT_PROVIDER_V1 = provider

        @classmethod
        def INPUT_TYPES(cls):
            return {
                "required": {"sequence_prompt": ("STRING",)},
                "optional": {"managed_prompt_source_json": ("STRING", {"default": ""})},
            }

    fake_nodes = types.SimpleNamespace(
        NODE_CLASS_MAPPINGS={"H3 Continuum Production": FakeContinuum}
    )
    monkeypatch.setitem(sys.modules, "nodes", fake_nodes)
    return provider


def _add_descriptor(nodes, character, text, descriptor):
    first = nodes._get_state_manager_store().replace([character], 0)
    result = nodes._get_state_manager_store().update_prompt_document(
        character["id"],
        character["prompts"][0]["id"],
        "positive",
        "default",
        text,
        descriptor,
        first["revision"],
        "Positive",
    )
    return result


def test_legacy_interval_token_diagnostic_counts_inline_and_standalone_markers(bridge):
    text = "Shared [0-7s] ONE\n[7-14s]\nTWO"
    assert bridge._legacy_interval_token_count(text) == 2
    assert bridge._legacy_interval_token_count("ordinary fixed prompt") == 0


def test_provider_support_rejects_noncanonical_or_coerced_prompt_documents(
    bridge, monkeypatch
):
    provider = _install_fake_continuum_provider(monkeypatch)
    valid = {
        "schema_version": 1,
        "format": "timeline",
        "routing": "logical_chunks",
        "geometry": {"chunks": 2, "chunk_seconds": "5"},
    }
    assert bridge._document_supported_by_provider(valid, provider) is True

    for malformed in [
        {**valid, "schema_version": "1"},
        {**valid, "geometry": {"chunks": "2", "chunk_seconds": "5"}},
        {**valid, "geometry": {"chunks": 2, "chunk_seconds": 5}},
        {**valid, "geometry": {"chunks": 2, "chunk_seconds": "5.000"}},
    ]:
        assert bridge._document_supported_by_provider(malformed, provider) is False


def test_provider_preview_and_skeleton_delegate_without_private_error_text(
    bridge, monkeypatch
):
    provider = _install_fake_continuum_provider(monkeypatch)

    capabilities = bridge.prompt_transport_provider_capabilities()
    assert capabilities["provider_version"] == 1
    assert "classify" not in capabilities
    assert "inspect" not in capabilities
    assert "logical_skeleton" not in capabilities

    preview = bridge.prompt_transport_provider_preview("[0-5s]\nONE")
    assert preview == {
        "available": True,
        "valid": True,
        "classification": "timeline",
        "structure": {
            "preamble_present": False,
            "sections": [{"kind": "time"}],
        },
    }

    def invalid_inspect(_text):
        raise ValueError(
            "H3C-P001 line 1: invalid timeline header\n"
            "Source: PRIVATE_PROMPT_TEXT"
        )

    provider["inspect"] = invalid_inspect
    invalid = bridge.prompt_transport_provider_preview("PRIVATE_PROMPT_TEXT")
    assert invalid["available"] is True
    assert invalid["valid"] is False
    assert invalid["classification"] == "fixed"
    assert invalid["error"] == "H3C-P001 line 1: invalid timeline header"
    assert "PRIVATE_PROMPT_TEXT" not in invalid["error"]

    assert bridge.prompt_transport_logical_skeleton(3, "5") == {
        "available": True,
        "supported": True,
        "text": "fake-skeleton:3:5",
    }


def test_legacy_box_without_prompt_document_uses_request_local_inherit_document(
    bridge, monkeypatch
):
    provider = _install_fake_continuum_provider(monkeypatch)
    document, origin = bridge._transport_document_for_provider(None, provider)
    assert document == {"schema_version": 1, "format": "inherit"}
    assert origin == "legacy_absent"


def test_legacy_managed_impact_path_attaches_inherit_sidecar_without_persisting_descriptor(
    configured_nodes, bridge, monkeypatch
):
    nodes = configured_nodes
    _install_fake_continuum_provider(monkeypatch)
    text = "Shared. [0-7s] ONE [7-14s] TWO"
    character = _persistent_character(text)
    persisted = nodes._get_state_manager_store().replace([character], 0)
    payload = _prompt(nodes, character, mode="populate")
    payload["prompt"]["260"] = {
        "class_type": "H3 Continuum Production",
        "inputs": {
            "sequence_prompt": ["251", 0],
            "managed_prompt_source_json": "",
        },
    }

    bridge.materialize_state_manager_impact_prompts(
        payload,
        resolve_payload=nodes._resolve_dora_state_payload,
        resolve_snapshot=nodes._resolve_dora_state_payload_snapshot,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box,
        ordering_verified=True,
    )

    sidecar = json.loads(payload["prompt"]["260"]["inputs"]["managed_prompt_source_json"])
    assert sidecar["prompt_document"] == {"schema_version": 1, "format": "inherit"}
    assert sidecar["prompt_document_origin"] == "legacy_absent"
    assert sidecar["library_revision"] == persisted["revision"]

    # Compatibility is request-local. Existing libraries are not silently
    # rewritten just because a legacy prompt was queued.
    stored = nodes._get_state_manager_store().snapshot()
    box = stored["characters"][0]["prompts"][0]["text_boxes"][0]
    assert "prompt_document" not in box


def test_queue_snapshot_and_direct_continuum_sidecar_share_one_revision(
    configured_nodes, bridge, monkeypatch
):
    nodes = configured_nodes
    _install_fake_continuum_provider(monkeypatch)
    text = "Shared.\n\n[0-5s]\nONE\n\n[5-10s]\nTWO\n\n[10-15s]\nTHREE"
    character = _persistent_character(text)
    character["prompts"][0]["settings"] = {"seed": 77, "sampler": "keep"}
    character["prompts"][0]["reference_image"] = {
        "filename": "ref.png", "subfolder": "dora_state_manager", "type": "input"
    }
    descriptor = {
        "schema_version": 1,
        "format": "timeline",
        "routing": "logical_chunks",
        "geometry": {"chunks": 3, "chunk_seconds": "5"},
    }
    persisted = _add_descriptor(nodes, character, text, descriptor)

    payload = _prompt(nodes, character)
    payload["prompt"].pop("251")
    payload["prompt"]["249"]["inputs"]["ui_state_json"] = json.dumps({
        "__dsm_queue_snapshot_v1": {
            "version": 1,
            "library_revision": 9999,
            "character_id": "client",
            "prompt_id": "client",
            "payload": {"private": "untrusted"},
        }
    })
    payload["prompt"]["260"] = {
        "class_type": "H3 Continuum Production",
        "inputs": {
            "sequence_prompt": ["250", 0],
            "managed_prompt_source_json": "",
        },
    }

    changed = bridge.materialize_state_manager_impact_prompts(
        payload,
        resolve_payload=nodes._resolve_dora_state_payload,
        resolve_snapshot=nodes._resolve_dora_state_payload_snapshot,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box,
        ordering_verified=True,
    )

    assert changed >= 3
    manager_ui = json.loads(payload["prompt"]["249"]["inputs"]["ui_state_json"])
    frozen = manager_ui["__dsm_queue_snapshot_v1"]
    assert frozen["library_revision"] == persisted["library_revision"]
    assert frozen["character_id"] == character["id"]
    assert frozen["prompt_id"] == character["prompts"][0]["id"]
    assert "seed" not in frozen["payload"]["settings"]
    assert frozen["payload"]["settings"]["sampler"] == "keep"
    assert frozen["payload"]["reference_image"]["filename"] == "ref.png"
    assert "private" not in frozen["payload"]

    sidecar = json.loads(payload["prompt"]["260"]["inputs"]["managed_prompt_source_json"])
    assert sidecar["magic"] == "DSM_H3_PROMPT_SOURCE"
    assert sidecar["schema_version"] == 1
    assert sidecar["text"] == text
    assert sidecar["prompt_document"] == descriptor
    assert sidecar["library_revision"] == persisted["library_revision"]
    assert sidecar["binding"] == {
        "manager_node": "249",
        "text_node": "250",
        "impact_node": None,
        "role": "positive",
        "slot": "default",
    }
    assert sidecar["queue_contract"] == "ordered-impact-v1"


def test_two_managers_and_fanout_keep_managed_sidecars_bound_to_their_owners(
    configured_nodes, bridge, monkeypatch
):
    nodes = configured_nodes
    _install_fake_continuum_provider(monkeypatch)
    text_a = "[0-5s]\nALPHA"
    text_b = "[0-5s]\nBRAVO"
    character_a = _persistent_character(text_a)
    character_b = _persistent_character(text_b)
    store = nodes._get_state_manager_store()
    snapshot = store.replace([character_a, character_b], 0)
    descriptor = {
        "schema_version": 1,
        "format": "timeline",
        "routing": "logical_chunks",
        "geometry": {"chunks": 1, "chunk_seconds": "5"},
    }
    first = store.update_prompt_document(
        character_a["id"],
        character_a["prompts"][0]["id"],
        "positive",
        "default",
        text_a,
        descriptor,
        snapshot["revision"],
        "Positive",
    )
    store.update_prompt_document(
        character_b["id"],
        character_b["prompts"][0]["id"],
        "positive",
        "default",
        text_b,
        descriptor,
        first["library_revision"],
        "Positive",
    )

    payload = _prompt(nodes, character_a)
    payload["prompt"]["260"] = {
        "class_type": "H3 Continuum Production",
        "inputs": {"sequence_prompt": ["251", 0], "managed_prompt_source_json": ""},
    }
    payload["prompt"]["261"] = {
        "class_type": "H3 Continuum Production",
        "inputs": {"sequence_prompt": ["251", 0], "managed_prompt_source_json": ""},
    }
    payload["prompt"].update({
        "349": {
            "class_type": "State Manager",
            "inputs": {
                "state_json": json.dumps(nodes._state_manager_default_binding()),
                "ui_state_json": "",
                "selected_character_id": character_b["id"],
                "selected_prompt_id": character_b["prompts"][0]["id"],
            },
        },
        "350": {
            "class_type": "State Manager Text Box",
            "inputs": {
                "role": "positive",
                "text": "stale-b",
                "state_slot": "default",
                "state_control": ["349", 7],
            },
        },
        "351": {
            "class_type": "ImpactWildcardProcessor",
            "inputs": {
                "wildcard_text": ["350", 0],
                "populated_text": "stale-b-populated",
                "mode": "populate",
                "seed": 456,
            },
        },
        "360": {
            "class_type": "H3 Continuum Production",
            "inputs": {"sequence_prompt": ["351", 0], "managed_prompt_source_json": ""},
        },
    })

    bridge.materialize_state_manager_impact_prompts(
        payload,
        resolve_payload=nodes._resolve_dora_state_payload,
        resolve_snapshot=nodes._resolve_dora_state_payload_snapshot,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box,
        ordering_verified=True,
    )

    sidecar_a = json.loads(payload["prompt"]["260"]["inputs"]["managed_prompt_source_json"])
    sidecar_a_fanout = json.loads(payload["prompt"]["261"]["inputs"]["managed_prompt_source_json"])
    sidecar_b = json.loads(payload["prompt"]["360"]["inputs"]["managed_prompt_source_json"])
    assert sidecar_a == sidecar_a_fanout
    assert sidecar_a["text"] == text_a
    assert sidecar_a["binding"]["manager_node"] == "249"
    assert sidecar_a["binding"]["text_node"] == "250"
    assert sidecar_a["binding"]["impact_node"] == "251"
    assert sidecar_b["text"] == text_b
    assert sidecar_b["binding"]["manager_node"] == "349"
    assert sidecar_b["binding"]["text_node"] == "350"
    assert sidecar_b["binding"]["impact_node"] == "351"
    assert sidecar_a["raw_text_sha256"] != sidecar_b["raw_text_sha256"]
    assert payload["prompt"]["251"]["inputs"]["wildcard_text"] == text_a
    assert payload["prompt"]["351"]["inputs"]["wildcard_text"] == text_b


def test_impact_to_continuum_sidecar_proves_exact_output_zero_path(
    configured_nodes, bridge, monkeypatch
):
    nodes = configured_nodes
    _install_fake_continuum_provider(monkeypatch)
    text = "Shared.\n\n[0-5s]\nONE\n\n[5-10s]\nTWO\n\n[10-15s]\nTHREE"
    character = _persistent_character(text)
    descriptor = {
        "schema_version": 1,
        "format": "timeline",
        "routing": "logical_chunks",
        "geometry": {"chunks": 3, "chunk_seconds": "5"},
    }
    persisted = _add_descriptor(nodes, character, text, descriptor)
    payload = _prompt(nodes, character, mode="populate")
    payload["prompt"]["260"] = {
        "class_type": "H3 Continuum Production",
        "inputs": {
            "sequence_prompt": ["251", 0],
            "managed_prompt_source_json": "",
        },
    }

    bridge.materialize_state_manager_impact_prompts(
        payload,
        resolve_payload=nodes._resolve_dora_state_payload,
        resolve_snapshot=nodes._resolve_dora_state_payload_snapshot,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box,
        ordering_verified=True,
    )

    assert payload["prompt"]["251"]["inputs"]["wildcard_text"] == text
    assert payload["prompt"]["251"]["inputs"]["populated_text"] == text
    assert payload["prompt"]["251"]["inputs"]["mode"] == "populate"
    assert payload["prompt"]["251"]["inputs"]["seed"] == 123
    sidecar = json.loads(payload["prompt"]["260"]["inputs"]["managed_prompt_source_json"])
    assert sidecar["binding"]["impact_node"] == "251"
    assert sidecar["library_revision"] == persisted["library_revision"]


def test_impact_wildcard_encode_string_output_is_not_claimed_as_processor_transport(
    configured_nodes, bridge, monkeypatch
):
    nodes = configured_nodes
    _install_fake_continuum_provider(monkeypatch)
    text = "[0-5s]\nONE"
    character = _persistent_character(text)
    _add_descriptor(
        nodes,
        character,
        text,
        {
            "schema_version": 1,
            "format": "timeline",
            "routing": "logical_chunks",
            "geometry": {"chunks": 1, "chunk_seconds": "5"},
        },
    )
    payload = _prompt(nodes, character, impact_class="ImpactWildcardEncode")
    payload["prompt"]["260"] = {
        "class_type": "H3 Continuum Production",
        "inputs": {
            # ImpactWildcardEncode's STRING result is output 3. The managed
            # transport contract deliberately supports Processor output 0 only.
            "sequence_prompt": ["251", 3],
            "managed_prompt_source_json": "",
        },
    }

    bridge.materialize_state_manager_impact_prompts(
        payload,
        resolve_payload=nodes._resolve_dora_state_payload,
        resolve_snapshot=nodes._resolve_dora_state_payload_snapshot,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box,
        ordering_verified=True,
    )

    assert payload["prompt"]["251"]["inputs"]["wildcard_text"] == text
    assert payload["prompt"]["251"]["inputs"]["populated_text"] == text
    assert payload["prompt"]["260"]["inputs"]["managed_prompt_source_json"] == ""


def test_impact_wildcard_encode_output_zero_is_not_claimed_as_processor_transport(
    configured_nodes, bridge, monkeypatch
):
    nodes = configured_nodes
    _install_fake_continuum_provider(monkeypatch)
    text = "[0-5s]\nONE"
    character = _persistent_character(text)
    _add_descriptor(
        nodes,
        character,
        text,
        {
            "schema_version": 1,
            "format": "timeline",
            "routing": "logical_chunks",
            "geometry": {"chunks": 1, "chunk_seconds": "5"},
        },
    )
    payload = _prompt(nodes, character, impact_class="ImpactWildcardEncode")
    payload["prompt"]["260"] = {
        "class_type": "H3 Continuum Production",
        "inputs": {
            # Output 0 on ImpactWildcardEncode is MODEL, not the Processor STRING.
            # A malformed graph must not acquire managed STRING provenance merely
            # because its source node is Impact-owned.
            "sequence_prompt": ["251", 0],
            "managed_prompt_source_json": "",
        },
    }

    bridge.materialize_state_manager_impact_prompts(
        payload,
        resolve_payload=nodes._resolve_dora_state_payload,
        resolve_snapshot=nodes._resolve_dora_state_payload_snapshot,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box,
        ordering_verified=True,
    )

    assert payload["prompt"]["251"]["inputs"]["wildcard_text"] == text
    assert payload["prompt"]["251"]["inputs"]["populated_text"] == text
    assert payload["prompt"]["260"]["inputs"]["managed_prompt_source_json"] == ""


def test_transport_receipts_are_bounded_and_do_not_log_prompt_text(
    configured_nodes, bridge, monkeypatch, caplog
):
    nodes = configured_nodes
    _install_fake_continuum_provider(monkeypatch)
    text = (
        "PRIVATE_SHARED_SENTINEL\n\n"
        "[0-5s]\nPRIVATE_ONE_SENTINEL"
    )
    character = _persistent_character(text)
    descriptor = {
        "schema_version": 1,
        "format": "timeline",
        "routing": "logical_chunks",
        "geometry": {"chunks": 1, "chunk_seconds": "5"},
    }
    persisted = _add_descriptor(nodes, character, text, descriptor)
    payload = _prompt(nodes, character, mode="populate")
    submitted_populated = "PRIVATE_STALE_POPULATED_SENTINEL"
    payload["prompt"]["251"]["inputs"]["populated_text"] = submitted_populated
    payload["prompt"]["260"] = {
        "class_type": "H3 Continuum Production",
        "inputs": {
            "sequence_prompt": ["251", 0],
            "managed_prompt_source_json": "",
        },
    }

    with caplog.at_level("INFO", logger=bridge.__name__):
        bridge.materialize_state_manager_impact_prompts(
            payload,
            resolve_payload=nodes._resolve_dora_state_payload,
            resolve_snapshot=nodes._resolve_dora_state_payload_snapshot,
            library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
            text_for_box=nodes._state_payload_text_for_box,
            ordering_verified=True,
        )

    messages = "\n".join(record.getMessage() for record in caplog.records if record.name == bridge.__name__)
    assert "managed prompt queue receipt transport=v1" in messages
    assert f"snapshot_revision={persisted['library_revision']}" in messages
    assert "format='timeline'" in messages
    assert "routing='logical_chunks'" in messages
    assert "ordering_verified=True" in messages
    assert "managed Impact edge receipt transport=v1" in messages
    assert "seed_provenance=literal" in messages
    assert "expansion_state=pending_native_populate" in messages
    assert (
        "submitted_populated_sha256="
        + __import__("hashlib").sha256(submitted_populated.encode("utf-8")).hexdigest()
    ) in messages
    assert "managed consumer sidecar receipt transport=v1" in messages
    assert "queue_contract=ordered-impact-v1" in messages
    assert "PRIVATE_SHARED_SENTINEL" not in messages
    assert "PRIVATE_ONE_SENTINEL" not in messages
    assert "PRIVATE_STALE_POPULATED_SENTINEL" not in messages


def test_unknown_transform_never_receives_or_forwards_managed_provenance(
    configured_nodes, bridge, monkeypatch
):
    nodes = configured_nodes
    _install_fake_continuum_provider(monkeypatch)
    text = "[0-5s]\nONE"
    character = _persistent_character(text)
    _add_descriptor(
        nodes,
        character,
        text,
        {
            "schema_version": 1,
            "format": "timeline",
            "routing": "logical_chunks",
            "geometry": {"chunks": 1, "chunk_seconds": "5"},
        },
    )
    payload = _prompt(nodes, character)
    payload["prompt"].pop("251")
    payload["prompt"]["255"] = {
        "class_type": "Unknown String Transform",
        "inputs": {"text": ["250", 0]},
    }
    payload["prompt"]["260"] = {
        "class_type": "H3 Continuum Production",
        "inputs": {
            "sequence_prompt": ["255", 0],
            "managed_prompt_source_json": "",
        },
    }

    bridge.materialize_state_manager_impact_prompts(
        payload,
        resolve_payload=nodes._resolve_dora_state_payload,
        resolve_snapshot=nodes._resolve_dora_state_payload_snapshot,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box,
        ordering_verified=True,
    )
    assert payload["prompt"]["260"]["inputs"]["managed_prompt_source_json"] == ""


def test_registered_handler_rolls_back_all_staged_mutations_on_late_failure(
    configured_nodes, bridge
):
    import copy

    nodes = configured_nodes
    character = _persistent_character("[0-5s]\nONE")
    nodes._get_state_manager_store().replace([character], 0)
    payload = _prompt(nodes, character)
    before = copy.deepcopy(payload)

    class Server:
        def __init__(self):
            self.on_prompt_handlers = []

        def add_on_prompt_handler(self, handler):
            self.on_prompt_handlers.append(handler)

    class PromptServer:
        instance = Server()

    def explode_after_snapshot(*_args):
        raise RuntimeError("late text resolution failure")

    bridge.register_prompt_bridge(
        PromptServer,
        resolve_payload=nodes._resolve_dora_state_payload,
        resolve_snapshot=nodes._resolve_dora_state_payload_snapshot,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=explode_after_snapshot,
    )
    result = PromptServer.instance.on_prompt_handlers[0](payload)

    assert result is payload
    assert payload == before
    assert "__dsm_queue_snapshot_v1" not in payload["prompt"]["249"]["inputs"]["ui_state_json"]


def test_ordered_transport_capability_tracks_verified_handler_surface(bridge):
    class FallbackServer:
        def __init__(self):
            self.handlers = []

        def add_on_prompt_handler(self, handler):
            self.handlers.append(handler)

    class FallbackPromptServer:
        instance = FallbackServer()

    bridge.register_prompt_bridge(
        FallbackPromptServer,
        resolve_payload=lambda *_args: {},
        library_user_from_ui_state=lambda _value: "default",
        text_for_box=lambda *_args: None,
    )
    assert bridge.prompt_transport_ordering_contract() is None

    class OrderedServer:
        def __init__(self):
            self.on_prompt_handlers = []

        def add_on_prompt_handler(self, handler):
            self.on_prompt_handlers.append(handler)

    class OrderedPromptServer:
        instance = OrderedServer()

    bridge.register_prompt_bridge(
        OrderedPromptServer,
        resolve_payload=lambda *_args: {},
        library_user_from_ui_state=lambda _value: "default",
        text_for_box=lambda *_args: None,
    )
    assert bridge.prompt_transport_ordering_contract() == "ordered-impact-v1"


def test_handler_order_receipt_is_bounded_and_names_handlers(bridge):
    handlers = []
    for index in range(40):
        def handler(value, _index=index):
            return value
        handler.__name__ = f"handler_{index}"
        handlers.append(handler)

    receipt = bridge._handler_order_receipt(handlers)
    assert receipt["count"] == 40
    assert len(receipt["shown"]) == 32
    assert receipt["truncated"] is True
    assert receipt["shown"][0]["name"].endswith("handler")


def test_handler_registration_remains_first_when_impact_registers_later(bridge):
    def impact_handler(value):
        return value

    class Server:
        def __init__(self):
            self.on_prompt_handlers = []

        def add_on_prompt_handler(self, handler):
            self.on_prompt_handlers.append(handler)

    class PromptServer:
        instance = Server()

    bridge.register_prompt_bridge(
        PromptServer,
        resolve_payload=lambda *_args: {},
        resolve_snapshot=lambda *_args: {
            "version": 1,
            "library_revision": 0,
            "character_id": "",
            "prompt_id": "",
            "payload": {},
        },
        library_user_from_ui_state=lambda _value: "default",
        text_for_box=lambda *_args: None,
    )
    owned = PromptServer.instance.on_prompt_handlers[0]
    PromptServer.instance.add_on_prompt_handler(impact_handler)

    assert PromptServer.instance.on_prompt_handlers == [owned, impact_handler]


def test_later_third_party_prepend_disables_ordered_sidecar_at_request_time(
    configured_nodes, bridge, monkeypatch
):
    nodes = configured_nodes
    _install_fake_continuum_provider(monkeypatch)
    text = "[0-5s]\nONE"
    character = _persistent_character(text)
    _add_descriptor(
        nodes,
        character,
        text,
        {
            "schema_version": 1,
            "format": "timeline",
            "routing": "logical_chunks",
            "geometry": {"chunks": 1, "chunk_seconds": "5"},
        },
    )
    payload = _prompt(nodes, character)
    payload["prompt"]["260"] = {
        "class_type": "H3 Continuum Production",
        "inputs": {
            "sequence_prompt": ["251", 0],
            "managed_prompt_source_json": "",
        },
    }

    class Server:
        def __init__(self):
            self.on_prompt_handlers = []

        def add_on_prompt_handler(self, handler):
            self.on_prompt_handlers.append(handler)

    class PromptServer:
        instance = Server()

    bridge.register_prompt_bridge(
        PromptServer,
        resolve_payload=nodes._resolve_dora_state_payload,
        resolve_snapshot=nodes._resolve_dora_state_payload_snapshot,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box,
    )
    owned = PromptServer.instance.on_prompt_handlers[0]
    assert bridge.prompt_transport_ordering_contract() == "ordered-impact-v1"

    def rogue_prepend(value):
        return value

    PromptServer.instance.on_prompt_handlers.insert(0, rogue_prepend)
    assert bridge.prompt_transport_ordering_contract() is None

    result = owned(payload)
    assert result["prompt"]["251"]["inputs"]["wildcard_text"] == text
    assert result["prompt"]["251"]["inputs"]["populated_text"] == text
    assert result["prompt"]["260"]["inputs"]["managed_prompt_source_json"] == ""


def test_handler_registration_prepends_without_reordering_other_handlers(bridge):
    calls = []

    def impact_handler(value):
        calls.append("impact")
        return value

    def other_handler(value):
        calls.append("other")
        return value

    class Server:
        def __init__(self):
            self.on_prompt_handlers = [impact_handler, other_handler]

        def add_on_prompt_handler(self, handler):
            self.on_prompt_handlers.append(handler)

    class PromptServer:
        instance = Server()

    bridge.register_prompt_bridge(
        PromptServer,
        resolve_payload=lambda *_args: {},
        resolve_snapshot=lambda *_args: {
            "version": 1,
            "library_revision": 0,
            "character_id": "",
            "prompt_id": "",
            "payload": {},
        },
        library_user_from_ui_state=lambda _value: "default",
        text_for_box=lambda *_args: None,
    )
    first_owned = PromptServer.instance.on_prompt_handlers[0]
    assert PromptServer.instance.on_prompt_handlers[1:] == [impact_handler, other_handler]

    bridge.register_prompt_bridge(
        PromptServer,
        resolve_payload=lambda *_args: {},
        resolve_snapshot=lambda *_args: {
            "version": 1,
            "library_revision": 0,
            "character_id": "",
            "prompt_id": "",
            "payload": {},
        },
        library_user_from_ui_state=lambda _value: "default",
        text_for_box=lambda *_args: None,
    )
    assert len(PromptServer.instance.on_prompt_handlers) == 3
    assert PromptServer.instance.on_prompt_handlers[0] is not first_owned
    assert PromptServer.instance.on_prompt_handlers[1:] == [impact_handler, other_handler]


def test_atomic_semantic_projection_and_queue_revision(bridge, configured_nodes):
    nodes = configured_nodes
    store = nodes._get_state_manager_store()
    character = _persistent_character("old")
    store.replace([character], 0)
    cid, pid = character["id"], character["prompts"][0]["id"]
    text = "😀 red __wave__"
    doc = dict(version=1, id="document", encoder={}, options={}, groups=[
        dict(id="g", name="color", enabled=True, color="#00ff00", overrides=dict(gain=2))],
        anchors=[dict(id="a", group="g", mode="selected", **{"from": 3, "to": 6})])

    def freeze(revision):
        payload = _prompt(nodes, character)
        graph = payload["prompt"]
        graph["250"]["inputs"]["semantic_snapshot"] = json.dumps({"revision": revision})
        graph["252"] = dict(class_type="Krea2SemanticTextEncode", inputs=dict(semantic_selection=["250", 1]))
        graph["253"] = dict(class_type="Krea2TokenGuidance", inputs=dict(semantic_policy=["250", 2]))
        bridge.materialize_state_manager_impact_prompts(
            payload, resolve_payload=nodes._resolve_dora_state_payload,
            resolve_snapshot=nodes._resolve_dora_state_payload_snapshot,
            library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
            text_for_box=nodes._state_payload_text_for_box, ordering_verified=True)
        assert graph["251"]["inputs"]["wildcard_text"] == text
        assert graph["250"]["inputs"] == dict(role="positive", state_slot="default", text=text)
        return graph["252"]["inputs"]["semantic_selection"], graph["253"]["inputs"]["semantic_policy"]

    def write(revision):
        store.update_prompt_text_box(cid, pid, "positive", "default", text, revision, semantic_document=doc)
        return freeze(revision+1)

    selection, policy = write(1)
    assert json.loads(selection)["groups"][0]["targets"] == [dict(start=2, end=5, mode="selected")]
    doc["groups"][0]["color"] = "#000000"
    assert write(2) == (selection, policy)
    doc["groups"][0]["overrides"]["gain"] = 4
    second, updated = write(3)
    assert second == selection and updated != policy
    assert json.loads(policy)["groups"][0]["overrides"]["gain"] == 2
    with pytest.raises(ValueError, match="changed after"):
        freeze(2)
    with pytest.raises(ValueError, match="compatible semantic"):
        store.update_prompt_text_box(cid, pid, "positive", "default", "other", 4)
    doc["anchors"][0]["from"] = 1
    with pytest.raises(ValueError, match="UTF-16"):
        bridge._semantic_projections(text, doc, {})


def test_semantic_snapshot_preserves_plain_text_box_link_and_checks_user(bridge):
    inputs = dict(role="positive", state_slot="default", text="red", state_control=["1", 7])
    graph = {"2": dict(class_type="State Manager Text Box", inputs=inputs)}
    managed = {"2": dict(role="positive", slot="default", library_user_id="alice",
                         snapshot=dict(library_revision=5, payload={"text_boxes": []}))}
    inputs["semantic_snapshot"] = json.dumps(dict(revision=5, user="bob"))
    with pytest.raises(ValueError, match="user changed"):
        bridge._freeze_semantic_inputs(graph, managed)
    inputs["semantic_snapshot"] = json.dumps(dict(revision=5, user="alice"))
    bridge._freeze_semantic_inputs(graph, managed)
    assert inputs == dict(role="positive", state_slot="default", text="red", state_control=["1", 7])


def test_expected_box_ignores_unrelated_revision_and_rejects_changed_content(bridge):
    box = dict(role="positive", slot="default", text="red", semantic_document=None)
    inputs = dict(role="positive", state_slot="default", text="red", state_control=["1", 7])
    graph = {"2": dict(class_type="State Manager Text Box", inputs=inputs)}
    managed = {"2": dict(role="positive", slot="default", library_user_id="alice",
                         snapshot=dict(library_revision=99, payload={"text_boxes": [box]}))}
    expected = dict(user="alice", expected_box=dict(text="red", semantic_document=None))
    inputs["semantic_snapshot"] = json.dumps(expected)
    bridge._freeze_semantic_inputs(graph, managed)
    assert "semantic_snapshot" not in inputs
    box["text"] = "blue"
    inputs["semantic_snapshot"] = json.dumps(expected)
    with pytest.raises(ValueError, match="Text Box changed"):
        bridge._freeze_semantic_inputs(graph, managed)


def test_policy_trial_changes_only_policy_projection(bridge):
    doc = dict(version=1, id="doc", encoder={}, options={}, groups=[
        dict(id="g", name="color", enabled=True, color="#00ff00", overrides=dict(gain=2))],
        anchors=[dict(id="a", group="g", mode="selected", **{"from": 0, "to": 3})])
    original_selection, original_policy = bridge._semantic_projections("red", doc, {})
    trial = dict(groups=[dict(id="g", enabled=False, overrides=dict(gain=4))],
                 options={}, include_inline=False)
    selection, policy = bridge._semantic_projections("red", doc, {}, trial)
    assert selection == original_selection
    assert policy != original_policy
    assert json.loads(policy)["groups"][0]["enabled"] is False
    assert doc["groups"][0]["enabled"] is True
    trial["groups"][0]["id"] = "foreign"
    with pytest.raises(ValueError, match="another semantic document"):
        bridge._semantic_projections("red", doc, {}, trial)


def test_registered_semantic_failure_rejects_all_output_branches(configured_nodes, bridge):
    nodes = configured_nodes
    character = _persistent_character("red")
    nodes._get_state_manager_store().replace([character], 0)
    payload = _prompt(nodes, character)
    payload["prompt"]["250"]["inputs"]["semantic_snapshot"] = json.dumps(dict(revision=99))
    payload["prompt"]["900"] = dict(class_type="IndependentOutput", inputs={})
    payload["partial_execution_targets"] = ["900"]
    class Server:
        on_prompt_handlers = []
        def add_on_prompt_handler(self, handler):
            self.on_prompt_handlers.append(handler)
    class PromptServer:
        instance = Server()
    bridge.register_prompt_bridge(PromptServer,
        resolve_payload=nodes._resolve_dora_state_payload,
        resolve_snapshot=nodes._resolve_dora_state_payload_snapshot,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box)
    result = PromptServer.instance.on_prompt_handlers[0](payload)
    assert list(result["prompt"]) == ["250"]
    assert result["partial_execution_targets"] == ["250"]
    rejected = result["prompt"]["250"]
    assert rejected["class_type"] == "State Manager Semantic Queue Rejected"
    assert "changed after" in nodes.StateManagerSemanticQueueRejected.VALIDATE_INPUTS(**rejected["inputs"])
    assert "900" in payload["prompt"]


def test_linked_legacy_preset_projects_neutral_semantics_without_mutating_library(bridge):
    box = dict(role="positive", slot="default", text="legacy __wave__")
    snapshot = dict(library_revision=99, payload={"text_boxes": [box]})
    managed = {"2": dict(role="positive", slot="default", library_user_id="alice", snapshot=snapshot)}

    def make_graph(submitted):
        return {
            "2": dict(class_type="State Manager Text Box", inputs=dict(
                role="positive", state_slot="default", text=box["text"], state_control=["1", 7],
                semantic_snapshot=json.dumps(submitted))),
            "3": dict(class_type="Krea2SemanticTextEncode", inputs=dict(semantic_selection=["2", 1])),
            "4": dict(class_type="Krea2TokenGuidance", inputs=dict(semantic_policy=["2", 2])),
        }

    expected = dict(user="alice", expected_box=dict(text=box["text"], semantic_document=None),
                    workflow=dict(enabled=True))
    graph = make_graph(expected)
    bridge._freeze_semantic_inputs(graph, managed)
    selection = json.loads(graph["3"]["inputs"]["semantic_selection"])
    policy = json.loads(graph["4"]["inputs"]["semantic_policy"])
    assert selection == dict(version=1, kind="selection", template=box["text"], options={}, groups=[])
    assert policy == dict(version=1, kind="policy", selection=selection, groups=[],
                          include_inline=False, options=dict(enabled=False))
    assert graph["2"]["inputs"] == dict(role="positive", state_slot="default", text=box["text"])
    assert "semantic_document" not in box

    with pytest.raises(ValueError, match="Temporary policy requires"):
        bridge._freeze_semantic_inputs(make_graph({**expected, "trial_policy": {}}), managed)
    with pytest.raises(ValueError, match="Text Box changed"):
        bridge._freeze_semantic_inputs(make_graph({**expected, "expected_box": dict(
            text="old", semantic_document=None)}), managed)

    graph = make_graph({})
    snapshot["payload"]["text_boxes"] = []
    with pytest.raises(ValueError, match="no exact semantic Text Box slot"):
        bridge._freeze_semantic_inputs(graph, managed)

    graph = make_graph(dict(document=None))
    del graph["2"]["inputs"]["state_control"]
    bridge._freeze_semantic_inputs(graph, {})
    assert json.loads(graph["4"]["inputs"]["semantic_policy"]) == policy
    graph = make_graph({})
    del graph["2"]["inputs"]["state_control"]
    with pytest.raises(ValueError, match="snapshot is missing"):
        bridge._freeze_semantic_inputs(graph, {})


def test_store_backed_semantic_legacy_semantic_switch(bridge, configured_nodes):
    nodes = configured_nodes
    store = nodes._get_state_manager_store()
    text_a, text_b = "red", "legacy __wave__"
    character = _persistent_character(text_a)
    legacy = _persistent_character(text_b)["prompts"][0]
    character["prompts"].append(legacy)
    store.replace([character], 0)
    cid, aid = character["id"], character["prompts"][0]["id"]
    doc = dict(version=1, id="doc", encoder={}, options={}, groups=[
        dict(id="g", name="color", enabled=True, color="#00ff00", overrides=dict(gain=2))],
        anchors=[dict(id="a", group="g", mode="selected", **{"from": 0, "to": 3})])
    store.update_prompt_text_box(cid, aid, "positive", "default", text_a, 1, semantic_document=doc)

    def freeze(pid, text, document):
        payload = _prompt(nodes, character)
        graph = payload["prompt"]
        graph["249"]["inputs"]["selected_prompt_id"] = pid
        graph["250"]["inputs"]["semantic_snapshot"] = json.dumps(
            dict(expected_box=dict(text=text, semantic_document=document)))
        graph["252"] = dict(class_type="Krea2SemanticTextEncode", inputs=dict(semantic_selection=["250", 1]))
        graph["253"] = dict(class_type="Krea2TokenGuidance", inputs=dict(semantic_policy=["250", 2]))
        bridge.materialize_state_manager_impact_prompts(
            payload, resolve_payload=nodes._resolve_dora_state_payload,
            resolve_snapshot=nodes._resolve_dora_state_payload_snapshot,
            library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
            text_for_box=nodes._state_payload_text_for_box, ordering_verified=True)
        assert graph["250"]["inputs"]["text"] == text
        assert graph["251"]["inputs"]["wildcard_text"] == text
        return (json.loads(graph["252"]["inputs"]["semantic_selection"]),
                json.loads(graph["253"]["inputs"]["semantic_policy"]))

    a = freeze(aid, text_a, doc)
    assert a[1]["groups"][0]["overrides"] == {"gain": 2}
    b = freeze(legacy["id"], text_b, None)
    assert b[0]["groups"] == b[1]["groups"] == []
    assert b[1]["options"] == {"enabled": False}
    assert b[1]["include_inline"] is False
    assert freeze(aid, text_a, doc) == a
