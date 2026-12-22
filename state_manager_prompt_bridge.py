import copy
import hashlib
import json
import logging
import re
from typing import Any, Callable, Dict, Optional

from .state_manager_prompt_document import normalize_prompt_document
from .state_manager_semantic_document import semantic_positions


_LOG = logging.getLogger(__name__)

_PROMPT_BRIDGE_ORDERING_VERIFIED = False
_PROMPT_BRIDGE_SERVER: Any = None
_PROMPT_BRIDGE_HANDLER: Any = None

_MANAGER_CLASSES = {"State Manager", "DoRA State Manager", "StateManager"}
_TEXT_BOX_CLASSES = {"State Manager Text Box", "StateManagerTextBox"}
_LOADER_CLASSES = {"DoRA Power LoRA Loader"}
# Loader inputs fed by State Manager outputs: state_control (7) and dora_state (0).
_LOADER_STATE_INPUTS = {"state_control": 7, "dora_state": 0}
_LOADER_STATE_SOURCE_KEY = "__dsm_loader_state_source_v1"
_IMPACT_CLASSES = {"ImpactWildcardProcessor", "ImpactWildcardEncode"}
_IMPACT_PROCESSOR_CLASSES = {"ImpactWildcardProcessor"}
_TIMELINE_HEADER = re.compile(r"(?m)^\s*\[[0-9]+(?:\.[0-9]+)?-[0-9]+(?:\.[0-9]+)?s\]\s*$")
_LEGACY_INTERVAL_TOKEN = re.compile(
    r"\[\s*\d+(?:\.\d+)?\s*(?:s|sec|seconds)?\s*[-–—]\s*"
    r"\d+(?:\.\d+)?\s*(?:s|sec|seconds)?\s*\]",
    re.IGNORECASE,
)


def _prompt_nodes(json_data: Any) -> Dict[str, Dict[str, Any]]:
    if not isinstance(json_data, dict):
        return {}
    prompt = json_data.get("prompt")
    return prompt if isinstance(prompt, dict) else {}


def _node(prompt: Dict[str, Dict[str, Any]], node_id: Any) -> Optional[Dict[str, Any]]:
    value = prompt.get(str(node_id))
    return value if isinstance(value, dict) else None


def _inputs(node: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(node, dict):
        return None
    value = node.get("inputs")
    return value if isinstance(value, dict) else None


def _link_source(value: Any) -> Optional[str]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    source = value[0]
    if source is None:
        return None
    return str(source)


def _queued_runtime_selection(
    ui_state_json: Any,
    fallback_character_id: Any,
    fallback_prompt_id: Any,
) -> tuple[str, str, str]:
    """Return the exact request-local selection when the frontend supplied it."""
    parsed: Dict[str, Any] = {}
    if isinstance(ui_state_json, dict):
        parsed = ui_state_json
    elif isinstance(ui_state_json, str) and ui_state_json.strip():
        try:
            value = json.loads(ui_state_json)
        except (TypeError, ValueError, json.JSONDecodeError):
            value = {}
        if isinstance(value, dict):
            parsed = value

    queued_character = str(parsed.get("__dsm_queued_runtime_character_id", "") or "")
    queued_prompt = str(parsed.get("__dsm_queued_runtime_prompt_id", "") or "")
    if queued_character and queued_prompt:
        return queued_character, queued_prompt, "queue_metadata"
    return str(fallback_character_id or ""), str(fallback_prompt_id or ""), "manager_inputs"


def _queued_frontend_contract(ui_state_json: Any) -> tuple[int, str]:
    parsed: Dict[str, Any] = {}
    if isinstance(ui_state_json, dict):
        parsed = ui_state_json
    elif isinstance(ui_state_json, str) and ui_state_json.strip():
        try:
            value = json.loads(ui_state_json)
        except (TypeError, ValueError, json.JSONDecodeError):
            value = {}
        if isinstance(value, dict):
            parsed = value
    try:
        version = int(parsed.get("__dsm_frontend_prompt_contract_version", 0) or 0)
    except (TypeError, ValueError):
        version = 0
    revision = str(parsed.get("__dsm_frontend_prompt_contract_revision", "") or "")
    return version, revision


def _text_fingerprint(value: Any) -> tuple[int, bool, str]:
    text = str(value or "")
    return (
        len(text),
        bool(_TIMELINE_HEADER.search(text)),
        hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def _legacy_interval_token_count(value: Any) -> int:
    return len(_LEGACY_INTERVAL_TOKEN.findall(str(value or "")))


def _literal_text_sha256(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _input_provenance(value: Any) -> str:
    source_id, output_index = _link(value)
    if source_id is not None:
        return f"link:{source_id}:{output_index}"
    if value is None:
        return "missing"
    return "literal"


def _impact_expansion_state(mode: Any) -> str:
    value = str(mode or "").strip().lower()
    if value == "populate":
        return "pending_native_populate"
    if value in {"fixed", "reproduce"}:
        return "native_queue_skip"
    return "unknown"


def _receipt_document_field(document: Any, field: str) -> Optional[str]:
    if not isinstance(document, dict):
        return None
    value = document.get(field)
    allowed = {
        "format": {"inherit", "fixed", "list", "timeline"},
        "routing": {"logical_chunks", "physical_timeline"},
    }.get(field, set())
    if value is None:
        return None
    text = str(value)
    return text if text in allowed else "other"


def _workflow(json_data: Any) -> Dict[str, Any]:
    if not isinstance(json_data, dict):
        return {}
    extra = json_data.get("extra_data")
    if not isinstance(extra, dict):
        return {}
    pnginfo = extra.get("extra_pnginfo")
    if not isinstance(pnginfo, dict):
        return {}
    workflow = pnginfo.get("workflow")
    return workflow if isinstance(workflow, dict) else {}


def _workflow_input_source(
    json_data: Any,
    node_id: Any,
    input_name: str,
) -> tuple[Optional[str], Optional[int]]:
    workflow = _workflow(json_data)
    nodes = workflow.get("nodes")
    links = workflow.get("links")
    if not isinstance(nodes, list) or not isinstance(links, list):
        return None, None

    workflow_node = next(
        (
            item
            for item in nodes
            if isinstance(item, dict) and str(item.get("id")) == str(node_id)
        ),
        None,
    )
    if not isinstance(workflow_node, dict):
        return None, None

    inputs = workflow_node.get("inputs")
    if not isinstance(inputs, list):
        return None, None
    input_entry = next(
        (
            item
            for item in inputs
            if isinstance(item, dict) and str(item.get("name", "")) == str(input_name)
        ),
        None,
    )
    if not isinstance(input_entry, dict):
        return None, None

    link_id = input_entry.get("link")
    if link_id is None:
        return None, None
    for row in links:
        if not isinstance(row, (list, tuple)) or len(row) < 5:
            continue
        if str(row[0]) != str(link_id):
            continue
        if str(row[3]) != str(node_id):
            continue
        try:
            origin_slot = int(row[2])
        except (TypeError, ValueError):
            return None, None
        return str(row[1]), origin_slot
    return None, None


def _link(value: Any) -> tuple[Optional[str], Optional[int]]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None, None
    try:
        output = int(value[1])
    except (TypeError, ValueError):
        return None, None
    return str(value[0]), output


def _box_from_payload(payload: Any, role: Any, slot: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return None
    wanted_role = str(role or "positive")
    wanted_slot = str(slot or "default")
    boxes = payload.get("text_boxes")
    if not isinstance(boxes, list):
        return None
    for box in boxes:
        if (
            isinstance(box, dict)
            and str(box.get("role", "")) == wanted_role
            and str(box.get("slot", "default")) == wanted_slot
        ):
            return box
    return None


def _parse_ui_state(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            parsed = {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


def _discard_queue_snapshot(manager_inputs: Dict[str, Any]) -> bool:
    """Remove an untrusted client-supplied reserved queue snapshot."""
    ui_state = _parse_ui_state(manager_inputs.get("ui_state_json", ""))
    if "__dsm_queue_snapshot_v1" not in ui_state:
        return False
    ui_state.pop("__dsm_queue_snapshot_v1", None)
    manager_inputs["ui_state_json"] = json.dumps(
        ui_state,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return True


def _install_queue_snapshot(manager_inputs: Dict[str, Any], snapshot: Dict[str, Any]) -> None:
    ui_state = _parse_ui_state(manager_inputs.get("ui_state_json", ""))
    # The reserved snapshot is server-owned. Never trust a client copy.
    ui_state.pop("__dsm_queue_snapshot_v1", None)
    ui_state["__dsm_queue_snapshot_v1"] = {
        "version": 1,
        "library_revision": int(snapshot["library_revision"]),
        "character_id": str(snapshot["character_id"]),
        "prompt_id": str(snapshot["prompt_id"]),
        "payload": snapshot["payload"],
    }
    manager_inputs["ui_state_json"] = json.dumps(
        ui_state,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _mark_queue_snapshot_loader_state(manager_inputs: Dict[str, Any]) -> None:
    # StateManager.VALIDATE_INPUTS rejects the prompt if this manager stops
    # running from the snapshot its loaders were given.
    ui_state = _parse_ui_state(manager_inputs.get("ui_state_json", ""))
    ui_state["__dsm_queue_snapshot_v1"]["loader_state"] = True
    manager_inputs["ui_state_json"] = json.dumps(
        ui_state,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _restore_loader_state_links(prompt: Dict[str, Dict[str, Any]], loader_inputs: Dict[str, Any]) -> int:
    """Turn state inputs this bridge replaced in an earlier submission back into links."""
    restored = 0
    for input_name, manager_output in _LOADER_STATE_INPUTS.items():
        value = loader_inputs.get(input_name)
        source = value.get(_LOADER_STATE_SOURCE_KEY) if isinstance(value, dict) else None
        if not isinstance(source, dict) or source.get("output") != manager_output:
            continue
        manager_id = str(source.get("node", ""))
        manager = _node(prompt, manager_id)
        if manager is None or str(manager.get("class_type", "")) not in _MANAGER_CLASSES:
            continue
        loader_inputs[input_name] = [manager_id, manager_output]
        restored += 1
    return restored


def _continuum_provider(class_type: Any) -> Optional[Dict[str, Any]]:
    """Discover the public provider only through ComfyUI's registered node classes."""
    try:
        import nodes as comfy_nodes

        cls = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}).get(str(class_type))
        provider = getattr(cls, "H3_CONTINUUM_PROMPT_TRANSPORT_PROVIDER_V1", None)
        if not isinstance(provider, dict) or provider.get("provider_version") != 1:
            return None
        if not callable(provider.get("classify")) or not callable(provider.get("inspect")):
            return None
        input_types = cls.INPUT_TYPES()
        inputs = {}
        for section in ("required", "optional"):
            section_inputs = input_types.get(section)
            if isinstance(section_inputs, dict):
                inputs.update(section_inputs)
        if "sequence_prompt" not in inputs or "managed_prompt_source_json" not in inputs:
            return None
        chunks = provider.get("chunks")
        seconds = provider.get("chunk_seconds")
        if not isinstance(chunks, dict) or not isinstance(seconds, dict):
            return None
        return provider
    except Exception:
        return None


def _prompt_bridge_ordering_is_verified(
    server: Any = None,
    handler: Any = None,
) -> bool:
    active_server = _PROMPT_BRIDGE_SERVER if server is None else server
    active_handler = _PROMPT_BRIDGE_HANDLER if handler is None else handler
    handlers = getattr(active_server, "on_prompt_handlers", None)
    return bool(
        _PROMPT_BRIDGE_ORDERING_VERIFIED
        and isinstance(handlers, list)
        and handlers
        and handlers[0] is active_handler
    )


def prompt_transport_ordering_contract() -> Optional[str]:
    return "ordered-impact-v1" if _prompt_bridge_ordering_is_verified() else None


def _first_registered_continuum_provider() -> Optional[Dict[str, Any]]:
    try:
        import nodes as comfy_nodes

        for class_type in getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}):
            provider = _continuum_provider(class_type)
            if provider is not None:
                return provider
    except Exception:
        return None
    return None


def _bounded_provider_error(exc: BaseException, *, limit: int = 240) -> str:
    first_line = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    return first_line[: max(1, int(limit))]


def prompt_transport_provider_preview(text: Any) -> Dict[str, Any]:
    """Delegate text classification/structure inspection to Continuum provider v1."""
    provider = _first_registered_continuum_provider()
    if provider is None:
        return {"available": False, "valid": False}
    try:
        classification = str(provider["classify"](str(text)))
    except Exception as exc:
        return {
            "available": True,
            "valid": False,
            "error": _bounded_provider_error(exc),
        }
    try:
        structure = provider["inspect"](str(text))
        json_safe_structure = json.loads(
            json.dumps(structure, ensure_ascii=False, separators=(",", ":"))
        )
        return {
            "available": True,
            "valid": True,
            "classification": classification,
            "structure": json_safe_structure,
        }
    except Exception as exc:
        return {
            "available": True,
            "valid": False,
            "classification": classification,
            "error": _bounded_provider_error(exc),
        }


def prompt_transport_logical_skeleton(chunks: Any, chunk_seconds: Any) -> Dict[str, Any]:
    """Delegate canonical logical Timeline skeleton rendering to Continuum."""
    provider = _first_registered_continuum_provider()
    if provider is None:
        return {"available": False}
    renderer = provider.get("logical_skeleton")
    if not callable(renderer):
        return {"available": True, "supported": False}
    try:
        text = renderer(chunks=chunks, chunk_seconds=chunk_seconds)
        return {
            "available": True,
            "supported": True,
            "text": str(text),
        }
    except Exception as exc:
        return {
            "available": True,
            "supported": True,
            "error": _bounded_provider_error(exc),
        }


def prompt_transport_provider_capabilities() -> Optional[Dict[str, Any]]:
    """Return JSON-safe public capability data for the State Manager editor."""
    provider = _first_registered_continuum_provider()
    if provider is None:
        return None
    return {
        key: value
        for key, value in provider.items()
        if not callable(value)
        and isinstance(value, (str, int, float, bool, list, dict, type(None)))
    }


def _document_supported_by_provider(document: Any, provider: Dict[str, Any]) -> bool:
    if not isinstance(document, dict):
        return False
    try:
        normalized = normalize_prompt_document(document, preserve_future=False)
    except (TypeError, ValueError):
        return False
    # Current-schema sidecars are a strict wire contract. Persistence already
    # canonicalizes them, so accepting coercible/noncanonical shapes here would
    # only create a sidecar that Continuum must reject later.
    if normalized != document:
        return False
    if document.get("format") != "timeline" or document.get("routing") != "logical_chunks":
        return True
    geometry = document.get("geometry")
    if not isinstance(geometry, dict):
        return False
    try:
        chunks = geometry["chunks"]
        seconds = float(geometry["chunk_seconds"])
        chunk_range = provider["chunks"]
        seconds_range = provider["chunk_seconds"]
        return (
            int(chunk_range["min"]) <= chunks <= int(chunk_range["max"])
            and float(seconds_range["min"]) <= seconds <= float(seconds_range["max"])
        )
    except (KeyError, TypeError, ValueError):
        return False


def _transport_document_for_provider(
    document: Any,
    provider: Dict[str, Any],
) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Return the request-local transport document and its provenance.

    Existing State Manager libraries predate prompt_document metadata. Absence is
    therefore represented request-locally as an explicit inherit document so
    Continuum can apply its own parser to the authoritative text. This does not
    persist or infer a Timeline descriptor and does not override explicit
    Fixed/List/Timeline metadata.
    """
    if document is None:
        legacy = {"schema_version": 1, "format": "inherit"}
        if _document_supported_by_provider(legacy, provider):
            return legacy, "legacy_absent"
        return None, None
    if _document_supported_by_provider(document, provider):
        return dict(document), "persistent"
    return None, None


def _sidecar(
    *,
    text: str,
    prompt_document: Dict[str, Any],
    prompt_document_origin: str,
    snapshot: Dict[str, Any],
    manager_id: str,
    text_id: str,
    impact_id: Optional[str],
    role: str,
    slot: str,
) -> str:
    return json.dumps(
        {
            "magic": "DSM_H3_PROMPT_SOURCE",
            "schema_version": 1,
            "text": text,
            "prompt_document": prompt_document,
            "prompt_document_origin": str(prompt_document_origin),
            "raw_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "library_revision": int(snapshot["library_revision"]),
            "binding": {
                "manager_node": manager_id,
                "text_node": text_id,
                "impact_node": impact_id,
                "role": role,
                "slot": slot,
            },
            "queue_contract": "ordered-impact-v1",
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _semantic_projections(text, doc, workflow, trial=None):
    """Split the execution dependencies at queue time, before Comfy builds ancestor keys."""
    positions = semantic_positions(text, doc)
    if trial is not None:
        if (not isinstance(trial, dict) or set(trial) != {"groups", "options", "include_inline"}
                or not isinstance(trial["groups"], list) or not isinstance(trial["options"], dict)
                or type(trial["include_inline"]) is not bool):
            raise ValueError("Malformed temporary semantic policy")
        groups = {}
        for group in trial["groups"]:
            if (not isinstance(group, dict) or set(group) != {"id", "enabled", "overrides"}
                    or not isinstance(group["id"], str) or group["id"] in groups):
                raise ValueError("Malformed temporary semantic group")
            groups[group["id"]] = group
        if set(groups) != {group["id"] for group in doc["groups"]}:
            raise ValueError("Temporary policy belongs to another semantic document")
        doc = {**doc, "groups": [{**group, **groups[group["id"]]} for group in doc["groups"]],
               "options": trial["options"], "include_inline": trial["include_inline"]}
        semantic_positions(text, doc)
    targets = {group["id"]: [] for group in doc["groups"]}
    for anchor in doc["anchors"]:
        target = {"mode": anchor["mode"]}
        if "phrase" in anchor:
            target["phrase"] = anchor["phrase"]
        else:
            a, b = anchor["from"], anchor["to"]
            target.update(start=positions[a], end=positions[b])
        targets[anchor["group"]].append(target)
    encoder = doc["encoder"]
    edited = [name.strip() for name in str(encoder.get("counterfactual_groups") or "").split(",") if name.strip()]
    vacant = {group["name"] for group in doc["groups"] if not targets[group["id"]]}
    if vacant.intersection(edited):
        # An emptied group has nothing to edit in the counterfactual prompt. An
        # empty list means every group, so keep the names if none would remain.
        remaining = [name for name in edited if name not in vacant]
        if remaining:
            encoder = {**encoder, "counterfactual_groups": ",".join(remaining)}
    selection = dict(version=1, kind="selection", template=text, options=encoder, groups=[])
    policy = dict(version=1, kind="policy", selection=selection, groups=[],
                  include_inline=doc.get("include_inline", True), options={**doc["options"], **workflow})
    for group in doc["groups"]:
        if targets[group["id"]]:
            selection["groups"].append(dict(name=group["name"], targets=targets[group["id"]]))
            policy["groups"].append({key: group[key] for key in ("name", "enabled", "overrides")})
    return tuple(json.dumps(item, sort_keys=True, allow_nan=False) for item in (selection, policy))


def _freeze_semantic_inputs(prompt, managed):
    consumers = {}
    for node in prompt.values():
        inputs = _inputs(node) or {}
        for key, slot in (("semantic_selection", 1), ("semantic_policy", 2)):
            source, output = _link(inputs.get(key))
            if output == slot and (prompt.get(source) or {}).get("class_type") in _TEXT_BOX_CLASSES:
                consumers.setdefault(source, []).append((inputs, key, slot))
    for node_id, node in prompt.items():
        if node.get("class_type") not in _TEXT_BOX_CLASSES:
            continue
        inputs = _inputs(node)
        if not inputs or ("semantic_snapshot" not in inputs and node_id not in consumers):
            continue
        submitted = json.loads(inputs.get("semantic_snapshot", "{}"))
        info = managed.get(str(node_id))
        is_managed = "state_control" in inputs
        if is_managed:
            if info is None:
                raise ValueError("Cannot verify managed Text Box ownership")
            snapshot = info["snapshot"]
            if "user" in submitted and submitted["user"] != info["library_user_id"]:
                raise ValueError("State Manager user changed after queue preparation. Reload and retry.")
            box = _box_from_payload(snapshot["payload"], info["role"], info["slot"])
            doc = (box or {}).get("semantic_document")
            if "expected_box" in submitted:
                if box is None or submitted["expected_box"] != {"text": box.get("text", ""), "semantic_document": doc}:
                    raise ValueError("Semantic Text Box changed after queue preparation. Reload and retry.")
            elif "revision" in submitted and submitted["revision"] != snapshot["library_revision"]:
                raise ValueError("State Manager changed after queue preparation. Reload and retry.")
            if node_id in consumers:
                if box is None:
                    raise ValueError("Selected preset has no exact semantic Text Box slot")
                # Text and policy now refer to one immutable store read. Do not retain
                # unrelated manager settings and revisions in the text encoder key.
                del inputs["state_control"]
        else:
            doc = submitted.get("document")
        inputs.pop("semantic_snapshot", None)
        if node_id in consumers:
            if doc is None:
                # An exact text-only preset is a valid, neutral selection.
                # No prior document, manual semantic targets or policy trial
                # may leak into this request. Local callers must declare null.
                if not is_managed and "document" not in submitted:
                    raise ValueError("Local semantic Text Box snapshot is missing")
                if submitted.get("trial_policy") is not None:
                    raise ValueError("Temporary policy requires a saved semantic document")
                neutral = dict(version=1, id="text-only", groups=[], anchors=[],
                               encoder={}, options=dict(enabled=False), include_inline=False)
                parts = _semantic_projections(inputs["text"], neutral, {})
            else:
                parts = _semantic_projections(inputs["text"], doc, submitted.get("workflow", {}), submitted.get("trial_policy"))
            for dest, key, index in consumers[node_id]:
                dest[key] = parts[index - 1]


def materialize_state_manager_impact_prompts(
    json_data: Any,
    *,
    resolve_payload: Callable[[Any, Any, Any, Any], Dict[str, Any]],
    library_user_from_ui_state: Callable[[Any], str],
    text_for_box: Callable[[Optional[Dict[str, Any]], Any, Any], Optional[str]],
    resolve_snapshot: Optional[Callable[[Any, Any, Any, Any], Dict[str, Any]]] = None,
    loader_state_inputs: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
    ordering_verified: bool = True,
) -> int:
    """Freeze managed state once, materialize Impact input, and attach verified sidecars."""
    prompt = _prompt_nodes(json_data)
    if not prompt:
        return 0

    changed = 0
    snapshots: Dict[str, Dict[str, Any]] = {}
    loader_sources: Dict[str, Dict[str, Any]] = {}
    manager_context: Dict[str, Dict[str, Any]] = {}
    managed: Dict[str, Dict[str, Any]] = {}

    # Freeze every queued State Manager exactly once, independently of whether a
    # managed Text Box is present. The reserved UI-state field is server-owned:
    # discard any submitted copy before resolving the authoritative snapshot.
    for manager_id, manager_node in prompt.items():
        manager_id = str(manager_id)
        if str(manager_node.get("class_type", "")) not in _MANAGER_CLASSES:
            continue
        manager_inputs = _inputs(manager_node)
        if manager_inputs is None:
            continue
        if _discard_queue_snapshot(manager_inputs):
            changed += 1
        ui_state_json = manager_inputs.get("ui_state_json", "")
        library_user_id = library_user_from_ui_state(ui_state_json)
        selected_character_id, selected_prompt_id, selection_source = _queued_runtime_selection(
            ui_state_json,
            manager_inputs.get("selected_character_id", ""),
            manager_inputs.get("selected_prompt_id", ""),
        )
        manager_context[manager_id] = {
            "inputs": manager_inputs,
            "library_user_id": library_user_id,
            "selected_character_id": selected_character_id,
            "selected_prompt_id": selected_prompt_id,
            "selection_source": selection_source,
        }
        try:
            if resolve_snapshot is not None:
                snapshot = resolve_snapshot(
                    manager_inputs.get("state_json", ""),
                    selected_character_id,
                    selected_prompt_id,
                    library_user_id,
                )
            else:
                payload = resolve_payload(
                    manager_inputs.get("state_json", ""),
                    selected_character_id,
                    selected_prompt_id,
                    library_user_id,
                )
                snapshot = {
                    "version": 1,
                    "library_revision": -1,
                    "character_id": selected_character_id,
                    "prompt_id": selected_prompt_id,
                    "payload": payload,
                }
            if not isinstance(snapshot, dict) or not isinstance(snapshot.get("payload"), dict):
                raise ValueError("invalid State Manager queue snapshot")
            snapshots[manager_id] = snapshot
            if int(snapshot.get("library_revision", -1)) >= 0:
                _install_queue_snapshot(manager_inputs, snapshot)
                changed += 1
                # StateManager.resolve_state runs from the installed snapshot only
                # when its selection inputs name the snapshot's preset.
                if (
                    str(snapshot["character_id"]) == str(manager_inputs.get("selected_character_id") or "")
                    and str(snapshot["prompt_id"]) == str(manager_inputs.get("selected_prompt_id") or "")
                ):
                    loader_sources[manager_id] = snapshot["payload"]
        except Exception:
            _LOG.exception(
                "[State Manager] backend prompt bridge could not freeze manager=%s",
                manager_id,
            )

    # A DoRA loader reads only its own slot's stack from a State Manager. Replace
    # its links to a frozen manager with that part of the snapshot, so prompt,
    # settings, other slots and library revisions stay out of the loader's
    # execution-cache signature. Replacements name their manager link and are
    # turned back into it on every submission, so a resubmitted prompt resolves
    # manager and loaders from one current snapshot.
    frozen_managers = set()
    for loader_id, loader_node in prompt.items():
        if str(loader_node.get("class_type", "")) not in _LOADER_CLASSES:
            continue
        loader_inputs = _inputs(loader_node)
        if loader_inputs is None:
            continue
        changed += _restore_loader_state_links(prompt, loader_inputs)
        if loader_state_inputs is None:
            continue
        literal_inputs: Dict[str, Any] = {}
        linked_managers: Optional[Dict[str, str]] = {}
        for input_name, value in loader_inputs.items():
            if input_name in ("model", "clip"):
                continue
            manager_id, output_index = _link(value)
            if manager_id is None:
                literal_inputs[input_name] = value
            elif manager_id in loader_sources and _LOADER_STATE_INPUTS.get(input_name) == output_index:
                linked_managers[input_name] = manager_id
            else:
                # Any other runtime-resolved input (a linked state_slot, a state
                # input from an unfrozen source) keeps the original graph.
                linked_managers = None
                break
        if not linked_managers:
            continue
        try:
            replacements = loader_state_inputs(
                literal_inputs,
                {input_name: loader_sources[manager_id] for input_name, manager_id in linked_managers.items()},
            )
        except Exception:
            _LOG.exception("[State Manager] keeping State Manager links of DoRA loader=%s", loader_id)
            continue
        if replacements is None:
            continue
        for input_name, replacement in replacements.items():
            manager_id = linked_managers[input_name]
            loader_inputs[input_name] = copy.deepcopy(dict(
                replacement,
                **{_LOADER_STATE_SOURCE_KEY: {"node": manager_id, "output": _LOADER_STATE_INPUTS[input_name]}},
            ))
            frozen_managers.add(manager_id)
            changed += 1
    for manager_id in frozen_managers:
        _mark_queue_snapshot_loader_state(_inputs(prompt[manager_id]))

    # Materialize each managed Text Box from its owning manager's frozen payload.
    # This makes fan-out deterministic and keeps text/settings/references on one
    # library revision for the complete queued request.
    for text_id, text_node in prompt.items():
        text_id = str(text_id)
        if str(text_node.get("class_type", "")) not in _TEXT_BOX_CLASSES:
            continue
        text_inputs = _inputs(text_node)
        if text_inputs is None:
            continue
        manager_id, manager_output = _link(text_inputs.get("state_control"))
        if manager_id is None or manager_output != 7:
            continue
        context = manager_context.get(manager_id)
        snapshot = snapshots.get(manager_id)
        if context is None or snapshot is None:
            continue

        payload = snapshot["payload"]
        role = str(text_inputs.get("role", "positive"))
        slot = str(text_inputs.get("state_slot", "default"))
        controlled_text = text_for_box(payload, role, slot)
        if controlled_text is None:
            continue
        effective_text = str(controlled_text)
        queued_text = text_inputs.get("text")
        queued_matches_persistent = isinstance(queued_text, str) and queued_text == effective_text
        if queued_text != effective_text:
            text_inputs["text"] = effective_text
            changed += 1
        box = _box_from_payload(payload, role, slot)
        prompt_document = box.get("prompt_document") if isinstance(box, dict) else None
        managed[text_id] = {
            "manager_id": manager_id,
            "snapshot": snapshot,
            "text": effective_text,
            "prompt_document": prompt_document,
            "role": role,
            "slot": slot,
            "selection_source": context["selection_source"],
            "library_user_id": context["library_user_id"],
        }

        frontend_contract_version, frontend_contract_revision = _queued_frontend_contract(
            context["inputs"].get("ui_state_json", "")
        )
        _chars, _timeline, raw_digest = _text_fingerprint(effective_text)
        document_format = _receipt_document_field(prompt_document, "format")
        document_routing = _receipt_document_field(prompt_document, "routing")
        _LOG.info(
            "[State Manager] managed prompt queue receipt transport=v1 contract=v5 "
            "frontend_contract=%d frontend_revision=%r manager=%s text_node=%s "
            "role=%r slot=%r selection_source=%s snapshot_revision=%d "
            "format=%r routing=%r ordering_verified=%s queued_match=%s legacy_interval_tokens=%d raw_sha256=%s",
            frontend_contract_version,
            frontend_contract_revision,
            manager_id,
            text_id,
            role,
            slot,
            context["selection_source"],
            int(snapshot.get("library_revision", -1)),
            document_format,
            document_routing,
            bool(ordering_verified),
            queued_matches_persistent,
            _legacy_interval_token_count(effective_text),
            raw_digest,
        )

    # Preserve native Impact semantics: both source widgets are made authoritative,
    # but mode and seed remain untouched for Impact's own handler/execution.
    impact_sources: Dict[str, Dict[str, Any]] = {}
    for impact_id, impact_node in prompt.items():
        impact_id = str(impact_id)
        if str(impact_node.get("class_type", "")) not in _IMPACT_CLASSES:
            continue
        impact_inputs = _inputs(impact_node)
        if impact_inputs is None:
            continue
        source_id, output_index = _link(impact_inputs.get("wildcard_text"))
        if source_id is None:
            source_id, output_index = _workflow_input_source(
                json_data,
                impact_id,
                "wildcard_text",
            )
        if output_index not in (None, 0) or source_id not in managed:
            continue
        info = managed[source_id]
        effective_text = info["text"]
        submitted_populated_sha256 = _literal_text_sha256(impact_inputs.get("populated_text"))
        seed_provenance = _input_provenance(impact_inputs.get("seed"))
        impact_mode = impact_inputs.get("mode")
        expansion_state = _impact_expansion_state(impact_mode)
        impact_changed = False
        for key in ("wildcard_text", "populated_text"):
            if impact_inputs.get(key) != effective_text:
                impact_inputs[key] = effective_text
                changed += 1
                impact_changed = True
        impact_sources[impact_id] = {
            **info,
            "text_id": source_id,
            "impact_class": str(impact_node.get("class_type", "")),
        }

        frontend_contract_version, frontend_contract_revision = _queued_frontend_contract(
            _inputs(_node(prompt, info["manager_id"])).get("ui_state_json", "")
        )
        chars, timeline, digest = _text_fingerprint(effective_text)
        document = info.get("prompt_document")
        snapshot_revision = int(info["snapshot"].get("library_revision", -1))
        _LOG.info(
            "[State Manager] managed Impact edge receipt transport=v1 contract=v5 "
            "frontend_contract=%d frontend_revision=%r text_node=%s manager=%s impact_node=%s "
            "impact_class=%s mode=%r seed_provenance=%s expansion_state=%s role=%r slot=%r "
            "selection_source=%s snapshot_revision=%d format=%r routing=%r "
            "ordering_verified=%s chars=%d timeline=%s legacy_interval_tokens=%d template_sha256=%s "
            "submitted_populated_sha256=%s changed=%s",
            frontend_contract_version,
            frontend_contract_revision,
            source_id,
            info["manager_id"],
            impact_id,
            str(impact_node.get("class_type", "")),
            impact_mode,
            seed_provenance,
            expansion_state,
            info["role"],
            info["slot"],
            info["selection_source"],
            snapshot_revision,
            _receipt_document_field(document, "format"),
            _receipt_document_field(document, "routing"),
            bool(ordering_verified),
            chars,
            timeline,
            _legacy_interval_token_count(effective_text),
            digest,
            submitted_populated_sha256,
            impact_changed,
        )

    _freeze_semantic_inputs(prompt, managed)
    if not ordering_verified:
        return changed

    # Attach sidecars only to exact supported sequence_prompt wires. Unknown
    # transforms, non-zero outputs, cycles, or consumers without provider v1
    # deliberately stay on legacy STRING execution.
    for consumer_id, consumer_node in prompt.items():
        consumer_inputs = _inputs(consumer_node)
        if consumer_inputs is None:
            continue
        provider = _continuum_provider(consumer_node.get("class_type"))
        if provider is None:
            continue
        source_id, output_index = _link(consumer_inputs.get("sequence_prompt"))
        if source_id is None or output_index != 0:
            continue

        impact_id: Optional[str] = None
        if source_id in managed:
            info = managed[source_id]
            text_id = source_id
        elif source_id in impact_sources:
            info = impact_sources[source_id]
            if str(info.get("impact_class", "")) not in _IMPACT_PROCESSOR_CLASSES:
                continue
            impact_id = source_id
            # The Impact inputs were intentionally materialized above. Use the
            # source id captured before that replacement instead of attempting
            # to rediscover a link that no longer exists in the prompt payload.
            text_id = str(info.get("text_id", "") or "")
            if text_id not in managed:
                continue
        else:
            continue

        stored_document = info.get("prompt_document")
        document, document_origin = _transport_document_for_provider(
            stored_document,
            provider,
        )
        if document is None or document_origin is None:
            _LOG.warning(
                "[State Manager] managed prompt sidecar skipped consumer=%s source=%s reason=unsupported_descriptor",
                consumer_id,
                source_id,
            )
            continue
        snapshot = info["snapshot"]
        if int(snapshot.get("library_revision", -1)) < 0:
            continue
        sidecar = _sidecar(
            text=info["text"],
            prompt_document=document,
            prompt_document_origin=document_origin,
            snapshot=snapshot,
            manager_id=info["manager_id"],
            text_id=str(text_id),
            impact_id=impact_id,
            role=info["role"],
            slot=info["slot"],
        )
        if consumer_inputs.get("managed_prompt_source_json") != sidecar:
            consumer_inputs["managed_prompt_source_json"] = sidecar
            changed += 1
        _LOG.info(
            "[State Manager] managed consumer sidecar receipt transport=v1 consumer=%s source=%s "
            "manager=%s text_node=%s impact_node=%s snapshot_revision=%d format=%r routing=%r "
            "document_origin=%s ordering_verified=true queue_contract=ordered-impact-v1 raw_sha256=%s",
            consumer_id,
            source_id,
            info["manager_id"],
            text_id,
            impact_id,
            int(snapshot["library_revision"]),
            _receipt_document_field(document, "format"),
            _receipt_document_field(document, "routing"),
            document_origin,
            hashlib.sha256(info["text"].encode("utf-8")).hexdigest(),
        )

    return changed


def _handler_order_receipt(handlers: Any, *, limit: int = 32) -> Dict[str, Any]:
    values = list(handlers) if isinstance(handlers, list) else []
    shown = []
    for handler in values[: max(0, int(limit))]:
        shown.append(
            {
                "module": str(getattr(handler, "__module__", "") or "")[:160],
                "name": str(
                    getattr(handler, "__qualname__", None)
                    or getattr(handler, "__name__", None)
                    or type(handler).__name__
                )[:160],
            }
        )
    return {
        "count": len(values),
        "shown": shown,
        "truncated": len(values) > len(shown),
    }


def register_prompt_bridge(
    PromptServer: Any,
    *,
    resolve_payload: Callable[[Any, Any, Any, Any], Dict[str, Any]],
    library_user_from_ui_state: Callable[[Any], str],
    text_for_box: Callable[[Optional[Dict[str, Any]], Any, Any], Optional[str]],
    resolve_snapshot: Optional[Callable[[Any, Any, Any, Any], Dict[str, Any]]] = None,
    loader_state_inputs: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
) -> None:
    global _PROMPT_BRIDGE_ORDERING_VERIFIED, _PROMPT_BRIDGE_SERVER, _PROMPT_BRIDGE_HANDLER
    _PROMPT_BRIDGE_ORDERING_VERIFIED = False
    _PROMPT_BRIDGE_SERVER = None
    _PROMPT_BRIDGE_HANDLER = None

    server = getattr(PromptServer, "instance", None)
    if server is None or not hasattr(server, "add_on_prompt_handler"):
        raise RuntimeError("ComfyUI PromptServer does not expose add_on_prompt_handler")

    marker = "_dora_state_manager_backend_prompt_bridge_callback_v2"
    handlers = getattr(server, "on_prompt_handlers", None)
    ordering_verified = isinstance(handlers, list)
    _PROMPT_BRIDGE_ORDERING_VERIFIED = ordering_verified

    def on_prompt(json_data: Any):
        # PromptServer JSON is request-local plain data. Stage every manager,
        # Impact and consumer mutation on a detached copy so a late resolution
        # failure cannot leave only part of a fan-out materialized.
        try:
            working = copy.deepcopy(json_data)
            request_ordering_verified = (
                ordering_verified
                and isinstance(getattr(server, "on_prompt_handlers", None), list)
                and bool(server.on_prompt_handlers)
                and server.on_prompt_handlers[0] is on_prompt
            )
            if ordering_verified and not request_ordering_verified:
                _LOG.warning(
                    "[State Manager] ordered Impact transport disabled for this request: "
                    "the owned prompt materializer is no longer first in on_prompt_handlers."
                )
            materialize_state_manager_impact_prompts(
                working,
                resolve_payload=resolve_payload,
                library_user_from_ui_state=library_user_from_ui_state,
                text_for_box=text_for_box,
                resolve_snapshot=resolve_snapshot,
                loader_state_inputs=loader_state_inputs,
                ordering_verified=request_ordering_verified,
            )
            return working
        except Exception as exc:
            # ComfyUI's handler API catches exceptions and may execute independent
            # valid output branches. Replace a failed semantic request with one
            # validation-only output so no branch of that request can execute.
            prompt = json_data.get("prompt", {})
            semantic_ids = {str(node_id) for node_id, node in prompt.items()
                            if node.get("class_type") in _TEXT_BOX_CLASSES
                            and "semantic_snapshot" in node.get("inputs", {})}
            for node in prompt.values():
                for value in (node.get("inputs") or {}).values():
                    source, slot = _link(value)
                    if slot in (1, 2) and (prompt.get(source) or {}).get("class_type") in _TEXT_BOX_CLASSES:
                        semantic_ids.add(source)
            _LOG.exception("[State Manager] backend prompt bridge failed.")
            if semantic_ids:
                node_id = sorted(semantic_ids)[0]
                rejected = dict(json_data)
                rejected["prompt"] = {node_id: {"class_type": "State Manager Semantic Queue Rejected",
                    "inputs": {"reason": str(exc)}, "_meta": {"title": "State Manager semantic queue rejected"}}}
                if "partial_execution_targets" in rejected:
                    rejected["partial_execution_targets"] = [node_id]
                return rejected
            return json_data

    previous = getattr(server, marker, None)
    if ordering_verified:
        if callable(previous) and previous in handlers:
            handlers.remove(previous)
        handlers.insert(0, on_prompt)
        setattr(server, marker, on_prompt)
    else:
        # Compatibility fallback retains v4 materialization but cannot advertise
        # ordered-impact-v1 or attach managed sequence sidecars. Without access to
        # the handler list we cannot safely remove a previous callback, so keep
        # the already-registered owned callback rather than double-registering.
        if not callable(previous):
            server.add_on_prompt_handler(on_prompt)
            setattr(server, marker, on_prompt)
    _PROMPT_BRIDGE_SERVER = server
    _PROMPT_BRIDGE_HANDLER = getattr(server, marker, None)

    handler_order = (
        _handler_order_receipt(handlers)
        if ordering_verified
        else {"count": None, "shown": [], "truncated": False}
    )
    _LOG.info(
        "[State Manager] backend prompt bridge registered revision=identity-v2 contract=v5 "
        "backend_write=backend-document-write-v1 ordering_verified=%s handler_order=%s",
        ordering_verified,
        json.dumps(handler_order, sort_keys=True, separators=(",", ":")),
    )
