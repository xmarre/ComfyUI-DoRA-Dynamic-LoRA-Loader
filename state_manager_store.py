import hashlib
import json
import logging
import os
import tempfile
import threading
import time
import uuid
from copy import deepcopy
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from .state_manager_prompt_document import normalize_prompt_document
    from .state_manager_semantic_document import semantic_positions
except ImportError:  # pragma: no cover
    from state_manager_prompt_document import normalize_prompt_document
    from state_manager_semantic_document import semantic_positions


LOGGER = logging.getLogger(__name__)


class InvalidStateLibrary(ValueError):
    pass


class UnsupportedStateLibraryVersion(InvalidStateLibrary):
    pass


class StatePresetNotFound(LookupError):
    pass


class StateLibraryRevisionConflict(RuntimeError):
    def __init__(self, current: Dict[str, Any]):
        super().__init__("The State Manager library changed since it was loaded.")
        self.current = current


def _is_uuid(value: Any) -> bool:
    try:
        uuid.UUID(str(value or "").strip())
        return True
    except (ValueError, AttributeError, TypeError):
        return False


def _new_uuid() -> str:
    return str(uuid.uuid4())


def _json_copy(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False))


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_json_atomic(path: str, document: Any, prefix: str) -> None:
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(document, handle, ensure_ascii=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            directory_fd = os.open(parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    finally:
        try:
            os.unlink(temporary)
        except OSError:
            pass


def state_manager_library_path(folder_paths_module: Any, user_id: Any = "default") -> str:
    user = str(user_id or "default").strip() or "default"
    if user in {".", ".."} or "\x00" in user or "/" in user or "\\" in user:
        raise InvalidStateLibrary("The ComfyUI user id is invalid.")
    get_public_directory = getattr(folder_paths_module, "get_public_user_directory", None)
    if callable(get_public_directory):
        user_directory = get_public_directory(user)
    else:  # Compatibility with ComfyUI revisions predating public-user helpers.
        user_directory = os.path.join(folder_paths_module.get_user_directory(), user)
    if not user_directory:
        raise InvalidStateLibrary("The active ComfyUI user directory is unavailable.")
    base_directory = os.path.realpath(folder_paths_module.get_user_directory())
    resolved_directory = os.path.realpath(user_directory)
    try:
        if os.path.commonpath((base_directory, resolved_directory)) != base_directory:
            raise InvalidStateLibrary("The ComfyUI user directory is outside the configured user root.")
    except ValueError as exc:
        raise InvalidStateLibrary("The ComfyUI user directory is invalid.") from exc
    return os.path.join(resolved_directory, "dora_state_manager", "state-library.json")


def _normalize_relative_component(value: Any, label: str) -> str:
    raw = str(value or "").strip().replace("\\", "/")
    if not raw:
        return ""
    if "\x00" in raw:
        raise InvalidStateLibrary(f"{label} contains a null byte.")
    posix = PurePosixPath(raw)
    windows = PureWindowsPath(raw)
    if posix.is_absolute() or windows.is_absolute() or windows.drive:
        raise InvalidStateLibrary(f"{label} must be relative.")
    if any(part in {"", ".", ".."} for part in raw.split("/")):
        raise InvalidStateLibrary(f"{label} contains an unsafe path segment.")
    return raw


def _validate_image_reference(value: Any) -> None:
    if not value:
        return
    if not isinstance(value, dict):
        raise InvalidStateLibrary("Image references must be objects.")
    filename = str(value.get("filename", "") or "").strip()
    url = str(value.get("url", "") or "").strip()
    if filename:
        if filename in {".", ".."} or "\x00" in filename or "/" in filename or "\\" in filename:
            raise InvalidStateLibrary("Image filenames must not contain a path.")
        _normalize_relative_component(value.get("subfolder", ""), "Image subfolder")
        storage_type = str(value.get("type", "input") or "input").strip().lower()
        if storage_type not in {"input", "output", "temp"}:
            raise InvalidStateLibrary("Image type must be input, output, or temp.")
    elif url and not (url.startswith("https://") or url.startswith("http://") or url.startswith("data:image/")):
        raise InvalidStateLibrary("Image URLs must use http(s) or an image data URL.")


class StateLibraryStore:
    VERSION = 2
    LEGACY_VERSION = 1
    MAX_MIGRATIONS = 2048

    def __init__(
        self,
        path: str,
        normalize_state: Callable[[Any], Dict[str, Any]],
        default_state: Callable[[], Dict[str, Any]],
    ):
        self.path = os.path.realpath(path)
        self._normalize_state = normalize_state
        self._default_state = default_state
        self._lock = threading.RLock()
        self._recovery_pending = False

    @staticmethod
    def _empty_document() -> Dict[str, Any]:
        return {
            "version": StateLibraryStore.LEGACY_VERSION,
            "revision": 0,
            "characters": [],
            "migrations": [],
        }

    def _normalize_characters(self, characters: Any, *, require_uuids: bool,
                              validate_semantics: bool = True) -> List[Dict[str, Any]]:
        if not isinstance(characters, list):
            raise InvalidStateLibrary("The State Manager library must contain a character list.")
        if not characters:
            return []
        if any(not isinstance(character, dict) for character in characters):
            raise InvalidStateLibrary("One or more State Manager characters are malformed.")
        # Validate descriptor-bearing boxes before the UI/runtime normalizer runs.
        # Known malformed descriptors must not be silently stripped; unknown
        # future schemas remain opaque and losslessly preserved.
        for character in characters:
            prompts = character.get("prompts")
            if not isinstance(prompts, list):
                continue
            for prompt in prompts:
                if not isinstance(prompt, dict):
                    continue
                boxes = prompt.get("text_boxes")
                if not isinstance(boxes, list):
                    continue
                for box in boxes:
                    if isinstance(box, dict) and "semantic_document" in box:
                        semantic = box["semantic_document"]
                        if not isinstance(semantic, dict) or type(semantic.get("version")) is not int:
                            raise InvalidStateLibrary("Malformed semantic document")
                        if validate_semantics and semantic["version"] == 1:
                            try:
                                semantic_positions(str(box.get("text", box.get("value", box.get("prompt", ""))) or ""), semantic)
                            except (TypeError, ValueError) as exc:
                                raise InvalidStateLibrary(str(exc)) from exc
                    if not isinstance(box, dict) or "prompt_document" not in box:
                        continue
                    if box.get("prompt_document") is None:
                        raise InvalidStateLibrary("prompt_document must be an object when present.")
                    try:
                        normalize_prompt_document(
                            box.get("prompt_document"),
                            preserve_future=True,
                        )
                    except ValueError as exc:
                        raise InvalidStateLibrary(f"Invalid prompt_document: {exc}") from exc
        normalized = self._normalize_state({"version": 3, "characters": characters})
        result = normalized.get("characters") if isinstance(normalized, dict) else None
        if not isinstance(result, list):
            raise InvalidStateLibrary("The State Manager character library is malformed.")
        if len(result) != len(characters):
            raise InvalidStateLibrary("One or more State Manager characters are malformed.")
        character_ids = set()
        prompt_ids = set()
        for character in result:
            character_id = str(character.get("id", ""))
            if require_uuids and not _is_uuid(character_id):
                raise InvalidStateLibrary("Persistent character IDs must be UUIDs.")
            if character_id in character_ids:
                raise InvalidStateLibrary("The State Manager library contains duplicate character IDs.")
            character_ids.add(character_id)
            _validate_image_reference(character.get("thumbnail", {}))
            prompts = character.get("prompts")
            if not isinstance(prompts, list) or not prompts:
                raise InvalidStateLibrary("Every persistent character must contain at least one prompt.")
            for prompt in prompts:
                prompt_id = str(prompt.get("id", ""))
                if require_uuids and not _is_uuid(prompt_id):
                    raise InvalidStateLibrary("Persistent prompt IDs must be UUIDs.")
                if prompt_id in prompt_ids:
                    raise InvalidStateLibrary("Persistent prompt IDs must be globally unique.")
                prompt_ids.add(prompt_id)
                _validate_image_reference(prompt.get("reference_image", {}))
                if validate_semantics:
                    for box in prompt.get("text_boxes", []):
                        semantic = box.get("semantic_document")
                        if isinstance(semantic, dict) and semantic.get("version") == 1:
                            try:
                                semantic_positions(box["text"], semantic)
                            except (TypeError, ValueError) as exc:
                                raise InvalidStateLibrary(str(exc)) from exc
        return result

    def _normalize_document(self, raw: Any) -> Dict[str, Any]:
        if not isinstance(raw, dict):
            raise InvalidStateLibrary("The State Manager library document is malformed.")
        version = raw.get("version")
        if version not in {self.LEGACY_VERSION, self.VERSION}:
            raise UnsupportedStateLibraryVersion(
                f"Unsupported State Manager library version {version!r}; expected {self.LEGACY_VERSION} or {self.VERSION}."
            )
        try:
            revision = max(0, int(raw.get("revision", 0)))
        except (TypeError, ValueError) as exc:
            raise InvalidStateLibrary("The State Manager library revision is invalid.") from exc
        migrations = raw.get("migrations", [])
        if not isinstance(migrations, list):
            raise InvalidStateLibrary("The State Manager migration index is malformed.")
        normalized_migrations = []
        fingerprints = set()
        for entry in migrations[-self.MAX_MIGRATIONS :]:
            if not isinstance(entry, dict):
                raise InvalidStateLibrary("The State Manager migration index is malformed.")
            fingerprint = str(entry.get("fingerprint", "") or "").strip().lower()
            if len(fingerprint) != 64 or any(char not in "0123456789abcdef" for char in fingerprint):
                raise InvalidStateLibrary("The State Manager migration index contains an invalid fingerprint.")
            if fingerprint in fingerprints:
                continue
            fingerprints.add(fingerprint)
            normalized_migrations.append({
                "fingerprint": fingerprint,
                "character_ids": {
                    str(key): str(value)
                    for key, value in (entry.get("character_ids") or {}).items()
                    if _is_uuid(value)
                },
                "prompt_ids": {
                    str(key): str(value)
                    for key, value in (entry.get("prompt_ids") or {}).items()
                    if _is_uuid(value)
                },
                "imported_at": max(0, int(entry.get("imported_at", 0) or 0)),
            })
        return {
            "version": int(version),
            "revision": revision,
            "characters": self._normalize_characters(raw.get("characters"), require_uuids=True, validate_semantics=False),
            "migrations": normalized_migrations,
        }

    def _quarantine(self) -> Optional[str]:
        if not os.path.exists(self.path):
            return None
        quarantine = f"{self.path}.corrupt-{int(time.time() * 1000)}"
        try:
            os.replace(self.path, quarantine)
            return quarantine
        except OSError:
            LOGGER.exception("State Manager could not quarantine malformed library storage.")
            return None

    def _load_unlocked(self) -> Dict[str, Any]:
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                return self._normalize_document(json.load(handle))
        except FileNotFoundError:
            return self._empty_document()
        except OSError:
            LOGGER.warning("State Manager could not read library storage.", exc_info=True)
            raise
        except UnsupportedStateLibraryVersion:
            LOGGER.error("State Manager library was created by an incompatible version; leaving it untouched.")
            raise
        except (UnicodeError, json.JSONDecodeError, InvalidStateLibrary, ValueError, TypeError):
            LOGGER.warning("State Manager library storage was malformed and has been quarantined.", exc_info=True)
            self._quarantine()
            self._recovery_pending = True
            return self._empty_document()

    def _write_unlocked(self, document: Dict[str, Any]) -> None:
        write_json_atomic(self.path, document, ".state-library-")
        self._recovery_pending = False

    @staticmethod
    def _public(document: Dict[str, Any]) -> Dict[str, Any]:
        return _json_copy({
            "version": document["version"],
            "revision": document["revision"],
            "characters": document["characters"],
        })

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            recovery_was_pending = self._recovery_pending
            document = self._load_unlocked()
            if recovery_was_pending and not os.path.exists(self.path):
                # A read after quarantine explicitly acknowledges the recovered
                # empty library. The discovering request itself cannot write it.
                self._recovery_pending = False
            return self._public(document)

    def revision(self) -> int:
        with self._lock:
            return int(self._load_unlocked()["revision"])

    def _require_recovery_acknowledgement(self) -> None:
        if self._recovery_pending:
            raise InvalidStateLibrary(
                "The malformed library was quarantined. Reload the empty recovered library before saving."
            )

    @staticmethod
    def _prompt_documents_by_identity(characters: Any) -> Dict[Tuple[str, str, str, str], Any]:
        out: Dict[Tuple[str, str, str, str], Any] = {}
        for character in characters if isinstance(characters, list) else []:
            if not isinstance(character, dict):
                continue
            cid = str(character.get("id", ""))
            for prompt in character.get("prompts", []) if isinstance(character.get("prompts"), list) else []:
                if not isinstance(prompt, dict):
                    continue
                pid = str(prompt.get("id", ""))
                for box in prompt.get("text_boxes", []) if isinstance(prompt.get("text_boxes"), list) else []:
                    if not isinstance(box, dict) or "prompt_document" not in box:
                        continue
                    key = (
                        cid,
                        pid,
                        str(box.get("role", "") or ""),
                        str(box.get("slot", "default") or "default"),
                    )
                    out[key] = normalize_prompt_document(box.get("prompt_document"), preserve_future=True)
        return out

    def _backup_v1_unlocked(self, document: Dict[str, Any]) -> Optional[str]:
        if int(document.get("version", self.LEGACY_VERSION)) != self.LEGACY_VERSION:
            return None
        parent = os.path.dirname(self.path)
        os.makedirs(parent, exist_ok=True)
        backup = f"{self.path}.v1-backup-{int(time.time() * 1000)}"
        with open(backup, "x", encoding="utf-8") as handle:
            json.dump(document, handle, ensure_ascii=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        return backup

    def _promote_v2_for_prompt_documents_unlocked(
        self,
        document: Dict[str, Any],
        characters: Any,
    ) -> Optional[str]:
        """Promote a v1 container before a write that would persist descriptors."""
        if int(document.get("version", self.LEGACY_VERSION)) != self.LEGACY_VERSION:
            return None
        if not self._prompt_documents_by_identity(characters):
            return None
        backup = self._backup_v1_unlocked(document)
        document["version"] = self.VERSION
        return backup

    def replace(
        self,
        characters: Any,
        expected_revision: Any,
        document_capable: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            document = self._load_unlocked()
            self._require_recovery_acknowledgement()
            try:
                expected = int(expected_revision)
            except (TypeError, ValueError) as exc:
                raise InvalidStateLibrary("An expected library revision is required.") from exc
            if expected != document["revision"]:
                raise StateLibraryRevisionConflict(self._public(document))
            existing_documents = self._prompt_documents_by_identity(document["characters"])
            normalized_characters = self._normalize_characters(characters, require_uuids=True)
            def semantic_boxes(items):
                return {(c["id"], p["id"], b["role"], b["slot"]): (b["text"], b.get("semantic_document"))
                        for c in items for p in c.get("prompts", []) for b in p.get("text_boxes", [])}
            after = semantic_boxes(normalized_characters)
            retained_prompts = {(c["id"], p["id"]) for c in normalized_characters for p in c.get("prompts", [])}
            for key, pair in semantic_boxes(document["characters"]).items():
                if pair[1] is not None and key[:2] in retained_prompts and after.get(key) != pair:
                    raise InvalidStateLibrary("Save the semantic Text Box before changing other preset settings or removing its slot.")
            replacement_documents = self._prompt_documents_by_identity(normalized_characters)
            missing = [key for key, value in existing_documents.items() if replacement_documents.get(key) != value]
            if missing:
                raise InvalidStateLibrary(
                    "The submitted library snapshot would strip or rewrite persistent prompt_document metadata; reload before saving."
                )
            descriptor_aware = (
                int(document.get("version", self.LEGACY_VERSION)) >= self.VERSION
                or bool(existing_documents)
                or bool(replacement_documents)
            )
            if descriptor_aware and not bool(document_capable):
                raise InvalidStateLibrary(
                    "Descriptor-aware State Manager bulk writes require contract v5 with prompt_document_v1."
                )
            self._promote_v2_for_prompt_documents_unlocked(document, normalized_characters)
            document["characters"] = normalized_characters
            document["revision"] += 1
            self._write_unlocked(document)
            return self._public(document)

    @staticmethod
    def _without_ids(character: Dict[str, Any]) -> Dict[str, Any]:
        value = deepcopy(character)
        value.pop("id", None)
        for prompt in value.get("prompts", []):
            if isinstance(prompt, dict):
                prompt.pop("id", None)
        return value

    @staticmethod
    def _unique_name(name: str, characters: List[Dict[str, Any]]) -> str:
        used = {str(character.get("name", "")).casefold() for character in characters}
        if name.casefold() not in used:
            return name
        suffix = 2
        while f"{name} (Imported {suffix})".casefold() in used:
            suffix += 1
        return f"{name} (Imported {suffix})"

    def _merge_character(
        self,
        document: Dict[str, Any],
        raw_character: Dict[str, Any],
        *,
        deduplicate_content: bool,
    ) -> Tuple[Dict[str, Any], Dict[str, str], Dict[str, str], bool]:
        normalized = self._normalize_characters([raw_character], require_uuids=False)[0]
        old_character_id = str(normalized.get("id", ""))
        old_prompt_ids = [str(prompt.get("id", "")) for prompt in normalized.get("prompts", [])]
        content_key = _canonical(self._without_ids(normalized))
        if deduplicate_content:
            existing = next(
                (
                    character for character in document["characters"]
                    if _canonical(self._without_ids(character)) == content_key
                ),
                None,
            )
            if existing is not None:
                prompt_map = {
                    old_id: existing["prompts"][index]["id"]
                    for index, old_id in enumerate(old_prompt_ids)
                    if index < len(existing.get("prompts", []))
                }
                return existing, {old_character_id: existing["id"]}, prompt_map, False

        used_character_ids = {character["id"] for character in document["characters"]}
        used_prompt_ids = {
            prompt["id"]
            for character in document["characters"]
            for prompt in character.get("prompts", [])
        }
        character_id = old_character_id if _is_uuid(old_character_id) and old_character_id not in used_character_ids else _new_uuid()
        normalized["id"] = character_id
        normalized["name"] = self._unique_name(str(normalized.get("name") or "Imported Character"), document["characters"])
        prompt_map = {}
        for prompt, old_prompt_id in zip(normalized.get("prompts", []), old_prompt_ids):
            prompt_id = old_prompt_id if _is_uuid(old_prompt_id) and old_prompt_id not in used_prompt_ids else _new_uuid()
            used_prompt_ids.add(prompt_id)
            prompt["id"] = prompt_id
            prompt_map[old_prompt_id] = prompt_id
        document["characters"].append(normalized)
        return normalized, {old_character_id: character_id}, prompt_map, True

    def migrate_legacy(
        self,
        legacy_state: Any,
        selected_character_id: Any = "",
        selected_prompt_id: Any = "",
    ) -> Dict[str, Any]:
        if not isinstance(legacy_state, dict) or not isinstance(legacy_state.get("characters"), list):
            raise InvalidStateLibrary("Legacy State Manager data is malformed.")
        normalized_characters = self._normalize_characters(legacy_state["characters"], require_uuids=False)
        normalized = self._normalize_state(legacy_state)
        normalized = {**normalized, "characters": normalized_characters}
        fingerprint = hashlib.sha256(_canonical(normalized).encode("utf-8")).hexdigest()
        with self._lock:
            document = self._load_unlocked()
            self._require_recovery_acknowledgement()
            promoted_backup = self._promote_v2_for_prompt_documents_unlocked(
                document,
                normalized_characters,
            )
            existing_migration = next(
                (entry for entry in document["migrations"] if entry["fingerprint"] == fingerprint),
                None,
            )
            if existing_migration is not None:
                if promoted_backup is not None:
                    document["revision"] += 1
                    self._write_unlocked(document)
                return {
                    "snapshot": self._public(document),
                    "fingerprint": fingerprint,
                    "already_migrated": True,
                    "selected_character_id": existing_migration["character_ids"].get(str(selected_character_id), ""),
                    "selected_prompt_id": existing_migration["prompt_ids"].get(str(selected_prompt_id), ""),
                    "character_ids": _json_copy(existing_migration["character_ids"]),
                    "prompt_ids": _json_copy(existing_migration["prompt_ids"]),
                }

            character_map: Dict[str, str] = {}
            prompt_map: Dict[str, str] = {}
            changed = False
            for character in normalized.get("characters", []):
                _, mapped_characters, mapped_prompts, inserted = self._merge_character(
                    document,
                    character,
                    deduplicate_content=True,
                )
                character_map.update(mapped_characters)
                prompt_map.update(mapped_prompts)
                changed = changed or inserted
            document["migrations"].append({
                "fingerprint": fingerprint,
                "character_ids": character_map,
                "prompt_ids": prompt_map,
                "imported_at": int(time.time() * 1000),
            })
            document["migrations"] = document["migrations"][-self.MAX_MIGRATIONS :]
            document["revision"] += 1
            self._write_unlocked(document)
            return {
                "snapshot": self._public(document),
                "fingerprint": fingerprint,
                "already_migrated": False,
                "changed": changed,
                "selected_character_id": character_map.get(str(selected_character_id), ""),
                "selected_prompt_id": prompt_map.get(str(selected_prompt_id), ""),
                "character_ids": character_map,
                "prompt_ids": prompt_map,
            }

    def import_character(self, raw_character: Any) -> Dict[str, Any]:
        if not isinstance(raw_character, dict):
            raise InvalidStateLibrary("The character import is malformed.")
        with self._lock:
            document = self._load_unlocked()
            self._require_recovery_acknowledgement()
            normalized = self._normalize_characters([raw_character], require_uuids=False)[0]
            self._promote_v2_for_prompt_documents_unlocked(document, [normalized])
            character, _, _, _ = self._merge_character(document, normalized, deduplicate_content=False)
            document["revision"] += 1
            self._write_unlocked(document)
            return {"snapshot": self._public(document), "character": _json_copy(character)}

    def merge_library(self, characters: Any) -> Dict[str, Any]:
        if not isinstance(characters, list):
            raise InvalidStateLibrary("The State Manager library import is malformed.")
        with self._lock:
            document = self._load_unlocked()
            self._require_recovery_acknowledgement()
            normalized_characters = [
                self._normalize_characters([character], require_uuids=False)[0]
                for character in characters
            ]
            self._promote_v2_for_prompt_documents_unlocked(document, normalized_characters)
            imported_ids = []
            for character in normalized_characters:
                imported, _, _, _ = self._merge_character(document, character, deduplicate_content=True)
                imported_ids.append(imported["id"])
            document["revision"] += 1
            self._write_unlocked(document)
            return {"snapshot": self._public(document), "character_ids": imported_ids}

    def update_prompt_text_box(
        self,
        character_id: Any,
        prompt_id: Any,
        role: Any,
        slot: Any,
        text: Any,
        expected_revision: Any,
        label: Any = "",
        semantic_document: Any = ...,
        compact_receipt: bool = False,
    ) -> Dict[str, Any]:
        """Atomically update one persistent prompt text box.

        This is the backend-authoritative write path used by external integrations.
        It intentionally avoids replacing the whole library from browser state.
        """
        character_id = str(character_id or "").strip()
        prompt_id = str(prompt_id or "").strip()
        role = str(role or "positive").strip() or "positive"
        slot = str(slot or "default").strip() or "default"
        value = str(text or "")
        label = str(label or "").strip()
        if semantic_document is not ... and semantic_document is not None:
            try:
                semantic_positions(value, semantic_document)
            except (TypeError, ValueError) as exc:
                raise InvalidStateLibrary(str(exc)) from exc

        with self._lock:
            document = self._load_unlocked()
            self._require_recovery_acknowledgement()
            try:
                expected = int(expected_revision)
            except (TypeError, ValueError) as exc:
                raise InvalidStateLibrary("An expected library revision is required.") from exc
            if expected != document["revision"]:
                raise StateLibraryRevisionConflict(self._public(document))

            character = next((entry for entry in document["characters"] if entry["id"] == character_id), None)
            if character is None:
                raise StatePresetNotFound(
                    "Selected character preset is not available locally. Select or create a character."
                )
            prompt = next((entry for entry in character.get("prompts", []) if entry["id"] == prompt_id), None)
            if prompt is None:
                raise StatePresetNotFound(
                    "Selected prompt preset is not available locally for this character. Select or create a prompt."
                )

            # Repair any descriptor-bearing v1 container before mutating its
            # in-memory document. The backup must be the exact pre-write v1 bytes,
            # not a copy containing the new text.
            self._promote_v2_for_prompt_documents_unlocked(
                document,
                document["characters"],
            )

            boxes = prompt.get("text_boxes")
            if not isinstance(boxes, list):
                boxes = []
                prompt["text_boxes"] = boxes

            target = next(
                (
                    box for box in boxes
                    if isinstance(box, dict)
                    and str(box.get("role", "") or "").strip() == role
                    and str(box.get("slot", "default") or "default").strip() == slot
                ),
                None,
            )
            if target is None:
                target = {
                    "role": role,
                    "slot": slot,
                    "label": label or f"{role} {slot}",
                    "text": value,
                }
                boxes.append(target)
            else:
                existing = target.get("semantic_document")
                if existing and ((existing.get("version") != 1 and
                                  not (semantic_document is None and target.get("text") == value)) or
                                 (semantic_document is ... and target.get("text") != value)):
                    raise InvalidStateLibrary("Use a compatible semantic editor to update this Text Box.")
                target["text"] = value
                if label:
                    target["label"] = label

            if semantic_document is not ...:
                if semantic_document is None:
                    target.pop("semantic_document", None)
                elif isinstance(semantic_document, dict) and semantic_document.get("version") == 1:
                    target["semantic_document"] = _json_copy(semantic_document)
                else:
                    raise InvalidStateLibrary("Unsupported semantic document version")
            if role == "positive" and slot == "default":
                prompt["positive"] = value
            elif role == "negative" and slot == "default":
                prompt["negative"] = value

            # The loaded library already passed global ID validation. Only
            # this character can change in a narrow write. Preserve the normal
            # schema normalization and mirror semantics for that character.
            if compact_receipt:
                normalized = self._normalize_characters([character], require_uuids=True,
                                                        validate_semantics=False)[0]
                normalized_prompt = next(p for p in normalized["prompts"] if p["id"] == prompt_id)
                normalized_box = next((b for b in normalized_prompt["text_boxes"]
                                       if b["role"] == role and b["slot"] == slot), None)
                if normalized_box is None:
                    raise InvalidStateLibrary("Text Box identity changed during normalization.")
                if normalized_box["text"] != value or (
                        semantic_document is not ... and normalized_box.get("semantic_document") != semantic_document):
                    raise InvalidStateLibrary("Text Box content changed during normalization.")
                document["characters"][document["characters"].index(character)] = normalized
            else:
                document["characters"] = self._normalize_characters(
                    document["characters"], require_uuids=True, validate_semantics=False)
            previous = document["revision"]
            document["revision"] += 1
            self._write_unlocked(document)
            if compact_receipt:
                return _json_copy({"kind": "semantic_box_receipt_v1", "previous_revision": previous,
                                   "revision": document["revision"], "character_id": character_id,
                                   "prompt_id": prompt_id, "box": normalized_box,
                                   "positive": normalized_prompt["positive"],
                                   "negative": normalized_prompt["negative"]})
            return self._public(document)

    def update_prompt_document(
        self,
        character_id: Any,
        prompt_id: Any,
        role: Any,
        slot: Any,
        text: Any,
        prompt_document: Any,
        expected_revision: Any,
        label: Any = "",
    ) -> Dict[str, Any]:
        """Atomically persist text and interpretation, migrating v1 storage once."""
        character_id = str(character_id or "").strip()
        prompt_id = str(prompt_id or "").strip()
        role = str(role or "positive").strip() or "positive"
        slot = str(slot or "default").strip() or "default"
        value = str(text or "")
        label = str(label or "").strip()
        descriptor = normalize_prompt_document(prompt_document, preserve_future=False)
        if descriptor is None:
            raise InvalidStateLibrary("prompt_document is required for an explicit descriptor write.")

        with self._lock:
            document = self._load_unlocked()
            self._require_recovery_acknowledgement()
            try:
                expected = int(expected_revision)
            except (TypeError, ValueError) as exc:
                raise InvalidStateLibrary("An expected library revision is required.") from exc
            if expected != document["revision"]:
                raise StateLibraryRevisionConflict(self._public(document))

            character = next((entry for entry in document["characters"] if entry["id"] == character_id), None)
            if character is None:
                raise StatePresetNotFound("Selected character preset is not available locally. Select or create a character.")
            prompt = next((entry for entry in character.get("prompts", []) if entry["id"] == prompt_id), None)
            if prompt is None:
                raise StatePresetNotFound("Selected prompt preset is not available locally for this character. Select or create a prompt.")

            migrating = int(document.get("version", self.LEGACY_VERSION)) == self.LEGACY_VERSION
            # A timeline writer has no semantic range mapping. Reject a text
            # change before creating a migration backup or modifying the box.
            for existing_box in prompt.get("text_boxes", []):
                if (isinstance(existing_box, dict)
                        and existing_box.get("role") == role
                        and existing_box.get("slot", "default") == slot
                        and existing_box.get("semantic_document") is not None
                        and existing_box.get("text") != value):
                    raise InvalidStateLibrary("Use a compatible semantic editor to update this Text Box.")
            backup = self._backup_v1_unlocked(document) if migrating else None

            boxes = prompt.get("text_boxes")
            if not isinstance(boxes, list):
                boxes = []
                prompt["text_boxes"] = boxes
            target = next(
                (
                    box for box in boxes
                    if isinstance(box, dict)
                    and str(box.get("role", "") or "").strip() == role
                    and str(box.get("slot", "default") or "default").strip() == slot
                ),
                None,
            )
            if target is None:
                target = {"role": role, "slot": slot, "label": label or f"{role} {slot}", "text": value}
                boxes.append(target)
            else:
                target["text"] = value
                if label:
                    target["label"] = label
            target["prompt_document"] = descriptor

            if role == "positive" and slot == "default":
                prompt["positive"] = value
            elif role == "negative" and slot == "default":
                prompt["negative"] = value

            document["version"] = self.VERSION
            document["characters"] = self._normalize_characters(document["characters"], require_uuids=True, validate_semantics=False)
            document["revision"] += 1
            self._write_unlocked(document)
            persisted = self._prompt_documents_by_identity(document["characters"]).get((character_id, prompt_id, role, slot))
            return {
                "snapshot": self._public(document),
                "prompt_document": _json_copy(persisted),
                "text_sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(),
                "library_revision": int(document["revision"]),
                "migrated_container_v2": bool(migrating),
                "backup_path": backup,
            }

    def resolve_with_revision(
        self, character_id: Any, prompt_id: Any
    ) -> Tuple[Dict[str, Any], Dict[str, Any], int]:
        character_id = str(character_id or "").strip()
        prompt_id = str(prompt_id or "").strip()
        if character_id in {"", "default_character"} and prompt_id in {"", "default_prompt"}:
            character = self._default_state()["characters"][0]
            return _json_copy(character), _json_copy(character["prompts"][0]), 0
        with self._lock:
            document = self._load_unlocked()
            character = next((entry for entry in document["characters"] if entry["id"] == character_id), None)
            if character is None:
                raise StatePresetNotFound("Selected character preset is not available locally. Select or create a character.")
            prompt = next((entry for entry in character.get("prompts", []) if entry["id"] == prompt_id), None)
            if prompt is None:
                raise StatePresetNotFound("Selected prompt preset is not available locally for this character. Select or create a prompt.")
            return _json_copy(character), _json_copy(prompt), int(document["revision"])

    def export_character(self, character_id: Any) -> Dict[str, Any]:
        character_id = str(character_id or "").strip()
        with self._lock:
            document = self._load_unlocked()
            character = next((entry for entry in document["characters"] if entry["id"] == character_id), None)
            if character is None:
                raise StatePresetNotFound(character_id)
            version = 2 if (
                int(document.get("version", self.LEGACY_VERSION)) >= 2
                or bool(self._prompt_documents_by_identity(document["characters"]))
            ) else 1
            payload = {
                "version": version,
                "kind": "dora_state_manager_character_export",
                "exported_at": int(time.time() * 1000),
                "character": _json_copy(character),
            }
            if version >= 2:
                payload["capabilities"] = ["prompt_document_v1"]
            return payload

    def export_library(self) -> Dict[str, Any]:
        snapshot = self.snapshot()
        version = 2 if (
            int(snapshot.get("version", self.LEGACY_VERSION)) >= 2
            or bool(self._prompt_documents_by_identity(snapshot["characters"]))
        ) else 1
        payload = {
            "version": version,
            "kind": "dora_state_manager_library_export",
            "exported_at": int(time.time() * 1000),
            "characters": snapshot["characters"],
        }
        if version >= 2:
            payload["capabilities"] = ["prompt_document_v1"]
        return payload

    def resolve(self, character_id: Any, prompt_id: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        character, prompt, _revision = self.resolve_with_revision(character_id, prompt_id)
        return character, prompt


_STORES: Dict[str, StateLibraryStore] = {}
_STORE_LOCK = threading.Lock()


def get_state_manager_store(
    *,
    path: Optional[str] = None,
    normalize_state: Optional[Callable[[Any], Dict[str, Any]]] = None,
    default_state: Optional[Callable[[], Dict[str, Any]]] = None,
) -> StateLibraryStore:
    with _STORE_LOCK:
        if path is None:
            raise RuntimeError("A State Manager library path is required.")
        normalized_path = os.path.realpath(path)
        store = _STORES.get(normalized_path)
        if store is None:
            if normalize_state is None or default_state is None:
                raise RuntimeError("State Manager store has not been configured for this user.")
            store = StateLibraryStore(normalized_path, normalize_state, default_state)
            _STORES[normalized_path] = store
        return store


def reset_state_manager_store_for_tests() -> None:
    with _STORE_LOCK:
        _STORES.clear()
