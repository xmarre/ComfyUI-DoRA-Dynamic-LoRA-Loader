"""Per-user library of reusable text presets for semantic prompt groups.

The file is independent of the character library, so preset edits never
invalidate a pending prompt autosave. Each preset carries its own revision.
"""
import json
import os
import re
import threading
import uuid
from typing import Any, Dict, List

try:
    from .state_manager_semantic_document import semantic_positions
    from .state_manager_store import (
        InvalidStateLibrary,
        StatePresetNotFound,
        state_manager_library_path,
        write_json_atomic,
    )
except ImportError:  # pragma: no cover
    from state_manager_semantic_document import semantic_positions
    from state_manager_store import (
        InvalidStateLibrary,
        StatePresetNotFound,
        state_manager_library_path,
        write_json_atomic,
    )

_GROUP_NAME = re.compile(r"[a-zA-Z0-9_-]+")
_MODES = ("selected", "first", "all")


class GroupPresetConflict(RuntimeError):
    pass


def group_preset_path(folder_paths_module: Any, user_id: Any = "default") -> str:
    library = state_manager_library_path(folder_paths_module, user_id)
    return os.path.join(os.path.dirname(library), "group-presets.json")


def _group(value: Any) -> str:
    if not isinstance(value, str) or not _GROUP_NAME.fullmatch(value):
        raise InvalidStateLibrary("A preset group name uses letters, digits, _ or -.")
    return value


def _name(value: Any) -> str:
    name = value.strip() if isinstance(value, str) else ""
    if not name or len(name) > 120 or any(ord(c) < 32 or ord(c) == 127 or 0xD800 <= ord(c) < 0xE000 for c in name):
        raise InvalidStateLibrary("A preset name needs 1 to 120 characters on a single line.")
    return name


def _fragments(value: Any) -> List[Dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise InvalidStateLibrary("A group preset needs at least one text fragment.")
    result = []
    for fragment in value:
        text = fragment.get("text") if isinstance(fragment, dict) else None
        marks = fragment.get("marks") if isinstance(fragment, dict) else None
        if not isinstance(text, str) or not text.strip() or "\r" in text or not isinstance(marks, list):
            raise InvalidStateLibrary("Malformed group preset fragment.")
        clean = []
        for mark in marks:
            if not isinstance(mark, dict) or mark.get("mode") not in _MODES:
                raise InvalidStateLibrary("Malformed group preset annotation.")
            item = {"from": mark.get("from"), "to": mark.get("to"), "mode": mark["mode"]}
            if "group" in mark:
                item["group"] = _group(mark["group"])
            clean.append(item)
        if not any("group" not in mark for mark in clean):
            raise InvalidStateLibrary("A group preset fragment must be assigned to its own group.")
        try:
            text.encode("utf-8")
            semantic_positions(text, {
                "version": 1, "id": "preset", "encoder": {}, "options": {},
                "groups": [{"id": "g", "name": "g", "color": "#000000", "enabled": True, "overrides": {}}],
                "anchors": [{"id": str(i), "group": "g", "mode": mark["mode"],
                             "from": mark["from"], "to": mark["to"]} for i, mark in enumerate(clean)],
            })
        except ValueError as exc:
            raise InvalidStateLibrary(f"Malformed group preset fragment: {exc}") from exc
        result.append({"text": text, "marks": clean})
    return result


class GroupPresetStore:
    VERSION = 1
    # Request handlers run in worker threads and may address the same file.
    _lock = threading.RLock()

    def __init__(self, path: str):
        self.path = os.path.realpath(path)

    def _load(self) -> Dict[str, Any]:
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                document = json.load(handle)
        except FileNotFoundError:
            return {"version": self.VERSION, "revision": 0, "presets": []}
        except ValueError as exc:
            raise InvalidStateLibrary(f"Group presets are unreadable. The file was left unchanged: {self.path}") from exc
        if not isinstance(document, dict) or type(document.get("version")) is not int or document["version"] != self.VERSION:
            raise InvalidStateLibrary(f"Unsupported group preset file. The file was left unchanged: {self.path}")
        try:
            doc_rev = document["revision"]
            if type(doc_rev) is not int or doc_rev < 0:
                raise ValueError("invalid library revision")
            presets, ids = [], set()
            for raw in document["presets"]:
                if not isinstance(raw["id"], str) or not raw["id"] or raw["id"] in ids:
                    raise ValueError("duplicate or invalid preset identity")
                rev = raw["revision"]
                if type(rev) is not int or rev < 1:
                    raise ValueError("invalid preset revision")
                ids.add(raw["id"])
                presets.append({"id": raw["id"], "revision": rev, "group": _group(raw["group"]),
                                "name": _name(raw["name"]), "fragments": _fragments(raw["fragments"])})
            return {"version": self.VERSION, "revision": doc_rev, "presets": presets}
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidStateLibrary(
                f"Group presets are malformed. The file was left unchanged: {self.path}") from exc

    def _save(self, document: Dict[str, Any]) -> Dict[str, Any]:
        document["revision"] += 1
        write_json_atomic(self.path, document, ".group-presets-")
        return document

    @staticmethod
    def _find(document: Dict[str, Any], preset_id: Any, expected_revision: Any) -> Dict[str, Any]:
        preset = next((p for p in document["presets"] if p["id"] == preset_id), None)
        if preset is None:
            raise StatePresetNotFound("This group preset no longer exists.")
        if type(expected_revision) is not int or preset["revision"] != expected_revision:
            raise GroupPresetConflict(f"Preset “{preset['name']}” changed elsewhere. Review it and try again.")
        return preset

    @staticmethod
    def _require_free_name(document: Dict[str, Any], group: str, name: str, own_id: Any = None) -> None:
        if any(p["group"] == group and p["name"].casefold() == name.casefold() and p["id"] != own_id
               for p in document["presets"]):
            raise InvalidStateLibrary(f"Group {group} already has a preset named “{name}”.")

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return self._load()

    def create(self, group: Any, name: Any, fragments: Any) -> Dict[str, Any]:
        preset = {"id": str(uuid.uuid4()), "revision": 1, "group": _group(group), "name": _name(name),
                  "fragments": _fragments(fragments)}
        with self._lock:
            document = self._load()
            self._require_free_name(document, preset["group"], preset["name"])
            document["presets"].append(preset)
            return {**self._save(document), "preset_id": preset["id"]}

    def update(self, preset_id: Any, expected_revision: Any, changes: Dict[str, Any]) -> Dict[str, Any]:
        clean = {}
        if "name" in changes:
            clean["name"] = _name(changes["name"])
        if "fragments" in changes:
            clean["fragments"] = _fragments(changes["fragments"])
        with self._lock:
            document = self._load()
            preset = self._find(document, preset_id, expected_revision)
            if "name" in clean:
                self._require_free_name(document, preset["group"], clean["name"], preset["id"])
            preset.update(clean, revision=preset["revision"] + 1)
            return {**self._save(document), "preset_id": preset["id"]}

    def delete(self, preset_id: Any, expected_revision: Any) -> Dict[str, Any]:
        with self._lock:
            document = self._load()
            document["presets"].remove(self._find(document, preset_id, expected_revision))
            return self._save(document)
