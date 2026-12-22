"""Validation of authored semantic documents and UTF-16 range coordinates."""
import json
import re


def semantic_positions(text, doc):
    """Validate a v1 document and return its UTF-16 to code point boundary map.

    Future documents may be preserved by the library, but cannot be written
    through the v1 editing endpoint or projected for v1 execution.
    """
    if (not isinstance(text, str) or not isinstance(doc, dict)
            or type(doc.get("version")) is not int or doc["version"] != 1
            or not isinstance(doc.get("id"), str) or not doc["id"]):
        raise ValueError("Missing or unsupported semantic document. Load the preset or disconnect semantic inputs.")
    if (not isinstance(doc.get("groups"), list) or not isinstance(doc.get("anchors"), list)
            or not isinstance(doc.get("encoder"), dict) or not isinstance(doc.get("options"), dict)
            or type(doc.get("include_inline", True)) is not bool):
        raise ValueError("Malformed semantic document fields")
    # Refuse non-JSON values and non-finite numeric controls before persistence.
    json.dumps(doc, allow_nan=False)
    positions = {0: 0}
    offset = 0
    for index, char in enumerate(text, 1):
        offset += 2 if ord(char) > 65535 else 1
        positions[offset] = index

    ranges = {"gain": (2**-8, 2**8), "strength": (-8, 8), "coefficient": (-8, 8),
              "sigma_start": (0, 1), "sigma_end": (0, 1)}
    ids, names = set(), set()
    for group in doc["groups"]:
        if (not isinstance(group, dict) or not isinstance(group.get("id"), str)
                or not group["id"] or not isinstance(group.get("name"), str)
                or not re.fullmatch(r"[a-zA-Z0-9_-]+", group["name"])
                or not isinstance(group.get("color"), str)
                or not re.fullmatch(r"#[a-fA-F0-9]{6}", group["color"])
                or type(group.get("enabled")) is not bool
                or not isinstance(group.get("overrides"), dict)):
            raise ValueError("Malformed semantic group")
        if not isinstance(group.get("preset", ""), str):
            raise ValueError("Malformed semantic group preset reference")
        if group["id"] in ids or group["name"] in names:
            raise ValueError("Duplicate semantic group identity or name")
        ids.add(group["id"])
        names.add(group["name"])
        overrides = group["overrides"]
        for key, value in overrides.items():
            if key in ranges:
                lo, hi = ranges[key]
                if type(value) not in (int, float) or not lo <= value <= hi:
                    raise ValueError(f"{group['name']}: {key} must be between {lo} and {hi}")
            elif (key not in ("stage", "schedule", "blocks") or not isinstance(value, str)
                  or not value or any(char.isspace() for char in value)):
                raise ValueError(f"{group['name']}: invalid {key} override")
        if "gain" in overrides and "strength" in overrides:
            raise ValueError(f"{group['name']}: choose gain or strength")
        start = overrides.get("sigma_start", doc["options"].get("sigma_start", 1))
        end = overrides.get("sigma_end", doc["options"].get("sigma_end", 0))
        if type(start) not in (int, float) or type(end) not in (int, float) or not 0 <= end < start <= 1:
            raise ValueError(f"{group['name']}: invalid sigma window")
    seen = set()
    for anchor in doc["anchors"]:
        if (not isinstance(anchor, dict) or not isinstance(anchor.get("id"), str)
                or not anchor["id"] or not isinstance(anchor.get("group"), str)
                or anchor["group"] not in ids or anchor.get("mode") not in ("selected", "first", "all")):
            raise ValueError("Malformed semantic annotation or unknown group")
        if anchor["id"] in seen:
            raise ValueError("Duplicate annotation identity")
        seen.add(anchor["id"])
        if "phrase" in anchor:
            if (anchor["mode"] == "selected" or "from" in anchor or "to" in anchor
                    or not isinstance(anchor["phrase"], str) or not anchor["phrase"].strip()):
                raise ValueError("Invalid dynamic semantic phrase")
        else:
            a, b = anchor.get("from"), anchor.get("to")
            if type(a) is not int or type(b) is not int or a not in positions or b not in positions or a >= b:
                raise ValueError("Invalid UTF-16 annotation boundary")
            if not text[positions[a]:positions[b]].strip():
                raise ValueError("Empty semantic annotation")
    # Vacant preset positions are editor placement hints. They never reach
    # execution. slots_text identifies the text they belong to, and the editor
    # drops them if another writer changed it, so their range is not an error.
    slots = doc.get("slots", [])
    if not isinstance(slots, list) or not isinstance(doc.get("slots_text", ""), str):
        raise ValueError("Malformed vacant preset positions")
    for slot in slots:
        if (not isinstance(slot, dict) or not isinstance(slot.get("group"), str) or slot["group"] not in ids
                or type(slot.get("from")) is not int or slot["from"] < 0
                or any(not isinstance(slot.get(key), str) for key in ("before", "after", "prev", "next"))
                or any(not isinstance(slot.get(key, []), list) or any(not isinstance(item, str) for item in slot.get(key, []))
                       for key in ("within", "across"))):
            raise ValueError("Malformed vacant preset position")
    return positions
