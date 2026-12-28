"""Portable, content-addressed evaluation dataset snapshots (no service or database)."""
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

FORMAT = "evaluation-dataset-v1"
SPLITS = ("train", "validation", "test")
REQUIRED = {"id", "prompt", "reference", "category", "split"}
OPTIONAL = {"group_id", "difficulty", "relevant_ids"}


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _decode(text):
    def invalid_constant(_):
        raise ValueError("Nonfinite JSON value")
    return json.loads(text, object_pairs_hook=_unique, parse_constant=invalid_constant)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _validate_records(records):
    if not isinstance(records, list) or not records:
        raise ValueError("Dataset requires a nonempty array of records")
    by_id, prompts, groups = set(), set(), {}
    for index, row in enumerate(records, 1):
        if (not isinstance(row, dict) or not REQUIRED <= row.keys()
                or row.keys() - REQUIRED - OPTIONAL
                or not all(_text(row[k]) for k in REQUIRED)):
            raise ValueError(f"Invalid record schema at row {index}")
        if row["id"] in by_id:
            raise ValueError(f"Duplicate record ID at row {index}")
        by_id.add(row["id"])
        if row["split"] not in SPLITS:
            raise ValueError(f"Invalid split at row {index}")
        prompt = _normalized(row["prompt"])
        if prompt in prompts:
            raise ValueError(f"Duplicate normalized prompt at row {index}")
        prompts.add(prompt)
        if "difficulty" in row and row["difficulty"] not in ("easy", "medium", "hard"):
            raise ValueError(f"Invalid difficulty at row {index}")
        if "group_id" in row:
            group = row["group_id"]
            if not _text(group):
                raise ValueError(f"Invalid group at row {index}")
            if group in groups and groups[group] != row["split"]:
                raise ValueError(f"Group crosses dataset splits at row {index}")
            groups[group] = row["split"]
        if "relevant_ids" in row:
            ids = row["relevant_ids"]
            if (not isinstance(ids, list) or not all(_text(k) for k in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError(f"Invalid relevant_ids at row {index}")


def create_snapshot(records, name, version):
    if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name)
            or not isinstance(version, str) or not re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", version)):
        raise ValueError("Use a dataset name and numeric major.minor.patch version")
    _validate_records(records)
    # Deep copy so a caller cannot mutate the signed snapshot via its input.
    payload = {"format": FORMAT, "name": name, "version": version,
               "records": json.loads(json.dumps(records, allow_nan=False))}
    return {**payload, "sha256": digest(payload)}


def validate_snapshot(snapshot):
    if (not isinstance(snapshot, dict)
            or set(snapshot) != {"format", "name", "version", "records", "sha256"}
            or snapshot["format"] != FORMAT):
        raise ValueError("Invalid dataset snapshot format")
    expected = create_snapshot(snapshot["records"], snapshot["name"], snapshot["version"])
    if snapshot["sha256"] != expected["sha256"]:
        raise ValueError("Dataset snapshot digest mismatch")
    return expected


def load_snapshot(path):
    return validate_snapshot(_decode(Path(path).read_text(encoding="utf-8")))


def import_jsonl(path, name, version):
    rows = [_decode(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return create_snapshot(rows, name, version)


def save_snapshot(path, snapshot):
    snapshot = validate_snapshot(snapshot)
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(snapshot, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def select_records(snapshot, split="test"):
    snapshot = validate_snapshot(snapshot)
    if split not in SPLITS:
        raise ValueError("Invalid split")
    selected = [r for r in snapshot["records"] if r["split"] == split]
    if not selected:
        raise ValueError("Requested dataset split is empty")
    return selected


def describe(snapshot):
    snapshot = validate_snapshot(snapshot)
    return {k: snapshot[k] for k in ("format", "name", "version", "sha256")} | {
        "count": len(snapshot["records"]),
        "splits": dict(Counter(r["split"] for r in snapshot["records"])),
        "categories": dict(Counter(r["category"] for r in snapshot["records"])),
    }


def diff_snapshots(old, new):
    old, new = validate_snapshot(old), validate_snapshot(new)
    if old["name"] != new["name"]:
        raise ValueError("Compare versions of the same dataset")
    a, b = ({r["id"]: r for r in x["records"]} for x in (old, new))
    return {"before": describe(old), "after": describe(new),
            "added": sorted(b.keys() - a.keys()), "removed": sorted(a.keys() - b.keys()),
            "changed": sorted(k for k in a.keys() & b.keys() if a[k] != b[k]),
            "order_changed": [r["id"] for r in old["records"]] != [r["id"] for r in new["records"]],
            "version_reused": old["version"] == new["version"] and old["sha256"] != new["sha256"]}
