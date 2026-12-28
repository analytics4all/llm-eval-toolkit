import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from llm_eval_toolkit.dataset_registry import (create_snapshot, load_snapshot, save_snapshot,
    select_records, describe, diff_snapshots, import_jsonl)


def row(ident="a", prompt="Question?", split="test", **kw):
    return {"id": ident, "prompt": prompt, "reference": "answer", "category": "facts", "split": split, **kw}


class DatasetRegistryTests(unittest.TestCase):
    def test_snapshot_roundtrip_and_tamper(self):
        a = row()
        snapshot = create_snapshot([a], "demo", "1.0.0")
        a["reference"] = "changed"
        self.assertEqual(snapshot["records"][0]["reference"], "answer")
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"snapshot.json"
            save_snapshot(p, snapshot)
            self.assertEqual(load_snapshot(p), snapshot)
            self.assertEqual(describe(snapshot)["splits"], {"test": 1})
            with self.assertRaises(FileExistsError):
                save_snapshot(p, snapshot)
            value = json.loads(p.read_text())
            value["records"][0]["reference"] = "wrong"
            p.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "digest"):
                load_snapshot(p)

    def test_validation_and_contamination(self):
        for records in ([row(), row(prompt="Different")],
                        [row(), row("b", "  QUESTION?  ", "train")],
                        [row(group_id="x"), row("b", "Different", "train", group_id="x")],
                        [row(split="invalid")],
                        [row(relevant_ids=["a", "a"])],
                        [row(difficulty="invalid")],
                        [row(unexpected="field")]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                create_snapshot(records, "demo", "1.0.0")

    def test_version_and_split(self):
        snapshot = create_snapshot([row(), row("b", "Other", "validation")], "demo", "1.0.0")
        self.assertEqual(len(select_records(snapshot)), 1)
        with self.assertRaises(ValueError):
            select_records(snapshot, "train")
        other = create_snapshot([row(prompt="Different"), row("c", "Third")], "demo", "1.1.0")
        diff = diff_snapshots(snapshot, other)
        self.assertEqual((diff["added"], diff["changed"], diff["removed"]), (["c"], ["a"], ["b"]))
        self.assertFalse(diff["version_reused"])
        reused = create_snapshot([row(prompt="Different")], "demo", "1.0.0")
        self.assertTrue(diff_snapshots(snapshot, reused)["version_reused"])

    def test_jsonl_duplicate_key_rejected(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp)/"source.jsonl"
            source.write_text('{"id":"a","id":"b"}')
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                import_jsonl(source, "demo", "1.0.0")

    def test_checked_in_snapshots_reproduce(self):
        for name in ("reference-app", "local-smoke"):
            base = Path(__file__).resolve().parents[1]/"benchmarks"/f"{name}-v1"
            snapshot = load_snapshot(base.with_suffix(".json"))
            self.assertEqual(snapshot, import_jsonl(base.with_suffix(".jsonl"), name, "1.0.0"))
