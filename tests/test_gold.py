"""Gold-256 release checks, including a label-blind replay."""
import json
import runpy
import unittest
from pathlib import Path

from llm_eval_toolkit.protocol import load

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT/"benchmarks"/"gold-256"


class GoldTests(unittest.TestCase):
    def test_release(self):
        built = runpy.run_path(str(GOLD/"build.py"))["build"]()
        checked = runpy.run_path(str(GOLD/"verify.py"))["audit"]()
        self.assertEqual(checked, json.loads((GOLD/"audit.json").read_text(encoding="utf-8")))
        old = load(ROOT/"examples"/"judge-v2.json")
        old += [json.loads(line) for line in (ROOT/"benchmarks"/"core-100-v1.jsonl")
                .read_text(encoding="utf-8").splitlines()]
        seen = {r["prompt"].casefold() for r in old}
        for split in ("dev", "test"):
            rows = load(GOLD/f"{split}.json")
            self.assertEqual(rows, built[split])
            for r in rows:
                self.assertNotIn(r["prompt"].casefold(), seen)
                seen.add(r["prompt"].casefold())

    def test_independent_check(self):
        grade = runpy.run_path(str(GOLD/"verify.py"))["grade"]
        for split in ("dev", "test"):
            for r in load(GOLD/f"{split}.json"):
                with self.subTest(uid=r["id"]):
                    args = (r["group"], r["prompt"])
                    verdict = grade(*args, r["reference"], r["answers"][::-1])
                    self.assertEqual(verdict["verdict"], r["gold"][::-1])
                    for a, label in zip(r["answers"], r["gold"]):
                        if label == 0:
                            with self.assertRaises(ValueError):
                                grade(*args, a, r["answers"])

    def test_negative_controls(self):
        grade = runpy.run_path(str(GOLD/"verify.py"))["grade"]
        cases = [
            ("measurement", "Express 3 kg in g.", "3000 g", ["3,000 g", "300 g"]),
            ("equivalence", "What is 25 percent as a proportion?", "0.25", ["1/4", "0.025"]),
            ("policy", "The lab sign says drawing is permitted. May visitors draw?", "Yes",
             ["There is no ban on drawing.", "Visitors may draw. Drawing is prohibited."]),
        ]
        for args in cases:
            self.assertEqual(grade(*args)["verdict"], [1, 0])
