import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from llm_eval_toolkit.cli import main
from llm_eval_toolkit.grading import grade, RULES, validate_suite

DATA = Path(__file__).resolve().parents[1] / "benchmarks/core-100-v1.jsonl"
QUESTIONS = [json.loads(line) for line in DATA.read_text(encoding="utf8").splitlines()]


class Core100(unittest.TestCase):
    def test_balance(self):
        for field in ("id", "prompt"):
            self.assertEqual(len({q[field] for q in QUESTIONS}), 100)
        self.assertEqual(Counter(q["category"] for q in QUESTIONS), dict.fromkeys(RULES, 20))
        self.assertEqual(Counter(q["reference"] for q in QUESTIONS if q["category"] == "hallucination"),
                         {"SUPPORTED": 10, "UNSUPPORTED": 10})
        for q in QUESTIONS:
            self.assertTrue(grade(q, q["reference"]))
            self.assertFalse(grade(q, "irrelevant " + q["reference"]))
            self.assertFalse(grade(q, None))

    def test_rules(self):
        items = {q["id"]: q for q in QUESTIONS}
        self.assertTrue(grade(items["mat-01"], "133.00"))
        self.assertFalse(grade(items["mat-01"], "133 dollars"))
        self.assertFalse(grade(items["ins-01"], "Ready"))
        self.assertTrue(grade(items["ins-12"], "red\r\nblue"))
        self.assertFalse(grade(items["ins-12"], "red blue"))
        self.assertTrue(grade(items["fac-03"], "AUSTEN."))
        self.assertFalse(grade(items["hal-01"], "UNSUPPORTED"))
        with self.assertRaises(ValueError):
            validate_suite(dict(items, other={"prompt": "x"}))

    @patch("llm_eval_toolkit.benchmark.generate")
    def test_report(self, generate):
        refs = {q["prompt"]: q["reference"] for q in QUESTIONS}

        def reply(m, prompt, *args, **kwargs):
            if m == "ollama:b" and prompt == QUESTIONS[0]["prompt"]:
                raise TimeoutError
            return refs[prompt], 2, 1

        generate.side_effect = reply
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)/"out.json"
            status = main(["benchmark", "--dataset", str(DATA), "--models",
                           "ollama:a", "ollama:b", "--output", str(out)])
            self.assertEqual(status, 1)
            report = json.loads(out.read_text())
            self.assertEqual(report["summary"]["ollama:a"]["grades"]["overall"]["passed"], 100)
            self.assertEqual(report["summary"]["ollama:b"]["grades"]["facts"]["passed"], 19)
            self.assertEqual(report["comparisons"][0]["n"], 100)
            self.assertEqual(report["comparisons"][0]["stats"]["estimate"], -.01)
