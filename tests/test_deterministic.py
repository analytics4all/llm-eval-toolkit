import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from llm_eval_toolkit.cli import main
from llm_eval_toolkit.deterministic import score
from llm_eval_toolkit.protocol import evaluate


class NumericTests(unittest.TestCase):
    def test_values(self):
        for domain, ref, equivalent, wrong in [
            ("equivalence", "1/3", "2 out of 6", "0.3333333333333333"),
            ("equivalence", "-0.125", "−12.5%", "12.5%"),
            ("equivalence", "0.0005", ".05 percent", ".05"),
            ("measurement", "3000 grams", "3,000 g", "300 grams"),
            ("measurement", "500 mg", "1/2 gram", "500 mL"),
            ("measurement", "12.5 cm", "125 millimetres", "1.25 m"),
            ("measurement", ".5 litres", "500 mL", "0.5 ml"),
            ("elapsed", "1.5 hours", "1 h and 30 min", "1 h 31 min"),
            ("elapsed", "90061 seconds", "1 day, 1 hr, 1 min, 1 s", "25:01:00"),
        ]:
            self.assertEqual(score(domain, ref, equivalent)["grade"], 1, equivalent)
            self.assertEqual(score(domain, ref, wrong)["grade"], 0, wrong)

    def test_review(self):
        for domain, ref, bad in [
            ("elapsed", "90 min", ["01:30", "1:60:00", "1 h 2 h", "-90 min", "90"]),
            ("measurement", "3 kg", ["3 kg or 4 kg", "3000", "3 KG", "30,00 g", "3% kg"]),
            ("equivalence", "1", ["1/0", "1.0 but not 1", "1+0", "1e9999", "1;2", ""]),
        ]:
            for text in bad:
                self.assertIsNone(score(domain, ref, text)["grade"], text)
        self.assertIsNone(score("other", "1", "1")["grade"])
        self.assertEqual(score("measurement", "junk", "3 kg")["reason"], "unparsed_reference")

    def test_missing_only_counts_as_miss(self):
        row = dict(group="elapsed", id="x", reference="120 min", answers=["2h", "unknown"], gold=[1, 0])
        r = evaluate(row, "domain-aware", {}, [])
        self.assertEqual(r["grades"], [[1, None], [1, None]])
        self.assertEqual((r["exact"], r["calls"], r["fp"], r["fn"]), (False, 0, 0, 0))

    @patch("llm_eval_toolkit.cli._embedder", side_effect=AssertionError)
    @patch("llm_eval_toolkit.judge.generate", side_effect=AssertionError)
    def test_numeric_only(self, generate, embedder):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/"checks"
            main(["judge-v2", "benchmarks/gold-256/dev.json", "--numeric-only", "--output", str(dest)])
            summary = json.loads((dest/"numeric.json").read_text())
            self.assertEqual(summary["correct"], 48)
            self.assertEqual(len(summary["skipped"]), 40)
            generate.assert_not_called()
            embedder.assert_not_called()
