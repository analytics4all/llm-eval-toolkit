import json
import unittest
from datetime import date
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from llm_eval_toolkit.cli import main
from llm_eval_toolkit.deterministic import score
from llm_eval_toolkit.fact_tables import COUNTRIES, ELEMENTS
from llm_eval_toolkit.protocol import evaluate


class VerifiedFacts(unittest.TestCase):
    def test_dates(self):
        for year in (1600, 1700, 1800, 1900, 2000, 2100, 2400):
            prompt = f"What weekday is 1 day after {year}-02-28?"
            expected = date(year, 3, 1) if year % 400 else date(year, 2, 29)
            day = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()[expected.weekday()]
            self.assertEqual(score("weekday", day, day[:3], prompt=prompt)["grade"], 1)
        self.assertIsNone(score("weekday", "Sun", "Sun", prompt="What weekday is 1900-02-29?")["grade"])
        self.assertEqual(score("weekday", "Tue", "Tue", prompt="What weekday is 2024-01-01?")["reason"],
                         "reference_conflict")
        self.assertEqual(score("weekday", "Sunday", "Monday",
                               prompt="What weekday is 1 day before 2024-01-01?")["grade"], 0)

    def test_calendar(self):
        prompt = "What date is 60 days after 2023-12-31?"
        self.assertEqual(score("calendar", "2024-02-29", "2024-02-29", prompt=prompt)["grade"], 1)
        self.assertEqual(score("calendar", "2024-02-29", "2024-03-01", prompt=prompt)["grade"], 0)
        prompt = "How many days from 1900-02-28 to 1900-03-01?"
        self.assertEqual(score("calendar", "1", "1 day", prompt=prompt)["grade"], 1)

    def test_tables(self):
        self.assertEqual(len(COUNTRIES), 249)
        self.assertEqual({n for n, symbol in ELEMENTS.values()}, set(range(1,119)))
        cases = [
            ("countries", "What is the ISO 3166-1 alpha-3 code for New Zealand?", "NZL", "nzl", "NZ"),
            ("countries", "Give the ISO alpha-2 code for Canada.", "CA", "Canada uses CA.", "US"),
            ("elements", "What is the chemical symbol for Sodium?", "Na", "Na", "NA"),
            ("elements", "How many protons does He have?", "2", "2 protons", "3"),
            ("elements", "What is the atomic number of Aluminum?", "13", "13", "31"),
        ]
        for group, prompt, ref, good, wrong in cases:
            self.assertEqual(score(group, ref, good, prompt=prompt)["grade"], 1)
            self.assertEqual(score(group, ref, wrong, prompt=prompt)["grade"], 0)
            self.assertIsNone(score(group, ref, good+" or "+wrong, prompt=prompt)["grade"])
            self.assertEqual(score(group, wrong, wrong, prompt=prompt)["reason"], "reference_conflict")
        self.assertIsNone(score("elements", "42", "42", prompt="What is the atomic number of Imaginium?")["grade"])

    def test_order(self):
        for a,b,c,d in permutations(["Nina","Max","Olga","Paz"]):
            prompt = f"{d} arrived after {c}. {a} arrived before {b}. {c} arrived after {b}. Who arrived "
            for target, ref in [("first", a), ("last", d)]:
                self.assertEqual(score("ordering", ref, ref, prompt=prompt+target+"?")["grade"], 1)
                self.assertEqual(score("ordering", ref, b, prompt=prompt+target+"?")["grade"], 0)
        partial = "Ina finished before Eve. Ina finished before Lin. Who finished "
        self.assertIsNone(score("ordering", "Eve", "Eve", prompt=partial+"last?")["grade"])
        self.assertEqual(score("ordering", "Ina", "Ina", prompt=partial+"first?")["grade"], 1)
        loop = "Ali arrived before Pat. Pat arrived before Ali. Who arrived first?"
        self.assertEqual(score("ordering", "Ali", "Ali", prompt=loop)["reason"], "cyclic_order")

    def test_bad_key_abstains_without_log(self):
        row = dict(group="elements", id="x", prompt="What is the atomic number of Carbon?",
                   reference="7", answers=["6", "7"], gold=[1,0])
        r = evaluate(row, "domain-aware", {}, [])
        self.assertEqual((r["calls"], r["valid"], r["exact"]), (0,0,False))

    @patch("llm_eval_toolkit.cli._embedder", side_effect=AssertionError)
    @patch("llm_eval_toolkit.judge.generate", side_effect=AssertionError)
    def test_offline(self, generate, embedder):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/"output"
            main(["judge-v2", "benchmarks/gold-256/dev.json", "--deterministic-only", "--output", str(dest)])
            r = json.loads((dest/"deterministic.json").read_text())
            self.assertEqual((r["correct"], len(r["skipped"])), (128,0))
            generate.assert_not_called()
            embedder.assert_not_called()
