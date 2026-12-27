import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from llm_eval_toolkit.cli import main
from llm_eval_toolkit.robustness import add_variants, analyze, conditions, group_stats, schedule


def row(answer, name="original", uid="a"):
    return dict(id=uid, model="m", condition=name, answer=answer,
                error="timeout" if answer is None else None,
                correct=None if answer is None else answer.strip() == "yes")


class Trials(unittest.TestCase):
    def test_wrong_can_be_repeatable(self):
        stats = group_stats([row("no"), row(" no ")])
        self.assertEqual(stats["accuracy"], 0)
        self.assertEqual(stats["agreement"], 1)
        self.assertFalse(stats["flipped"])
        mixed = group_stats([row("no"), row("yes"), row("yes")])
        self.assertAlmostEqual(mixed["agreement"], 1/3)
        self.assertTrue(mixed["flipped"])

    def test_pairing(self):
        rows = [row("yes"), row("yes"), row("no", "alt"), row("yes", "alt"),
                row("no", uid="b"), row("no", uid="b"),
                row(None, "alt", "b"), row("yes", "alt", "b")]
        result = analyze(dict(models=["m"], conditions=["original", "alt"], seed=42), rows)
        comparison = result["comparisons"]["m"]["alt"]
        self.assertEqual(comparison["matched"], 1)
        self.assertEqual(comparison["delta"]["estimate"], -.5)
        self.assertIsNone(comparison["delta"]["confidence_interval"])
        self.assertEqual(comparison["cross"], .25)
        self.assertEqual(result["summary"]["m"]["alt"]["comparable"], 1)
        self.assertEqual(result["summary"]["m"]["alt"]["errors"], 1)
        self.assertIsNone(group_stats([row(None), row(None)])["accuracy"])

    def test_full_suite_perturbations(self):
        path = Path(__file__).resolve().parents[1]/"benchmarks/core-100-v1.jsonl"
        items = {q["id"]: q for q in map(json.loads, path.read_text(encoding="utf8").splitlines())}
        add_variants(items, ["preface", "linebreak"])
        self.assertEqual(conditions(items), ["original", "preface", "linebreak"])
        for q in items.values():
            self.assertEqual(q["prompt"].split(), q["variants"]["linebreak"].split())
        with self.assertRaises(ValueError):
            add_variants(items, ["preface"])

    def test_schedule(self):
        args = (["a", "b"], ["m", "n"], ["original", "alt"], 3, 8)
        jobs = list(schedule(*args))
        self.assertEqual(jobs, list(schedule(*args)))
        self.assertEqual(len(set(jobs)), 24)

    def test_variants(self):
        for variants in [{"original":"new"}, {"x":" old "}, {"x":"a","y":"a"}, [], {"x":2}]:
            with self.assertRaises(ValueError):
                conditions({"a":dict(id="a", prompt="old", variants=variants)})
        with self.assertRaises(ValueError):
            conditions({"a":dict(prompt="a"),"b":dict(prompt="b", variants={"alt":"c"})})

    @patch("llm_eval_toolkit.benchmark.generate")
    def test_cli(self, mock):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            data = Path(tmp)/"data"
            target = Path(tmp)/"out"
            data.write_text('{"id":"a","prompt":"test"}')
            args = ["robustness","--models","demo:echo","--dataset",str(data),"--output",str(target)]
            self.assertEqual(main(args+["--dry-run"]), 0)
            with self.assertRaises(SystemExit):
                main(args+["--repeats","1"])
            mock.assert_not_called()
            self.assertFalse(target.exists())
            mock.side_effect = [("a",1,1), TimeoutError(), ("a",1,1)]
            self.assertEqual(main(args), 1)
            report = json.loads(target.read_text())
            s = report["summary"]["demo:echo"]["original"]
            self.assertEqual(s["agreement"], 1)
            self.assertIsNone(s["accuracy"])
            self.assertEqual(s["errors"], 1)
            with self.assertRaises(SystemExit):
                main(args)
            self.assertEqual(mock.call_count, 3)
