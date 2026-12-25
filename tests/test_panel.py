import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_eval_toolkit import human, panel
from llm_eval_toolkit.cli import main


class PanelTests(unittest.TestCase):
    def test_fleiss(self):
        self.assertAlmostEqual(panel.fleiss([["a", "a"], ["b", "b"], ["a", "b"]])["estimate"], 1/3)
        self.assertEqual(panel.fleiss([["a", "b"]])["estimate"], -1)
        self.assertIsNone(panel.fleiss([["tie", "tie"]])["estimate"])
        self.assertIsNone(panel.fleiss([])["estimate"])
        self.assertAlmostEqual(panel.rate(0, 8)["interval"][1], .3244, places=4)

    def test_consensus(self):
        votes = dict(a="x", b="x", c="tie", d="tie", e="tie")
        self.assertEqual(panel.consensus(votes, dict.fromkeys(votes, 1)), "tie")
        self.assertEqual(panel.consensus(votes, dict(a=2, b=2, c=1, d=1, e=1)), "x")
        self.assertIsNone(panel.consensus(dict(a="x", b=None), dict(a=10, b=1)))
        self.assertIsNone(panel.consensus(dict(a="x", b="x", c=None), dict(a=1, b=1, c=2)))

    def test_validation(self):
        for names, weights in [(["a", "a"], [1, 1]), (["a", "b"], [1, 0]),
                               (["a", "b"], [1, float("nan")]), (["x", "b"], [1, 1])]:
            with self.assertRaises(ValueError):
                panel.validate(names, weights, ["x", "y"])

    @patch("llm_eval_toolkit.judge.generate")
    def test_flow(self, generate):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            human.prepare(Path("examples/judge-pilot.json"), base / "study", 3)
            cmd = ["judge-panel", str(base / "study/private.json")]
            live = cmd + ["--judges", "ollama:first", "ollama:second", "--output", str(base / "live")]
            main(live + ["--dry-run"])
            generate.assert_not_called()
            def response(choice):
                scores = {"accuracy": 1}
                return json.dumps(dict(A=scores, B=scores, preference=choice)), 0, 0
            generate.side_effect = [response(c) for c in "AB"*8 + "AA" + "BA" + "AB"*6]
            main(live)
            report = panel.read_report(base / "live/panel.json")
            self.assertEqual(report["fleiss"]["items"], 7)
            self.assertEqual(report["coverage"]["majority"]["count"], 6)
            self.assertEqual(len(report["review"]), 2)
            self.assertEqual(report["judges"]["ollama:first"]["length"], {"longer": 2, "shorter": 2})
            packet = panel.read_report(base / "live/review/review-1.json")
            self.assertEqual(len(packet["tasks"]), 2)
            self.assertNotIn("ollama", json.dumps(packet))
            paths = [base / f"live/judge-{i}.json" for i in (1, 2)]
            main(cmd + ["--reports", *map(str, paths), "--output", str(base / "replay")])
            self.assertEqual(generate.call_count, 32)
            self.assertEqual(panel.read_report(base / "replay/panel.json")["items"], report["items"])
            raw = panel.read_report(paths[0])
            raw["study"] = "changed"
            with self.assertRaises(ValueError):
                panel.inspect(raw, *panel.judge.study_data(base / "study/private.json"))
