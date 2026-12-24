import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from llm_eval_toolkit.human import prepare, summarize


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "study"
        self.study = Path(__file__).resolve().parents[1] / "examples/study.json"
        files = prepare(self.study, self.out)
        self.paths = [self.out / name for name in files]
        self.private = self.out / "private.json"
        self.packets = [json.loads(p.read_text()) for p in self.paths]
        for packet in self.packets:
            for task in packet["tasks"]:
                task["preference"] = next(s for s in "AB" if task[s] in ("9", "Paris", "CO2"))
                for side in "AB":
                    task["scores"][side] = dict(accuracy=3 if side == task["preference"] else 1,
                                                clarity=2)
        self.save()

    def save(self):
        for path, packet in zip(self.paths, self.packets):
            path.write_text(json.dumps(packet))

    def test_blind_balanced(self):
        for path, packet in zip(self.paths, self.packets):
            self.assertNotIn("baseline", path.read_text())
            self.assertNotIn("candidate", path.read_text())
            self.assertEqual(len({t["prompt"] for t in packet["tasks"]}), 2)

    def test_unblind(self):
        report = summarize(self.private, self.paths)
        self.assertEqual(report["votes"], {"baseline": 2, "candidate": 4, "tie": 0})
        self.assertEqual(report["preference_agreement"]["estimate"], 1)
        self.assertAlmostEqual(report["mean_scores"]["candidate"]["accuracy"], 7/3)

    def test_ties(self):
        for packet in self.packets:
            for task in packet["tasks"]:
                task["preference"] = "tie"
        self.save()
        report = summarize(self.private, self.paths)
        self.assertEqual(report["votes"]["tie"], 6)
        self.assertIsNone(report["preference_agreement"]["estimate"])

    def test_incomplete_or_duplicate(self):
        for paths in (self.paths[:-1], self.paths * 2):
            with self.assertRaises(ValueError):
                summarize(self.private, paths)
        self.packets[0]["tasks"].pop()
        self.save()
        with self.assertRaises(ValueError):
            summarize(self.private, self.paths)

    def test_invalid_score(self):
        for value in (True, None, 4, 0, 1.5):
            self.packets[0]["tasks"][0]["scores"]["A"]["accuracy"] = value
            self.save()
            with self.assertRaises(ValueError):
                summarize(self.private, self.paths)

    def test_changed_answer(self):
        self.packets[0]["tasks"][0]["A"] = "edited"
        self.save()
        with self.assertRaises(ValueError):
            summarize(self.private, self.paths)

    def test_impossible_assignment(self):
        with self.assertRaises(ValueError):
            prepare(self.study, self.out.parent / "other", 4)
