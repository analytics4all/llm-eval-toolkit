"""All reviewer scores in these tests are synthetic."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_eval_toolkit import human, judge
from llm_eval_toolkit.cli import main


def reading(choice="A"):
    return dict(A={"accuracy": 1, "clarity": 2}, B={"accuracy": 2, "clarity": 2},
                preference=choice)


class JudgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        study = json.loads(Path("examples/study.json").read_text())
        study["items"].append(dict(study["items"][0], id="duplicate"))
        spec = self.root / "study.json"
        spec.write_text(json.dumps(study))
        human.prepare(spec, self.root / "packets", 3)
        self.private = self.root / "packets/private.json"
        self.rubric = study["rubric"]
        self.models = study["models"]
        self.raw = self.root / "raw.json"
        self.output = self.root / "calibrated.json"
        self.command = ["judge", str(self.private), "--model", "ollama:tester",
                        "--output", str(self.raw)]

    def test_schema(self):
        for bad in [True, 0, 4, "1", 1.0, None]:
            data = reading()
            data["A"]["accuracy"] = bad
            with self.assertRaises(ValueError):
                judge.parse(json.dumps(data), self.rubric)
        for raw in ['{"A":1,"A":2}', json.dumps(reading("C")),
                    json.dumps(dict(reading(), extra=1)), "[]", "invalid"]:
            with self.assertRaises(ValueError):
                judge.parse(raw, self.rubric)

    def test_status(self):
        for choice, status in [("A", "disagreement"), ("abstain", "abstained"),
                               ("B", "stable")]:
            row = judge.combine([reading(), reading(choice)], self.models, self.rubric)
            self.assertEqual(row["status"], status)
            self.assertEqual("preference" in row, choice == "B")
        row = judge.combine([reading("tie")]*2, self.models, self.rubric)
        self.assertEqual(row["preference"], "tie")

    @patch("llm_eval_toolkit.judge.generate")
    def test_dry_run_and_failures(self, generate):
        main(self.command + ["--dry-run"])
        generate.assert_not_called()
        self.assertFalse(self.raw.exists())
        generate.side_effect = [TimeoutError("secret"), ("broken", None, None)] + [
            (json.dumps(reading("abstain")), None, None)] * 6
        main(self.command)
        self.assertNotIn("secret", self.raw.read_text())
        report = json.loads(self.raw.read_text())
        self.assertEqual(report["summary"]["counts"], {"failed": 1, "abstained": 3})
        self.assertEqual(report["summary"]["score_coverage"], 0)

    def submissions(self):
        private = json.loads(self.private.read_text())
        paths = []
        for i, packet in enumerate(private["packets"]):
            path = self.root / f"synthetic-{i}.json"
            for task in packet["tasks"]:
                order = private["key"][task["token"]]["order"]
                task["preference"] = "AB"[order.index("baseline")]
                for side in "AB":
                    task["scores"][side] = dict(accuracy=3, clarity=2)
            path.write_text(json.dumps(packet))
            paths.append(str(path))
        return paths

    @patch("llm_eval_toolkit.judge.generate")
    def test_calibration(self, generate):
        reverse = reading("B")
        reverse["A"], reverse["B"] = reverse["B"], reverse["A"]
        generate.side_effect = [(json.dumps(r), 1, 1) for r in [reading(), reverse]*4]
        main(self.command)
        self.assertEqual(generate.call_count, 8)
        for call in generate.call_args_list:
            for hidden in ("baseline", "candidate", "Sam", "reviewer-1", "token"):
                self.assertNotIn(hidden, call.args[1])
        cmd = ["judge-calibrate", str(self.private), str(self.raw), *self.submissions(),
               "--output", str(self.output)]
        main(cmd)
        result = json.loads(self.output.read_text())
        self.assertEqual(result["audit"]["q1"]["split"], result["audit"]["duplicate"]["split"])
        self.assertEqual(result["preference"]["exact_agreement"], 1)
        self.assertIsNone(result["preference"]["estimate"])
        acc = result["criteria"]["accuracy"]
        self.assertEqual((acc["offset"], acc["raw_mae"], acc["adjusted_mae"]), (1.5, 1.5, .25))
        offsets = judge.calibration_offsets(self.output, "ollama:tester", self.rubric)["offsets"]
        self.assertEqual(judge.adjust({"m": reading()["B"]}, offsets, self.rubric)["m"]["accuracy"], 3)
        with self.assertRaises(ValueError):
            judge.calibration_offsets(self.output, "ollama:other", self.rubric)
        self.raw.write_text(self.raw.read_text().replace('"study": "', '"study": "bad'))
        with self.assertRaises(SystemExit):
            main(cmd[:-1] + [str(self.root / "bad.json")])

    def test_offset_never_uses_test_scores(self):
        def group(value):
            scores = {m: {"accuracy": value} for m in self.models}
            return [({"scores": {m: {"accuracy": 2} for m in self.models}},
                     [{"scores": scores}] * 3)]
        result = judge.metrics("accuracy", self.rubric["accuracy"], [group(3)], [group(1)])
        self.assertEqual(result["offset"], 1)
        self.assertEqual(result["mae_reduction"]["estimate"], -1)
        self.assertIsNone(result["mae_reduction"]["confidence_interval"])

    @patch("llm_eval_toolkit.judge.generate")
    def test_no_majority(self, generate):
        generate.return_value = (json.dumps(reading("tie")), 1, 1)
        main(self.command)
        paths = self.submissions()
        for i, path in enumerate(paths):
            packet = json.loads(Path(path).read_text())
            for task in packet["tasks"]:
                if i == 1:
                    task["preference"] = "tie"
                elif i == 2:
                    task["preference"] = "A" if task["preference"] == "B" else "B"
            Path(path).write_text(json.dumps(packet))
        main(["judge-calibrate", str(self.private), str(self.raw), *paths, "--output", str(self.output)])
        result = json.loads(self.output.read_text())
        self.assertIsNone(result["preference"])
        self.assertEqual(result["no_majority"], result["held_out_items"])
