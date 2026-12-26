import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_eval_toolkit import judge, protocol
from llm_eval_toolkit.cli import main
from llm_eval_toolkit.protocol_report import contrasts, paired_p


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.rows = protocol.load(Path("examples/judge-v2.json"))[:1]
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root/"rows.json"
        self.dataset.write_text(json.dumps(self.rows))
        self.cache = self.root/"cos.json"
        self.cache.write_text(json.dumps(dict(dataset=judge.digest(self.rows),
                                              values={"math": [1, .5]}, encoder={}, seconds=.1)))

    def test_paired(self):
        self.assertEqual(paired_p([0, 0]), 1)
        self.assertEqual(paired_p([1, 1, 1, 0]), .25)
        self.assertEqual(paired_p([2, -2]), 1)
        comparison = contrasts(dict(a=[2]*6, b=[0]*6, c=[0]*6), 2)
        self.assertEqual(comparison[0]["holm"], 3/32)
        self.assertEqual(comparison[0]["delta"], 1)

    def test_hybrid(self):
        self.assertEqual(protocol.hybrid("O", " O ", 1, None), 1)
        self.assertEqual(protocol.hybrid("O", "o", .4, 1), 0)
        self.assertEqual(protocol.hybrid("a", "b", .75, 0), 0)
        self.assertEqual(protocol.hybrid("a", "b", .75, 1), 1)
        self.assertIsNone(protocol.hybrid("a", "b", .75, None))

    def test_missing_and_changed_labels(self):
        for labels in ([True, 1], [], [1, 2]):
            self.dataset.write_text(json.dumps([dict(self.rows[0], gold=labels)]))
            with self.assertRaises(ValueError):
                protocol.load(self.dataset)
        with self.assertRaises(ValueError):
            protocol.validate_cache([dict(self.rows[0], reference="x")],
                                    json.loads(self.cache.read_text()))

    def test_no_gold_in_prompt(self):
        def call(prompt, limit, schema):
            self.assertNotIn("gold", prompt)
            self.assertNotIn("reference", prompt)
            self.assertNotIn("set-1", prompt)
            return '{"correct":true,"correct":false}', 1, 1
        with self.assertRaises(ValueError):
            protocol.single("pointwise", self.rows[0], 0, call)

    @patch("llm_eval_toolkit.judge.generate")
    def test_end_to_end(self, generate):
        def fake(model, prompt, limit, timeout, schema):
            data = json.loads(prompt.split("Data: ")[1])
            self.assertNotIn("gold", data)
            if "A" in data:
                result = {s: {"accuracy": 1+int(data[s]=="9")} for s in "AB"}
                result["preference"] = "A"  # Deliberate position bias
            else:
                result = {k: True for k in schema["properties"]}
                if "complete" in result:
                    result["complete"] = data["answer"] == "9"
            return json.dumps(result), 10, 2
        generate.side_effect = fake
        cmd = ["judge-v2", str(self.dataset), "--similarities", str(self.cache)]
        out = self.root/"run"
        live = cmd + ["--models", "ollama:test", "--output", str(out)]
        main(live + ["--dry-run"])
        generate.assert_not_called()
        main(live)
        self.assertEqual(generate.call_count, 14)
        report = json.loads((out/"report.json").read_text())
        s = {k: v["overall"] for k, v in report["stats"].items()}
        self.assertEqual(s["pairwise"]["exact"], 1)
        self.assertEqual(s["pairwise"]["preferred"], 0)
        self.assertEqual(s["rubric"]["exact"], 1)
        self.assertEqual(s["pointwise"]["fp"], 2)
        self.assertEqual(s["hybrid"]["calls"], 2)
        self.assertEqual(s["hybrid"]["exact"], 1)
        replay = self.root/"replay"
        log = out/"judge-1.jsonl"
        main(cmd + ["--logs", str(log), "--output", str(replay)])
        self.assertEqual((out/"report.md").read_bytes(), (replay/"report.md").read_bytes())
        self.assertEqual(generate.call_count, 14)
        log.write_text(log.read_text().splitlines()[0]+"\n")
        with self.assertRaises(ValueError):
            protocol.read_run(self.rows, log)

    @patch("llm_eval_toolkit.judge.generate", side_effect=TimeoutError())
    def test_failed_calls_are_misses(self, generate):
        log = self.root/"run"
        protocol.collect(self.rows, "ollama:test", log)
        _, calls = protocol.read_run(self.rows, log)
        for s in protocol.STRATEGIES:
            result = protocol.evaluate(self.rows[0], s, calls, [1, .4])
            self.assertFalse(result["exact"])
            self.assertFalse(result["stable"])
            self.assertFalse(result["preferred"])
