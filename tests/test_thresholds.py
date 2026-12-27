import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_eval_toolkit import protocol, protocol_report, thresholds, judge


class ThresholdTests(unittest.TestCase):
    def test_order(self):
        base = dict(step=65, exact=1, correct=4, fp=0)
        for key, value in (("exact", 0), ("correct", 3), ("fp", 1), ("step", 66)):
            self.assertGreater(thresholds.rank(base), thresholds.rank(dict(base, **{key:value})))
        self.assertGreater(thresholds.rank(dict(base, step=66)), thresholds.rank(dict(base, step=64)))

    def test_tuning(self):
        rows = protocol.load(Path("examples/judge-v2.json"))[:1]
        sim = dict(dataset=judge.digest(rows), encoder={}, seconds=0, values={"math":[1,.70]})
        def fake(model, prompt, limit, timeout, schema):
            if "A" in schema["properties"]:
                result = dict(A={"accuracy":1}, B={"accuracy":1}, preference="tie")
            else:
                result = dict.fromkeys(schema["properties"], True)
            return json.dumps(result), 10, 4
        with tempfile.TemporaryDirectory() as tmp, patch.object(judge,"generate",side_effect=fake):
            path = Path(tmp)/"log"
            protocol.collect(rows, "ollama:fake", path)
            limits, grid = thresholds.tune(rows, [path], sim)
            self.assertEqual(limits, {"ollama:fake":.71})
            self.assertEqual(len(grid["ollama:fake"]),101)
            before = protocol_report.compare(rows, [path], sim)
            after = protocol_report.compare(rows, [path], sim, limits)
            self.assertEqual(before["stats"]["hybrid"]["overall"]["exact"],0)
            self.assertEqual(after["stats"]["hybrid"]["overall"]["exact"],1)
            with self.assertRaises(ValueError):
                thresholds.tune(rows, [path,path], sim)
