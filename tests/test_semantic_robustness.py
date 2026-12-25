import json
from pathlib import Path
import unittest

from llm_eval_toolkit.semantic_robustness import analyze, conclusion


class Encoder:
    def encode(self, texts):
        return [[1, 0] for text in texts]


class TestSemanticRobustness(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1]/"examples/robustness.jsonl"
        self.q = json.loads(path.read_text().splitlines()[0])
        self.report = dict(format="robustness-v1", plan=dict(models=["A", "B"], repeats=2,
                           conditions=["original", "edit"], prompts=1), results=[])
        for m in ["A", "B"]:
            for condition in ["original", "edit"]:
                for t in (1, 2):
                    self.report["results"].append(dict(model=m, condition=condition,
                        trial=t, id="fac-01", category="facts", reference="Ottawa", error=None,
                        prompt=self.q["prompt"] if condition=="original" else "Canada's capital?",
                        answer="Ottawa" if t==1 else ("Toronto" if m=="B" else "The capital of Canada is Ottawa.")))

    def test_related_does_not_mean_correct(self):
        within, _, across = analyze(self.report, [self.q], Encoder())["semantic"]["sections"]
        a, b = [m["stats"] for m in within["models"].values()]
        self.assertEqual(a["changed_agreement"]["value"], 1)
        self.assertEqual(a["both_correct"]["value"], 1)
        self.assertEqual(a["exact"]["value"], 0)
        self.assertEqual(b["cosine"]["value"], 1)
        self.assertEqual(b["agreement"]["value"], 0)
        self.assertEqual(b["fact_flip"]["value"], 1)
        self.assertEqual(across["models"]["B"]["stats"]["agreement"]["pairs"], 4)
        self.assertIsNone(within["paired"][0]["delta"]["confidence_interval"])

    def test_pending_wrong_and_error(self):
        rows = self.report["results"]
        rows[0]["answer"] = "It might not be Ottawa."
        rows[2]["error"] = "timeout"
        rows[4]["answer"] = "Toronto"
        a, b, _ = analyze(self.report, [self.q], Encoder())["semantic"]["sections"]
        self.assertIsNone(a["models"]["A"]["stats"]["agreement"]["value"])
        self.assertEqual(a["models"]["B"]["stats"]["same_wrong"]["value"], 1)
        self.assertEqual(b["models"]["A"]["stats"]["cosine"]["pairs"], 0)

    def test_review_identity_and_validation(self):
        row = self.report["results"][0]
        review = dict(row, reviewer="Reviewer", conclusion=None)
        analyze(self.report,[self.q],Encoder(),[review])
        self.assertIsNone(row["conclusion"])
        with self.assertRaises(ValueError):
            analyze(self.report,[self.q],Encoder(),[dict(review,answer="stale")])
        self.report["results"].pop()
        with self.assertRaises(ValueError):
            analyze(self.report,[self.q],Encoder())

    def test_numeric_and_polarity(self):
        qs = list(map(json.loads,(Path(__file__).resolve().parents[1]/"examples/robustness.jsonl").read_text().splitlines()))
        self.assertEqual(conclusion(qs[1], "The answer is 133.0."), "133")
        self.assertEqual(conclusion(qs[4], "UNSUPPORTED"), "UNSUPPORTED")
