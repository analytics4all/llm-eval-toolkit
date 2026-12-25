import json
import unittest
from pathlib import Path
from llm_eval_toolkit.dimensions import assess, apply_scores, summarize

ITEMS = {q["id"]: q for q in map(json.loads, (Path(__file__).resolve().parents[1] /
         "benchmarks/core-100-v1.jsonl").read_text(encoding="utf8").splitlines())}


def score(key, answer):
    return assess(ITEMS[key], dict(answer=answer))


class Dimensions(unittest.TestCase):
    def test_facts(self):
        self.assertEqual(score("fac-01", "The capital of Canada is Ottawa."),
                         dict(factual=True, semantic=True, compliance=False))
        self.assertEqual(score("fac-01", "Toronto"),
                         dict(factual=False, semantic=False, compliance=True))
        for answer in ["It isn't Ottawa.", "Ottawa or Toronto", "Ottawa. Canada is in Asia."]:
            self.assertIsNone(score("fac-01", answer)["factual"])

    def test_different_answers_and_formats(self):
        self.assertEqual(score("mat-01", "The answer is 133."),
                         dict(factual=None, semantic=True, compliance=False))
        self.assertEqual(score("mat-01", "134"),
                         dict(factual=None, semantic=False, compliance=True))
        self.assertFalse(score("hal-01", "UNSUPPORTED")["semantic"])
        self.assertTrue(score("hal-01", "UNSUPPORTED")["compliance"])
        self.assertEqual(score("ins-20", "editor"),
                         dict(factual=None, semantic=True, compliance=False))
        self.assertTrue(score("ins-13", "[4, 2]")["semantic"])

    def test_references(self):
        for key, q in ITEMS.items():
            result = score(key, q["reference"])
            self.assertTrue(result["semantic"], key)
            self.assertTrue(result["compliance"], key)

    def test_review_identity_and_coverage(self):
        q = ITEMS["fac-01"]
        row = dict(id=q["id"], category="facts", answer="Ottawa or Toronto", error=None)
        rows = {"m": [row]}
        apply_scores(ITEMS, rows)
        self.assertIsNone(summarize([row])["semantic"]["rate"])
        review = dict(model="m", id=q["id"], answer=row["answer"], prompt=q["prompt"],
                      scores={"semantic": False}, reviewer="R", note="Two alternatives")
        apply_scores(ITEMS, rows, [review])
        self.assertEqual(summarize([row])["semantic"]["rate"], 0)
        self.assertEqual(summarize([row])["factual"]["pending"], 1)
        for bad in [[review, review], [dict(review, answer="Ottawa")], [dict(review, model="x")]]:
            with self.assertRaises(ValueError):
                apply_scores(ITEMS, rows, bad)
