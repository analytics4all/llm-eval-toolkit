import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from llm_eval_toolkit.semantic import evaluate_similarity, split_units
from llm_eval_toolkit.groundedness import evaluate_groundedness
from llm_eval_toolkit.dataset import evaluate_records
from llm_eval_toolkit.cli import main


class FixtureEmbedder:
    metadata = {"adapter": "unit_test_fixture", "model_id": "not_a_real_model"}

    def encode(self, texts):
        vectors = {"report": [1, 0, 0], "prepare reports": [1, 0, 0],
                   "write report": [.99, .1, 0], "governance": [0, 1, 0],
                   "unrelated": [0, 0, 1], "opposite": [-1, 0, 0],
                   "95% accuracy": [1, 0, 0], "85% accuracy": [1, 0, 0]}
        return [vectors[t] for t in texts]


ENTAIL = {"entailment": .95, "contradiction": .02, "neutral": .03}
CONTRA = {"entailment": .01, "contradiction": .96, "neutral": .03}
NEUTRAL = {"entailment": .04, "contradiction": .02, "neutral": .94}
UNCERTAIN = {"entailment": .5, "contradiction": .25, "neutral": .25}


class FixtureNLI:
    metadata = {"adapter": "unit_test_fixture", "model_id": "not_a_real_model"}

    def predict(self, pairs):
        mapping = {
            ("95% accuracy", "85% accuracy"): CONTRA,
            ("prepare reports", "write report"): ENTAIL,
            ("report", "write report"): ENTAIL,
            ("governance", "governance"): ENTAIL,
            ("report", "report"): ENTAIL,
            ("opposite", "report"): CONTRA,
            ("unrelated", "write report"): UNCERTAIN,
        }
        return [mapping.get(pair, NEUTRAL) for pair in pairs]


class SemanticTests(unittest.TestCase):
    def test_directional_matches(self):
        result = evaluate_similarity(["report", "governance"], ["write report"], FixtureEmbedder())
        self.assertAlmostEqual(result["reference_to_candidate"]["threshold_match_rate"], .5)
        self.assertEqual(result["candidate_to_reference"]["threshold_match_rate"], 1)
        self.assertEqual(result["candidate_to_reference"]["matches"][0]["match_index"], 1)
        self.assertGreater(result["mean_pooled_cosine"], .7)

    def test_added_content(self):
        result = evaluate_similarity(["report"], ["write report", "unrelated"], FixtureEmbedder())
        self.assertEqual(result["candidate_to_reference"]["threshold_match_rate"], .5)

    def test_negative_cosine_is_not_clipped_to_zero(self):
        result = evaluate_similarity(["report"], ["opposite"], FixtureEmbedder())
        self.assertEqual(result["mean_pooled_cosine"], -1)

    def test_empty_and_limits(self):
        self.assertEqual(evaluate_similarity([], ["report"], FixtureEmbedder())["status"],
                         "not_scored_empty_input")
        with self.assertRaises(ValueError):
            evaluate_similarity(["report", "report"], ["report"], FixtureEmbedder(), max_pairs=1)
        with self.assertRaises(ValueError):
            evaluate_similarity(["report"], ["report"], FixtureEmbedder(), match_threshold=1.1)

    def test_bad_vectors(self):
        class Bad:
            def encode(self, _): return [[0, 0], [1, 2]]
        with self.assertRaises(ValueError):
            evaluate_similarity(["report"], ["report"], Bad())

    def test_segmentation(self):
        self.assertEqual(split_units("Rate 95.5%. Next sentence.\nLast."), ["Rate 95.5%.", "Next sentence.", "Last."])
        self.assertEqual(split_units("a. b.\nc", "lines"), ["a. b.", "c"])


class GroundednessTests(unittest.TestCase):
    def test_supported_unsupported_contradicted(self):
        result = evaluate_groundedness(["prepare reports", "95% accuracy"],
                                       ["write report", "unrelated", "85% accuracy"], FixtureNLI())
        self.assertEqual([r["status"] for r in result["claims"]],
                         ["supported", "unsupported", "contradicted"])
        self.assertAlmostEqual(result["groundedness_rate"], 1/3)
        self.assertEqual(result["claims"][2]["best_contradiction"]["evidence_index"], 2)

    def test_conflict(self):
        r = evaluate_groundedness(["report", "opposite"], ["report"], FixtureNLI())
        self.assertEqual(r["claims"][0]["status"], "conflicting")
        self.assertEqual(r["groundedness_rate"], 0)
        self.assertEqual(r["contradiction_rate"], 1)

    def test_uncertain_and_absent(self):
        r = evaluate_groundedness(["unrelated"], ["write report"], FixtureNLI())
        self.assertEqual(r["claims"][0]["status"], "uncertain")
        r = evaluate_groundedness([], ["report"], FixtureNLI())
        self.assertIsNone(r["groundedness_rate"])
        self.assertEqual(r["counts"]["no_evidence"], 1)
        self.assertIsNone(evaluate_groundedness(["report"], [], FixtureNLI())["groundedness_rate"])

    def test_bad_scores_and_bounds(self):
        class Bad:
            def predict(self, _): return [{"entailment": .9, "contradiction": .9, "neutral": .9}]
        with self.assertRaises(ValueError):
            evaluate_groundedness(["report"], ["report"], Bad())
        with self.assertRaises(ValueError):
            evaluate_groundedness(["report"], ["report"], FixtureNLI(), threshold=.5)
        with self.assertRaises(ValueError):
            evaluate_groundedness(["report", "report"], ["report"], FixtureNLI(), max_pairs=1)

    def test_high_similarity_can_still_contradict(self):
        s = evaluate_similarity(["95% accuracy"], ["85% accuracy"], FixtureEmbedder())
        g = evaluate_groundedness(["95% accuracy"], ["85% accuracy"], FixtureNLI())
        self.assertEqual(s["mean_pooled_cosine"], 1)
        self.assertEqual(g["claims"][0]["status"], "contradicted")
        hint = g["claims"][0]["best_contradiction"]["numeric_hint"]
        self.assertTrue(hint["review"])
        self.assertEqual(hint["claim_numbers_not_in_evidence"], ["85%"])

    def test_numeric_hint_is_not_a_verdict(self):
        r = evaluate_groundedness(["95% accuracy"], ["85% accuracy"], FixtureNLI())
        self.assertEqual(r["claims"][0]["best_entailment"]["numeric_hint"]["evidence_numbers_not_in_claim"], ["95%"])



class BatchTests(unittest.TestCase):
    def test_missing_is_unscored(self):
        rows = [
            {"id": "a", "reference": ["report"], "candidate": ["write report"], "source": ["report"]},
            {"id": "b", "candidate": ["unrelated"], "source": ["report"]},
            {"id": "c", "candidate": ["report"], "reference": ["report"]},
        ]
        output = evaluate_records(rows, embedder=FixtureEmbedder(), scorer=FixtureNLI())
        self.assertEqual(output["summary"]["similarity"]["scored_records"], 2)
        self.assertEqual(output["summary"]["groundedness"]["scored_claims"], 2)
        self.assertEqual(output["summary"]["groundedness"]["micro_supported_rate"], .5)
        self.assertEqual(output["records"][1]["similarity"]["status"], "not_scored_missing_reference")
        self.assertEqual(output["records"][2]["groundedness"]["status"], "not_scored_missing_source")

    def test_rejects_duplicate_ids(self):
        with self.assertRaises(ValueError):
            evaluate_records([{"id": "a", "candidate": "report"}]*2, embedder=FixtureEmbedder())

    def test_cli(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"data.jsonl"
            p.write_text(json.dumps({"id": "test", "source": ["95% accuracy"],
                                     "reference": ["95% accuracy"], "candidate": ["85% accuracy"]}))
            stream = io.StringIO()
            with patch("llm_eval_toolkit.cli._embedder", return_value=FixtureEmbedder()), \
                 patch("llm_eval_toolkit.cli._scorer", return_value=FixtureNLI()), redirect_stdout(stream):
                self.assertEqual(main(["evaluate-jsonl", str(p)]), 0)
            output = json.loads(stream.getvalue())
            self.assertEqual(output["summary"]["groundedness"]["micro_contradiction_rate"], 1)


if __name__ == "__main__":
    unittest.main()
