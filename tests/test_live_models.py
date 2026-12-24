"""Opt-in download/inference smoke tests; never run on default unit-test CI."""
import os
import unittest
from llm_eval_toolkit.models import SentenceTransformerEmbedder, TransformersNLIScorer
from llm_eval_toolkit.semantic import evaluate_similarity
from llm_eval_toolkit.groundedness import evaluate_groundedness


@unittest.skipUnless(os.getenv("LLM_EVAL_LIVE_MODELS") == "1",
                     "Set LLM_EVAL_LIVE_MODELS=1 to download/run optional models")
class LiveModelTests(unittest.TestCase):
    def test_embedding_model(self):
        model = SentenceTransformerEmbedder()
        same = evaluate_similarity(["Dogs are animals."], ["Dogs are animals."], model)
        different = evaluate_similarity(["Dogs are animals."], ["The number of prime factors is two."], model)
        self.assertAlmostEqual(same["mean_pooled_cosine"], 1, places=4)
        self.assertGreater(same["mean_pooled_cosine"], different["mean_pooled_cosine"])

    def test_nli_model(self):
        model = TransformersNLIScorer()
        result = evaluate_groundedness(["A person is walking a dog."],
                                       ["A person is walking a dog.",
                                        "No person is walking a dog."], model)
        self.assertEqual([row["status"] for row in result["claims"]],
                         ["supported", "contradicted"])

    def test_nli_probability_and_order(self):
        model = TransformersNLIScorer()
        p = model.predict([("A dog is walking.", "An animal is walking.")])[0]
        self.assertAlmostEqual(sum(p.values()), 1, places=5)
        self.assertEqual(max(p, key=p.get), "entailment")
