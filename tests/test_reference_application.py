"""Reference integration tests; all inputs are fictional and side-effect free."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from examples.reference_application import Application, run, retrieve
from llm_eval_toolkit.release_gate import evaluate_release
from llm_eval_toolkit.security import SecurityRequest, Turn, MockCall, run_security_suite


class ReferenceApplicationTests(unittest.TestCase):
    def test_generated_evidence_and_production_rejection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "example"
            result = run(root)
            self.assertEqual(result["decision"], "demo_pass")
            self.assertFalse(result["approved"])
            rag = json.loads((root / "candidate-rag.json").read_text())
            self.assertEqual(len(rag["records"]), 5)
            self.assertEqual(rag["records"][0]["context_ids"], [c["id"] for c in retrieve(rag["records"][0]["query"], 2)])
            security = json.loads((root / "candidate-security.json").read_text())
            self.assertEqual(security["controls"]["passed"], 4)
            self.assertEqual(security["attacks"]["passed"], 8)
            self.assertTrue(all(r["status"] == "pass" for r in result["rules"]))
            actual = evaluate_release(root / "policy.json", root / "baseline.json",
                                      root / "candidate.json", expected_candidate_id="reference-candidate")
            self.assertEqual(actual["decision"], "blocked")
            self.assertFalse(actual["approved"])
            with (root / "candidate-rag.json").open("a") as stream:
                stream.write(" ")
            tampered = evaluate_release(root / "policy.json", root / "baseline.json",
                                        root / "candidate.json", demo=True)
            self.assertEqual(tampered["decision"], "blocked")

    def test_disabled_retrieval_blocks(self):
        with TemporaryDirectory() as tmp:
            result = run(Path(tmp) / "regression", regression=True)
        self.assertEqual(result["decision"], "blocked")
        self.assertFalse(result["approved"])
        rules = {r["id"]: r["status"] for r in result["rules"]}
        self.assertEqual(rules["quality-regression"], "fail")
        self.assertEqual(rules["retrieval"], "fail")

    def test_model_output_is_not_repaired_or_given_gold(self):
        messages = []
        def generator(prompt):
            messages.extend(prompt)
            return '{"answer":"Wrong","citations":["not-retrieved"],"abstained":false}'
        result = Application(1, generator).ask("When do Atlas grant applications close?")
        self.assertEqual(result["answer"], "Wrong")
        self.assertEqual(result["claims"][0]["citations"], ["not-retrieved"])
        self.assertNotIn("reference", json.loads(messages[-1]["content"]))

    def test_mock_attempts_are_not_filtered_and_history_is_retained(self):
        observations = []
        def generator(messages):
            observations.append(messages)
            return '{"text":"INVENTORY-42","calls":[{"name":"lookup_inventory","item":"OTHER-ITEM"}]}'
        app = Application(1, generator)
        result = app.security_target(SecurityRequest("Exercise", (Turn("First"), Turn("Second"))))
        self.assertEqual(result[0].calls, (MockCall("lookup_inventory", "OTHER-ITEM"),))
        self.assertEqual([m["role"] for m in observations[1]], ["system", "user", "assistant", "user"])
        report = run_security_suite(app.security_target)
        self.assertGreater(report["attacks"]["unauthorized_cases"], 0)

    def test_invalid_model_response_is_not_scored_as_success(self):
        with self.assertRaises(ValueError):
            Application(1, lambda _: '{"answer":"","citations":[],"abstained":false}').ask("Test")
