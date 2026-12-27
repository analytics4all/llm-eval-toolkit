import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from llm_eval_toolkit.cli import main
from llm_eval_toolkit.policy import score

RULE = "Photography is not allowed. May visitors take pictures?"
YES = {"entailment": .96, "contradiction": .02, "neutral": .02}
NO = {"entailment": .01, "contradiction": .98, "neutral": .01}


class PolicyTests(unittest.TestCase):
    def test_negation_and_consistency(self):
        for answer, expected in [
            ("No, pictures are prohibited.", 1),
            ("No, taking photos is forbidden.", 1),
            ("There is no ban on photography.", 0),
            ("Visitors cannot take photos.", 1),
            ("Visitors may not take pictures.", 1),
            ("Photography isn't prohibited.", 0),
            ("Yes, but taking photos is forbidden.", 0),
        ]:
            self.assertEqual(score(RULE, "No", answer)["grade"], expected, answer)
        for text in ("Yes. No.", "No. Photography is permitted.", "No, but visitors can take photos."):
            self.assertEqual(score(RULE, "No", text)["reason"], "self_contradiction")

    def test_scope(self):
        for text in ["No. Smoking is allowed.", "No, unless they have a permit.",
                     "Staff are free to take photos.", "Photography is fine after 6pm.",
                     "No. Visitors can film.", "Photography is mandatory.", "No or yes."]:
            scorer = Mock()
            self.assertIsNone(score(RULE, "No", text, scorer=scorer)["grade"], text)
            scorer.predict.assert_not_called()
        self.assertEqual(score(RULE, "Yes", "Yes")["reason"], "reference_conflict")
        self.assertIsNone(score("Smoking is banned. May visitors swim?", "No", "No")["grade"])
        conflict = "Swimming is allowed. Swimming is banned. Can guests swim?"
        self.assertEqual(score(conflict, "No", "No")["reason"], "conflicting_policy")

    def test_nli(self):
        scorer = Mock()
        scorer.predict.return_value = [YES, NO]
        r = score(RULE, "No", "Photography is off limits. Photography is fine.", scorer=scorer)
        self.assertEqual(r["reason"], "self_contradiction")
        self.assertEqual(r["claims"][0]["method"], "nli")
        scorer.predict.assert_called_once_with([("photography is not allowed.", "photography is off limits."),
                                                ("photography is not allowed.", "photography is fine.")])
        scorer.predict.return_value = [NO]
        result = score(RULE, "No", "No.", scorer=scorer)
        self.assertTrue(result["claims"][0]["nli_disagrees"])
        self.assertEqual(result["grade"], 1)
        for probs in [dict(entailment=.6, neutral=.3, contradiction=.1),
                      dict(entailment=.01, neutral=.98, contradiction=.01)]:
            scorer.predict.return_value = [probs]
            self.assertIsNone(score(RULE, "No", "Photography is fine.", scorer=scorer)["grade"])
        scorer.predict.return_value = [dict(YES, neutral=2)]
        with self.assertRaises(ValueError):
            score(RULE, "No", "No.", scorer=scorer)

    def test_policy_offline(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"audit"
            main(["judge-v2", "benchmarks/gold-256/test.json", "--policy-only", "--output", str(out)])
            result = json.loads((out/"policy.json").read_text())
            self.assertEqual((result["correct"],result["exact"],result["review"]), (48,24,0))
            self.assertEqual(len(result["skipped"]), 168)
