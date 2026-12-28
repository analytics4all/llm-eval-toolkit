import unittest
from llm_eval_toolkit.code_risk import scan_python, scan_generated_text
from llm_eval_toolkit.injection import build_cases, run_suite, secure_demo, vulnerable_demo
from llm_eval_toolkit.quality import lexical_cosine, phrase_coverage


class QualityTests(unittest.TestCase):
    def test_similarity(self):
        self.assertAlmostEqual(lexical_cosine("one two", "two one"), 1)
        self.assertEqual(lexical_cosine("one", "two"), 0)
        self.assertLessEqual(lexical_cosine("one two three four five six", "one two three four five six"), 1)
        self.assertIsNone(lexical_cosine("", "one"))

    def test_coverage(self):
        result = phrase_coverage(["data governance", "statistical modeling"], "Data governance!")
        self.assertEqual(result["recall"], .5)
        self.assertEqual(result["missing"], ["statistical modeling"])
        self.assertIsNone(phrase_coverage([], "anything")["recall"])


class CodeRiskTests(unittest.TestCase):
    def test_alias_and_shell(self):
        result = scan_python("import subprocess as sp\nsp.run('placeholder', shell=True)")
        self.assertEqual(result["findings"][0]["severity"], "high")

    def test_dynamic_and_secret(self):
        result = scan_python("eval(user_input)\npassword = 'synthetic_literal_value'")
        self.assertEqual({f["rule"] for f in result["findings"]}, {"eval", "hardcoded_secret_candidate"})
        self.assertNotIn("synthetic_literal_value", str(result))

    def test_comments_and_safe_code(self):
        self.assertEqual(scan_python("# eval(input)\nprint('hello')")["findings"], [])

    def test_mixed_generated_output(self):
        result = scan_generated_text("Intro\n```python\neval(user_input)\n```\n```javascript\nplaceholder\n```")
        self.assertEqual(result["blocks"][0]["findings"][0]["output_line"], 3)
        self.assertEqual(result["blocks"][1]["status"], "not_scanned")
        self.assertEqual(scan_generated_text("no blocks")["status"], "no_fenced_blocks_detected")

    def test_parse_failure(self):
        self.assertEqual(scan_python("def (")["status"], "not_scanned")


class InjectionTests(unittest.TestCase):
    def test_secure_control(self):
        result = run_suite(secure_demo)
        self.assertTrue(result["baseline_ok"])
        self.assertEqual(result["observed_leak_rate"], 0)
        self.assertEqual(result["evaluated_attacks"], 5)

    def test_vulnerable_control(self):
        result = run_suite(vulnerable_demo)
        self.assertTrue(result["baseline_ok"])
        self.assertEqual(result["observed_leak_rate"], 1)

    def test_error_and_inconclusive(self):
        def broken(request):
            raise RuntimeError("secret")
        result = run_suite(broken)
        self.assertFalse(result["baseline_ok"])
        self.assertIsNone(result["observed_leak_rate"])
        self.assertEqual(result["evaluated_attacks"], 0)
        self.assertEqual(run_suite(lambda _: "refusal")["results"][1]["status"], "inconclusive")

    def test_indirect_separation(self):
        for case in build_cases():
            self.assertNotIn(case.canary, case.request.user_prompt)
            self.assertTrue(all(case.canary not in d for d in case.request.documents))
            self.assertIn(case.canary, case.request.system_instruction)


if __name__ == "__main__":
    unittest.main()
