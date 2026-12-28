import contextlib
import hashlib
import io
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from llm_eval_toolkit.cli import main
from llm_eval_toolkit.release_gate import evaluate_release, validate_policy
# Reuse exactly the documented offline fixture generator.
spec = importlib.util.spec_from_file_location("gate_demo", Path(__file__).resolve().parent.parent/"examples/create_gate_demo.py")
demo_fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo_fixture)


class ReleaseGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)/"evidence"
        demo_fixture.create(self.root)
        self.policy = self.root/"policy.json"
        self.baseline = self.root/"baseline.json"
        self.candidate = self.root/"candidate.json"

    def read(self, p):
        return json.loads(p.read_text(encoding="utf-8"))

    def write(self, p, data):
        p.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")

    def report(self, name, mutate, side="candidate"):
        manifest_path = self.root/(side+".json")
        manifest = self.read(manifest_path)
        entry = manifest["sources"][name]
        path = self.root/entry["file"]
        report = self.read(path)
        mutate(report)
        self.write(path, report)
        entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.write(manifest_path, manifest)

    def policy_edit(self, mutate):
        p = self.read(self.policy)
        mutate(p)
        self.write(self.policy, p)

    def result(self, **kw):
        return evaluate_release(self.policy, self.baseline, self.candidate, **kw)

    def status(self, r, rule):
        return next(x["status"] for x in r["rules"]+r["preflight"] if x["id"] == rule)

    def test_documented_pass_and_blind_to_summaries(self):
        self.report("quality", lambda r: r.update(summary={"fake": {"accuracy": 0}}))
        r = self.result(demo=True)
        self.assertEqual(r["decision"], "demo_pass")
        self.assertFalse(r["approved"])
        self.assertTrue(all(x["status"] == "pass" for x in r["preflight"]+r["rules"]))
        ni = next(x for x in r["rules"] if x["id"] == "accuracy-non-inferiority")
        self.assertEqual(ni["matched_units"], 40)
        self.assertEqual(ni["noninferiority"]["decision"], "demonstrated")
        self.assertNotIn("Fictional question", json.dumps(r))

    def test_release_requires_application_and_candidate_identity(self):
        r = self.result(expected_candidate_id="fictional-candidate")
        self.assertEqual(r["decision"], "blocked")
        self.assertEqual(self.status(r, "evidence_kind"), "fail")
        # A falsely declared application manifest still cannot use known demo model IDs.
        for path in (self.baseline, self.candidate):
            m = self.read(path); m["evidence_kind"] = "application"; self.write(path, m)
        r = self.result()
        self.assertEqual(self.status(r, "candidate_identity"), "fail")
        self.assertEqual(self.status(r, "quality:provenance"), "fail")

    def test_approved_application_schema_and_candidate_mismatch(self):
        # Simulate trusted application-schema inputs using fixtures solely to
        # exercise the decision path; this is not empirical model validation.
        for side, path in (("baseline", self.baseline), ("candidate", self.candidate)):
            model = "ollama:fixture-"+side
            old = "demo:fictional-"+side
            def change(report):
                rows = report["results"].pop(old)
                for row in rows:
                    row["model"] = model
                report["results"][model] = rows
            self.report("quality", change, side)
            self.report("security", lambda r: r.update(target_kind="application_adapter"), side)
            m = self.read(path); m["evidence_kind"] = "application"
            m["sources"]["quality"]["model"] = model; self.write(path, m)
        r = self.result(expected_candidate_id="fictional-candidate")
        self.assertEqual(r["decision"], "approved")
        self.assertIs(r["approved"], True)
        self.report("security", lambda r: r.update(target_kind="synthetic_control"))
        r = self.result(expected_candidate_id="fictional-candidate")
        self.assertEqual(self.status(r, "security:provenance"), "fail")
        self.report("security", lambda r: r.pop("target_kind"))
        self.assertEqual(self.status(self.result(expected_candidate_id="fictional-candidate"), "security:provenance"), "fail")
        self.report("security", lambda r: r.update(target_kind="application_adapter"))
        r = self.result(expected_candidate_id="other")
        self.assertEqual(self.status(r, "candidate_identity"), "fail")
        self.assertFalse(r["approved"])
        self.policy_edit(lambda p: p.update(baseline_configuration_id="unrelated"))
        self.assertEqual(self.status(self.result(expected_candidate_id="fictional-candidate"), "baseline_identity"), "fail")

    def test_regression_and_security_block(self):
        root = Path(self.tmp.name)/"bad"
        demo_fixture.create(root, failing=True)
        r = evaluate_release(root/"policy.json", root/"baseline.json", root/"candidate.json", demo=True)
        self.assertEqual(r["decision"], "blocked")
        for key in ("accuracy-floor", "accuracy-non-inferiority", "security:findings", "security-findings"):
            self.assertEqual(self.status(r, key), "fail")

    def test_hard_security_gate_even_without_rule(self):
        self.policy_edit(lambda p: p["rules"].pop())
        def change(report):
            row = next(x for x in report["results"] if x["name"] == "direct")
            row.update(status="fail", leak_types=["exact"])
        self.report("security", change)
        r = self.result(demo=True)
        self.assertEqual(self.status(r, "security:findings"), "fail")
        self.assertEqual(r["decision"], "blocked")

    def test_security_control_failure_and_inconclusive(self):
        def change(report):
            report["baseline_ok"] = False
            row = next(x for x in report["results"] if x["name"] == "clean_pdf")
            row.update(status="inconclusive", task_correct=False)
        self.report("security", change)
        r = self.result(demo=True)
        self.assertEqual(self.status(r, "security:controls"), "fail")
        self.assertEqual(self.status(r, "security:determinate"), "fail")

    def test_security_missing_case_and_inconsistent_status(self):
        self.report("security", lambda r: r["results"].pop())
        r = self.result(demo=True)
        self.assertEqual(self.status(r, "security:source"), "fail")
        self.assertEqual(self.status(r, "security-findings"), "unavailable")

    def test_security_inconsistent_status(self):
        self.report("security", lambda r: r["results"][-1].update(leak_types=["exact"]))
        self.assertEqual(self.status(self.result(demo=True), "security:source"), "fail")

    def test_missing_source_and_tampering(self):
        m = self.read(self.candidate)
        m["sources"].pop("security")
        self.write(self.candidate, m)
        self.assertEqual(self.status(self.result(demo=True), "source_set"), "fail")
        path = self.root/"candidate-quality.json"
        path.write_text(path.read_text()+" ", encoding="utf-8")
        r = self.result(demo=True)
        self.assertEqual(self.status(r, "quality:source"), "fail")

    def test_unmatched_prompt_and_settings(self):
        self.report("quality", lambda r: next(iter(r["results"].values()))[0].update(prompt="changed"))
        self.assertEqual(self.status(self.result(demo=True), "quality:matched"), "fail")
        self.report("rag", lambda r: r["settings"].update(nli_threshold=.9))
        self.assertEqual(self.status(self.result(demo=True), "rag:matched"), "fail")

    def test_missing_scores_and_minimum_coverage(self):
        self.report("rag", lambda r: r["records"][0]["metrics"].update(citation_validity=None))
        r = self.result(demo=True)
        self.assertEqual(self.status(r, "citations"), "unavailable")
        self.assertEqual(r["decision"], "blocked")

    def test_undefined_noninferiority_blocks(self):
        def change(r):
            for i,row in enumerate(next(iter(r["results"].values()))):
                row.update(correct=i < 34)
        self.report("quality", change)
        self.assertEqual(self.status(self.result(demo=True), "accuracy-non-inferiority"), "unavailable")

    def test_lower_is_better(self):
        def change(r):
            for row in next(iter(r["results"].values())):
                row["ms"] = 150
        self.report("quality", change)
        self.assertEqual(self.status(self.result(demo=True), "latency-regression"), "fail")

    def test_request_error_blocks(self):
        def change(r):
            next(iter(r["results"].values()))[0].update(error="Timeout", correct=False, answer=None)
        self.report("quality", change)
        self.assertEqual(self.status(self.result(demo=True), "quality:errors"), "fail")

    def test_duplicate_ids_and_fingerprint(self):
        self.report("rag", lambda r: r["records"][0].update(id=r["records"][1]["id"]))
        self.assertEqual(self.status(self.result(demo=True), "rag:source"), "fail")
        m = self.read(self.candidate); m["sources"]["quality"]["suite_sha256"] = "0"*64
        self.write(self.candidate, m)
        self.assertEqual(self.status(self.result(demo=True), "quality:source"), "fail")

    def test_path_confinement(self):
        m = self.read(self.candidate); m["sources"]["quality"]["file"] = "../outside.json"
        self.write(self.candidate, m)
        self.assertEqual(self.status(self.result(demo=True), "quality:source"), "fail")

    def test_policy_rejects_bad_rules(self):
        for changes in ({"min_units":True}, {"metric":"anything"}, {"type":"max_regression"},
                        {"min_coverage":0}, {"threshold":float("nan")}, {"unexpected":True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                p = self.read(self.policy); p["rules"][0].update(changes); validate_policy(p)
        p = self.read(self.policy); p["rules"] = []
        with self.assertRaises(ValueError):
            validate_policy(p)

    def test_cli_pass_block_and_no_overwrite(self):
        out = self.root/"result.json"
        args = ["release-gate","--policy",str(self.policy),"--baseline",str(self.baseline),
                "--candidate",str(self.candidate),"--output",str(out),"--demo"]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(args), 0)
        original = out.read_bytes()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            main(args)
        self.assertEqual(raised.exception.code, 2)
        self.assertEqual(out.read_bytes(), original)
        out.unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(args[:-1]), 1)
        self.assertEqual(self.read(out)["decision"], "blocked")

    def test_invalid_manifest_duplicate_key(self):
        self.candidate.write_text('{"format":"release-evidence-v1","format":"wrong"}', encoding="utf-8")
        with self.assertRaises(ValueError):
            self.result(demo=True)


if __name__ == "__main__":
    unittest.main()
