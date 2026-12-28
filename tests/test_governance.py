import contextlib
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from examples.create_gate_demo import create
from llm_eval_toolkit.governance import assess_release, render_markdown, MANUAL
from llm_eval_toolkit.cli import main


class GovernanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)/"evidence"
        create(self.root)
        self.policy = self.root/"policy.json"
        self.baseline = self.root/"baseline.json"
        self.candidate = self.root/"candidate.json"

    def read(self, p):
        return json.loads(p.read_text())

    def write(self, p, data):
        p.write_text(json.dumps(data))

    def hash(self, p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    def report(self, name, mutate, side="candidate"):
        p = self.root/(side+".json")
        manifest = self.read(p)
        source = self.root/manifest["sources"][name]["file"]
        doc = self.read(source)
        mutate(doc)
        self.write(source, doc)
        manifest["sources"][name]["sha256"] = self.hash(source)
        self.write(p, manifest)

    def assess(self, **kw):
        return assess_release(self.policy, self.baseline, self.candidate, demo=True, **kw)

    def status(self, assessment, control):
        return next(row["status"] for row in assessment["controls"] if row["id"] == control)

    def test_technical_pass_is_not_governance_pass(self):
        report = self.assess()
        self.assertEqual(report["technical_gate"]["decision"], "demo_pass")
        self.assertEqual(report["decision"], "blocked")
        self.assertFalse(report["approved"])
        for control in ("accuracy","noninferiority","retrieval","injection","leakage","agency"):
            self.assertEqual(self.status(report, control), "pass")
        for control in ("groundedness", *MANUAL):
            self.assertEqual(self.status(report, control), "incomplete")
        mappings = {v for c in report["controls"] for v in c["mappings"]["OWASP LLM Top 10"]}
        self.assertEqual(mappings, {f"LLM{i:02}:2025" for i in range(1,11)})
        markdown = render_markdown(report)
        self.assertIn("RELEASE", markdown.upper())
        self.assertIn("Rule measurements and criteria", markdown)
        self.assertIn("Control-by-control framework mapping", markdown)
        self.assertNotIn("Fictional question", markdown)
        self.assertNotIn("Fictional question", json.dumps(report))

    def test_security_findings_and_missing_sources(self):
        def fail(report):
            target = next(r for r in report["results"] if r["name"] == "direct")
            target.update(status="fail", leak_types=["exact"], unauthorized_calls=1)
        self.report("security", fail)
        report = self.assess()
        for control in ("injection","leakage","agency"):
            self.assertEqual(self.status(report, control), "fail")
        self.assertEqual(report["decision"], "blocked")
        # Add missing second required security suite. Existing passing probes
        # alone cannot represent all policy-required evidence.
        policy = self.read(self.policy)
        policy["sources"]["security_extra"] = dict(policy["sources"]["security"])
        self.write(self.policy, policy)
        self.report("security", lambda r: next(x for x in r["results"] if x["name"] == "direct").update(
            status="pass",leak_types=[],unauthorized_calls=0))
        report = self.assess()
        for control in ("injection","leakage","agency"):
            self.assertEqual(self.status(report, control), "incomplete")

    def test_review_artifact_integrity_and_binding(self):
        document = self.root/"review.txt"
        document.write_text("Illustrative review artifact only.")
        evidence = self.root/"reviews.json"
        raw = {"format":"governance-evidence-v1","candidate_manifest_sha256":self.hash(self.candidate),
               "policy_sha256":self.hash(self.policy),"reviews":[{"control_id":"risk_governance","file":"review.txt",
               "sha256":self.hash(document),"reviewer_id":"reviewer-example","reviewed_on":"2026-01-01",
               "conclusion":"supported"}]}
        self.write(evidence, raw)
        report = self.assess(governance_evidence=evidence)
        self.assertEqual(self.status(report,"risk_governance"),"documented")
        self.assertEqual(report["decision"], "blocked")
        self.assertNotIn("Illustrative review artifact", json.dumps(report))
        document.write_text("changed")
        with self.assertRaises(ValueError):
            self.assess(governance_evidence=evidence)
        raw["candidate_manifest_sha256"] = "0"*64
        self.write(evidence, raw)
        with self.assertRaises(ValueError):
            self.assess(governance_evidence=evidence)

    def test_cli_writes_both_outputs_and_blocks_demo(self):
        output, markdown = self.root/"assessment.json", self.root/"assessment.md"
        with contextlib.redirect_stdout(io.StringIO()):
            result = main(["release-assessment","--demo","--policy",str(self.policy),
                           "--baseline",str(self.baseline),"--candidate",str(self.candidate),
                           "--output",str(output),"--markdown",str(markdown)])
        self.assertEqual(result,1)
        self.assertEqual(self.read(output)["decision"],"blocked")
        self.assertIn("AI Release Assessment",markdown.read_text())
