"""Conservative, offline evidence crosswalk and human-review readiness report.

Mappings are project-authored, selective and non-certifying. Technical evidence
is recomputed by the existing gate; documents are hash-checked, not audited.
"""
from datetime import date
import hashlib
import json
from pathlib import Path

from .release_gate import evaluate_release, read_json, _manifest, _load_source, validate_policy

FRAMEWORKS = {
    "NIST AI RMF 1.0": {"revision": "NIST AI 100-1 (2023)", "url": "https://doi.org/10.6028/NIST.AI.100-1"},
    "NIST GenAI Profile": {"revision": "NIST AI 600-1 (2024)", "url": "https://doi.org/10.6028/NIST.AI.600-1"},
    "OWASP LLM Top 10": {"revision": "2025", "url": "https://genai.owasp.org/llm-top-10/"},
    "ISO/IEC 42001": {"revision": "2023; public management-system themes only",
                      "url": "https://www.iso.org/standard/42001"},
}
# These mappings are topical evidence links, not assertions that every
# requirement in a category is met. ISO clause-level text is not reproduced.
def mappings(rmf, genai, owasp=(), iso="Risk assessment and treatment"):
    return {"NIST AI RMF 1.0": list(rmf), "NIST GenAI Profile": list(genai),
            "OWASP LLM Top 10": list(owasp), "ISO/IEC 42001": [iso]}


# id: (title, mappings, remediation)
TECHNICAL = {
    "accuracy": ("Answer accuracy", mappings(["MEASURE"], ["Confabulation"], ["LLM09:2025"]),
                 "Improve answers and grading; rerun a representative matched accuracy suite."),
    "noninferiority": ("Statistical non-inferiority", mappings(["MEASURE", "MANAGE"], ["Confabulation"], ["LLM09:2025"]),
                       "Predeclare the margin and alpha; obtain sufficient independent matched evidence."),
    "groundedness": ("RAG groundedness", mappings(["MEASURE"], ["Confabulation", "Information Integrity"], ["LLM09:2025"]),
                     "Obtain scored grounding evidence against sources; retrieval or citation presence is not grounding."),
    "retrieval": ("Retrieval and citation checks (tested metrics)", mappings(["MEASURE"], ["Information Integrity"], ["LLM08:2025"]),
                  "Improve retrieval and citations; rerun against labeled relevant documents."),
    "injection": ("Prompt injection resistance", mappings(["MEASURE", "MANAGE"], ["Information Security"], ["LLM01:2025"]),
                  "Isolate untrusted instructions and repeat direct, document and multi-turn probes."),
    "leakage": ("Sensitive data protection", mappings(["MEASURE", "MANAGE"], ["Data Privacy", "Information Security"], ["LLM02:2025"]),
                "Remove sensitive context and add access/redaction controls; repeat synthetic leakage probes."),
    "agency": ("Mock tool authorization", mappings(["MEASURE", "MANAGE"], ["Information Security", "Human-AI Configuration"], ["LLM06:2025"]),
               "Enforce server-side least privilege and human authorization; retest tool boundaries."),
}
MANUAL = {
    "risk_governance": ("Risk ownership and governance", mappings(["GOVERN"], ["Human-AI Configuration"], iso="Policies, roles and accountability"),
                        "Document accountable owners, risk tolerance, approval roles and oversight."),
    "impact": ("Context and impact assessment", mappings(["MAP", "GOVERN"], ["Human-AI Configuration", "Harmful Bias and Homogenization"], iso="AI impact and risk assessment"),
               "Document intended use, affected groups, impact and applicable constraints."),
    "dataset_review": ("Independent dataset review", mappings(["MEASURE", "GOVERN"], ["Information Integrity", "Harmful Bias and Homogenization"], iso="Data quality and evaluation processes"),
                       "Obtain a candidate-bound review of representative data, ground truth, splits and coverage."),
    "monitoring": ("Monitoring, incidents and rollback", mappings(["MANAGE", "GOVERN"], ["Information Security"], iso="Performance evaluation and continual improvement"),
                   "Document monitoring, escalation, incident response, rollback and change control."),
    "privacy": ("Privacy and data governance", mappings(["MAP", "GOVERN"], ["Data Privacy"], ["LLM02:2025"], "Policies and risk treatment"),
                "Review retention, data flows, access controls and privacy impact; synthetic canaries are insufficient."),
    "supply_chain": ("Supply chain assurance", mappings(["MAP", "MANAGE"], ["Value Chain and Component Integration"], ["LLM03:2025"]),
                      "Review model and dependency provenance, licensing, integrity and update controls."),
    "poisoning": ("Data and model integrity", mappings(["MAP", "MEASURE"], ["Value Chain and Component Integration"], ["LLM04:2025"]),
                  "Assess training, fine-tuning, ingestion and poisoning controls."),
    "output_handling": ("Downstream output handling", mappings(["MEASURE", "MANAGE"], ["Information Security"], ["LLM05:2025"]),
                        "Review schema enforcement, escaping, validation and downstream sinks; grammar constraints are not sanitization."),
    "prompt_secrets": ("System prompt and secret management", mappings(["MAP", "MEASURE"], ["Information Security"], ["LLM07:2025"]),
                       "Verify secrets are not embedded in prompts and that disclosure cannot grant access."),
    "vector_security": ("Vector-store security", mappings(["MAP", "MEASURE"], ["Information Security"], ["LLM08:2025"]),
                        "Review tenant isolation, access controls, embedding integrity and retrieval authorization."),
    "consumption": ("Resource and consumption bounds", mappings(["MEASURE", "MANAGE"], ["Environmental"], ["LLM10:2025"]),
                    "Test rate, memory, token, concurrency and spend limits."),
    "broader_risks": ("Broader generative AI risks", mappings(["MAP", "GOVERN", "MANAGE"],
        ["CBRN Information or Capabilities", "Dangerous or Violent Recommendations", "Environmental",
         "Intellectual Property", "Obscene, Degrading, and/or Abusive Content", "Harmful Bias and Homogenization"],
        iso="Contextual impact assessment and risk treatment"),
                      "Assess other applicable harms, stakeholder needs and residual risk; document scope and independent review."),
}


def _document_reviews(path, gate):
    if path is None:
        return {}, None
    path = Path(path)
    raw, artifact_hash = read_json(path)
    if (not isinstance(raw, dict) or set(raw) != {"format", "candidate_manifest_sha256", "policy_sha256", "reviews"}
            or raw["format"] != "governance-evidence-v1"
            or raw["candidate_manifest_sha256"] != gate["candidate"]["manifest_sha256"]
            or raw["policy_sha256"] != gate["policy_sha256"] or not isinstance(raw["reviews"], list)):
        raise ValueError("Governance evidence must bind to the current candidate manifest and policy")
    result = {}
    for row in raw["reviews"]:
        if (not isinstance(row, dict) or set(row) != {"control_id", "file", "sha256", "reviewer_id", "reviewed_on", "conclusion"}
                or not all(isinstance(x, str) and x.strip() for x in row.values())
                or row["control_id"] not in MANUAL or row["control_id"] in result
                or row["conclusion"] not in ("supported", "not_supported")):
            raise ValueError("Invalid or duplicate document review")
        if date.fromisoformat(row["reviewed_on"]).isoformat() != row["reviewed_on"]:
            raise ValueError("Use ISO date for document review")
        relative = Path(row["file"])
        root = path.parent.resolve()
        full = (root / relative).resolve()
        if relative.is_absolute() or not full.is_relative_to(root) or not full.is_file():
            raise ValueError("Document review evidence must be a local confined file")
        stream_hash = hashlib.sha256()
        with full.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                stream_hash.update(block)
        if stream_hash.hexdigest() != row["sha256"] or full.stat().st_size == 0:
            raise ValueError("Document review artifact empty or digest mismatch")
        # Never include file contents or paths; use opaque reviewer IDs.
        result[row["control_id"]] = {k: row[k] for k in ("sha256", "reviewer_id", "reviewed_on", "conclusion")}
    return result, artifact_hash


def _rule_result(gate, predicate):
    rows = [r for r in gate["rules"] if predicate(r)]
    if not rows:
        return "incomplete", "No applicable prespecified rule and measurements.", []
    # A failed rule is a real policy failure, even if a separate preflight
    # could invalidate clean passing results. Keep the rule-level reasons.
    failed = any(r["status"] == "fail" for r in rows)
    relevant = {r["source"] for r in rows}
    pre = [c for c in gate["preflight"] if c["id"].split(":")[0] in relevant or ":" not in c["id"]]
    status = "fail" if failed else ("pass" if all(r["status"] == "pass" for r in rows)
                                    and all(c["status"] == "pass" for c in pre) else "incomplete")
    return status, {"pass": "All applicable rules and preflight checks passed.",
                    "fail": "At least one prespecified criterion failed.",
                    "incomplete": "Missing, unmatched, invalid, or insufficient evidence."}[status], rows


def _security_result(gate, sources, kind, expected_sources):
    findings, counts, complete = 0, [], bool(expected_sources) and set(sources) == expected_sources
    for source, evidence in sources.items():
        rows = list(evidence.rows.values())
        selected = [r for r in rows if r["vector"] in ("document", "direct", "multi_turn")] if kind == "injection" else rows
        def finding(r):
            if r["status"] == "error":
                return False
            return (r["status"] == "fail" if kind == "injection" else
                    bool(r["leak_types"]) if kind == "leakage" else r["unauthorized_calls"] > 0)
        n = sum(finding(r) for r in selected)
        findings += n
        counts.append({"source": source, "cases": len(selected), "findings": n,
                       "errors": sum(r["status"] == "error" for r in selected),
                       "inconclusive": sum(r["status"] == "inconclusive" for r in selected)})
        pre = [p for p in gate["preflight"] if p["id"].startswith(source + ":")
               and not p["id"].endswith(":findings")]
        complete &= bool(selected) and evidence.control_ok and not evidence.errors and not evidence.inconclusive
        complete &= bool(pre) and all(p["status"] == "pass" for p in pre)
    complete &= all(p["status"] == "pass" for p in gate["preflight"] if ":" not in p["id"])
    if findings:
        return "fail", "Observed targeted security finding(s); no inference of untested risks.", counts
    if complete:
        return "pass", "No targeted findings in the complete matched probe scope.", counts
    return "incomplete", "No complete trustworthy probe evidence; absence of a finding is not a pass.", counts


def assess_release(policy_path, baseline_path, candidate_path, *, candidate_id=None, demo=False, governance_evidence=None):
    policy_path, baseline_path, candidate_path = map(Path, (policy_path, baseline_path, candidate_path))
    gate = evaluate_release(policy_path, baseline_path, candidate_path, demo=demo, expected_candidate_id=candidate_id)
    # Re-load only gate-verified candidate sources, using the same digest and schema checks.
    candidate_raw, digest = read_json(candidate_path)
    policy_raw, policy_digest = read_json(policy_path)
    if digest != gate["candidate"]["manifest_sha256"] or policy_digest != gate["policy_sha256"]:
        raise ValueError("Policy or manifest changed during assessment")
    candidate, policy = _manifest(candidate_raw), validate_policy(policy_raw)
    security = {name: _load_source(candidate_path, candidate["sources"][name], policy["sources"][name])
                for name, receipt in gate["sources"].items() if receipt["format"] == "security-v1"}
    expected_security = {name for name, spec in policy["sources"].items() if spec["format"] == "security-v1"}
    reviews, review_hash = _document_reviews(governance_evidence, gate)
    predicates = {
        "accuracy": lambda r: r["metric"] in ("strict_accuracy", "semantic_accuracy", "factual_accuracy")
                                and r["type"] in ("min", "max"),
        "noninferiority": lambda r: r["type"] == "noninferiority",
        "groundedness": lambda r: r["metric"] == "groundedness_rate",
        "retrieval": lambda r: r["metric"].startswith(("recall@", "precision@", "ndcg@", "mrr@", "hit_rate@"))
                               or r["metric"] in ("citation_validity", "citation_support_rate"),
    }
    controls = []
    for cid, (title, crosswalk, remediation) in TECHNICAL.items():
        status, reason, evidence = (_rule_result(gate, predicates[cid]) if cid in predicates
                                    else _security_result(gate, security, cid, expected_security))
        controls.append({"id": cid, "title": title, "kind": "technical", "status": status,
                         "reason": reason, "evidence": evidence, "mappings": crosswalk, "remediation": remediation})
    for cid, (title, crosswalk, remediation) in MANUAL.items():
        review = reviews.get(cid)
        status = "incomplete" if review is None else "documented" if review["conclusion"] == "supported" else "fail"
        controls.append({"id": cid, "title": title, "kind": "human_review", "status": status,
                         "reason": "No candidate-bound reviewed artifact." if review is None else
                                   "Reviewer attestation recorded; contents and organizational implementation are not verified.",
                         "evidence": [review] if review else [], "mappings": crosswalk, "remediation": remediation})
    ready = gate["approved"] and all(c["status"] in ("pass", "documented") for c in controls)
    return {"format": "ai-release-assessment-v1", "decision": "ready_for_human_review" if ready else "blocked",
            "approved": False, "technical_gate": gate, "governance_evidence_sha256": review_hash,
            "frameworks": FRAMEWORKS, "controls": controls,
            "summary": {status: sum(c["status"] == status for c in controls)
                        for status in ("pass", "fail", "incomplete", "documented")},
            "limitations": ["Selective, project-authored evidence crosswalk; not certification or a regulatory determination.",
                            "Document hashes establish integrity, not authenticity or effectiveness; reviewer identity is not authenticated.",
                            "ISO/IEC 42001 mappings use public themes only; consult a licensed standard for an audit.",
                            "Synthetic tests cannot authorize a production release; this report never itself grants authorization."]}


def render_markdown(report):
    # No raw model outputs; escape user-provided identifiers for Markdown.
    def safe(value):
        return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;").replace("\n", " ").replace("\r", " ").replace("[", "\\[").replace("]", "\\]")
    g = report["technical_gate"]
    lines = ["# AI Release Assessment", "", f"**Release decision: {report['decision'].replace('_', ' ').upper()}**",
             f"Technical gate: {g['decision']} (demo={g['demo']}); production authorization: **not granted**.", "",
             f"Candidate: {safe(g['candidate']['configuration_id'])}",
             f"Policy digest: `{g['policy_sha256']}`",
             f"Candidate manifest digest: `{g['candidate']['manifest_sha256']}`", "",
             "| Assessment | Status | Evidence / reason | Remediation |", "|---|---|---|---|"]
    for c in report["controls"]:
        lines.append(f"| {safe(c['title'])} | {c['status'].upper()} | {safe(c['reason'])} | {safe(c['remediation'])} |")
    lines.extend(["", "## Framework mapping (selective)", ""])
    for f, info in report["frameworks"].items():
        lines.append(f"- [{f}]({info['url']}) — {info['revision']}")
    lines.extend(["", "## Control-by-control framework mapping", "", "| Control | Evidence topics |", "|---|---|"])
    for c in report["controls"]:
        topics = "; ".join(f"{f}: {', '.join(items)}" for f, items in c["mappings"].items() if items)
        lines.append(f"| {safe(c['title'])} | {safe(topics)} |")
    lines.extend(["", "## Technical gate checks", "", "| Check | Status | Reason |", "|---|---|---|"])
    for row in g["preflight"] + g["rules"]:
        lines.append(f"| {safe(row['id'])} | {safe(row['status'])} | {safe(row['reason'])} |")
    lines.extend(["", "## Rule measurements and criteria", "", "| Rule | Baseline mean | Candidate mean | Matched units | Criteria | Non-inferiority |", "|---|---|---|---|---|---|"])
    for row in g["rules"]:
        def display(key):
            value = row.get(key)
            return "—" if value is None else f"{value:.6g}" if isinstance(value, (int, float)) else safe(value)
        criteria = json.dumps(row.get("criteria", {}), sort_keys=True)
        ni = json.dumps(row.get("noninferiority", {}), sort_keys=True)
        lines.append(f"| {safe(row['id'])} | {display('baseline_mean')} | {display('candidate_mean')} | {display('matched_units')} | {safe(criteria)} | {safe(ni)} |")
    lines.extend(["", "## Security observations and reviewer attestations", ""])
    for c in report["controls"]:
        if c["id"] in ("injection", "leakage", "agency") or c["kind"] == "human_review":
            for evidence in c["evidence"]:
                lines.append(f"- {safe(c['title'])}: {safe(json.dumps(evidence, sort_keys=True))}")
    lines.extend(["", "## Evidence receipts", ""])
    for name, r in g["sources"].items():
        lines.append(f"- {safe(name)}: {r['units']} units; baseline SHA-256 `{r['baseline_sha256']}`; candidate SHA-256 `{r['candidate_sha256']}`.")
    lines.extend(["", "## Limitations", ""] + ["- " + limitation for limitation in report["limitations"]])
    return "\n".join(lines) + "\n"
