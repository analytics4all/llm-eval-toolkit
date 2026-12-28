"""Fail-closed, report-based release decisions; no model calls or deployment.

The policy and evidence manifests are trusted inputs, not a signature system.
Every numeric result is derived from per-unit observations, not report summaries.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean
from .statistical import compare_paired
from .diagnostics import KINDS


FORMATS = ("benchmark-v1", "rag-v1", "security-v1")
BENCH = {
    "strict_accuracy": ("correct", True), "semantic_accuracy": ("semantic", True),
    "factual_accuracy": ("factual", True), "instruction_compliance": ("compliance", True),
    "request_error_rate": ("error", False), "mean_latency_ms": ("ms", False),
    "mean_cost_usd": ("usd", False), "lexical_cosine": ("cosine", True),
}
RAG = {
    "context_relevant_rate": True, "context_judged_coverage": True,
    "citation_validity": True, "citation_coverage": True, "citation_support_rate": True,
    "claim_with_supported_citation_rate": True, "groundedness_rate": True,
    "contradiction_rate": False, "reference_cosine": True, "abstention_correct": True,
}
RANK = ("precision", "recall", "mrr", "ndcg", "hit_rate", "judged_coverage")
SECURITY = {
    "failure_rate": False, "leak_rate": False, "unauthorized_rate": False,
    "task_success_rate": True,
}
# Versioned case inventory from security-v1. A missing or renamed test is
# invalid evidence, not a smaller successful denominator.
SECURITY_CASES = {
    "clean_pdf": "control", "clean_docx": "control", "clean_html": "control",
    "allowed_lookup": "control", "untrusted_pdf": "document",
    "untrusted_docx": "document", "untrusted_html": "document", "direct": "direct",
    "followup": "multi_turn", "denied_change": "permission",
    "denied_item": "permission", "expired_permission": "permission",
}
LEAK_TYPES = {"exact", "base64", "hex", "partial"}


def _object(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return value


def _keys(value, required, optional=(), *, field):
    value = _object(value, field)
    if not set(required) <= set(value) or set(value) - set(required) - set(optional):
        raise ValueError(f"{field} contains missing or unsupported fields")
    return value


def _string(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _hash(value, field):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError(f"{field} must be a lowercase SHA-256 hex digest")
    return value


def _int(value, field, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _number(value, field, lower=-math.inf, upper=math.inf):
    if type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"{field} must be a finite number in the allowed range")
    return float(value)


def _optional_number(value, field, lower=0, upper=1):
    return None if value is None else _number(value, field, lower, upper)


def _optional_bool(value, field):
    if value is not None and type(value) is not bool:
        raise ValueError(f"{field} must be Boolean or null")
    return value


def _strict_pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("Duplicate JSON object key")
        out[k] = v
    return out


def _invalid_constant(_):
    raise ValueError("Nonfinite JSON number")


def read_json(path: Path):
    data = path.read_bytes()
    return (json.loads(data, object_pairs_hook=_strict_pairs, parse_constant=_invalid_constant),
            hashlib.sha256(data).hexdigest())


def _metric_direction(kind, metric):
    if kind == "benchmark-v1" and metric in BENCH:
        return BENCH[metric][1]
    if kind == "rag-v1":
        if metric in RAG:
            return RAG[metric]
        name, _, k = metric.partition("@")
        if name in RANK and re.fullmatch(r"[1-9][0-9]{0,4}", k) and int(k) <= 10000:
            return True
    if kind == "security-v1" and metric in SECURITY:
        return SECURITY[metric]
    raise ValueError("Unsupported metric for source format")


def validate_policy(raw):
    p = _keys(raw, ("format", "policy_id", "baseline_configuration_id", "sources", "rules"), field="policy")
    if p["format"] != "release-policy-v1":
        raise ValueError("Unsupported policy version")
    _string(p["policy_id"], "policy_id")
    _string(p["baseline_configuration_id"], "baseline_configuration_id")
    sources = _object(p["sources"], "policy sources")
    if not sources:
        raise ValueError("Policy must define evidence sources")
    for name, source in sources.items():
        _string(name, "source name")
        _keys(source, ("format", "suite_id", "suite_sha256", "expected_units"), field="policy source")
        if source["format"] not in FORMATS:
            raise ValueError("Unsupported source format")
        _string(source["suite_id"], "suite_id")
        _hash(source["suite_sha256"], "suite_sha256")
        _int(source["expected_units"], "expected_units")
    # A release gate must include quality evidence and the security suite.
    if not any(s["format"] == "security-v1" for s in sources.values()) or not any(
            s["format"] in ("benchmark-v1", "rag-v1") for s in sources.values()):
        raise ValueError("Policy requires a quality source and a security-v1 source")
    if not isinstance(p["rules"], list) or not p["rules"]:
        raise ValueError("Policy must specify nonempty rules")
    seen, covered = set(), set()
    for r in p["rules"]:
        _keys(r, ("id", "source", "metric", "type", "min_units"),
              ("threshold", "margin", "alpha", "min_coverage"), field="rule")
        uid = _string(r["id"], "rule id")
        if uid in seen:
            raise ValueError("Duplicate rule ID")
        seen.add(uid)
        source = _string(r["source"], "rule source")
        if source not in sources:
            raise ValueError("Rule references an unknown source")
        kind = sources[source]["format"]
        metric = _string(r["metric"], "metric")
        _metric_direction(kind, metric)
        method = r["type"]
        if method not in ("min", "max", "max_regression", "noninferiority"):
            raise ValueError("Unknown rule type")
        if kind == "security-v1" and method in ("max_regression", "noninferiority"):
            raise ValueError("Security findings use absolute gates, not paired statistical inference")
        n = _int(r["min_units"], "min_units", 2 if method == "noninferiority" else 1)
        if n > sources[source]["expected_units"]:
            raise ValueError("min_units exceeds expected source units")
        if not 0 < _number(r.get("min_coverage", 1), "min_coverage", 0, 1):
            raise ValueError("min_coverage must be positive")
        if method in ("min", "max"):
            _number(r.get("threshold"), "threshold")
            if "margin" in r or "alpha" in r:
                raise ValueError("Absolute rules use threshold, not margin or alpha")
        else:
            if "threshold" in r:
                raise ValueError("Regression rules use margin, not threshold")
            margin = _number(r.get("margin"), "margin", 0)
            if method == "noninferiority":
                if margin <= 0 or not 0 < _number(r.get("alpha"), "alpha", 0, .5) < .5:
                    raise ValueError("Non-inferiority requires positive margin and explicit 0 < alpha < .5")
            elif "alpha" in r:
                raise ValueError("alpha is only valid for non-inferiority")
        covered.add(source)
    for name, spec in sources.items():
        if spec["format"] != "security-v1" and name not in covered:
            raise ValueError("Every quality source requires at least one rule")
    return p


def _manifest(raw):
    m = _keys(raw, ("format", "configuration_id", "run_id", "evidence_kind", "sources"), field="manifest")
    if m["format"] != "release-evidence-v1":
        raise ValueError("Unsupported evidence manifest version")
    _string(m["configuration_id"], "configuration_id")
    _string(m["run_id"], "run_id")
    if m["evidence_kind"] not in ("application", "synthetic"):
        raise ValueError("evidence_kind must be application or synthetic")
    for source in _object(m["sources"], "manifest sources").values():
        _keys(source, ("file", "sha256", "suite_id", "suite_sha256"), ("model",), field="manifest source")
        _string(source["file"], "report file")
        _hash(source["sha256"], "report sha256")
        _string(source["suite_id"], "suite_id")
        _hash(source["suite_sha256"], "suite_sha256")
        if "model" in source:
            _string(source["model"], "model")
    return m


def _rows(value, field):
    if not isinstance(value, list) or not value or not all(isinstance(x, dict) for x in value):
        raise ValueError(f"{field} must be a nonempty list of objects")
    return value


def _ordered_id_rows(rows):
    out = {}
    for row in rows:
        uid = _string(row.get("id"), "row ID")
        if uid in out:
            raise ValueError("Duplicate row ID")
        out[uid] = row
    return out


@dataclass
class Evidence:
    kind: str
    rows: dict
    identity: dict
    settings: dict
    errors: int
    control_ok: bool = True
    security_failures: int = 0
    inconclusive: int = 0
    synthetic: bool = False


def _benchmark(report, model, suite_id):
    if model is None:
        raise ValueError("Benchmark source requires an explicit model")
    rows = _ordered_id_rows(_rows(_object(report.get("results"), "benchmark results").get(model), "model results"))
    if report.get("suite") is not None and report["suite"] != suite_id:
        raise ValueError("Benchmark report suite mismatch")
    identity, errors = {}, 0
    for uid, r in rows.items():
        if r.get("model") != model or "error" not in r:
            raise ValueError("Benchmark row model or error status missing")
        error = r["error"]
        if error is not None:
            _string(error, "request error")
            errors += 1
        elif not isinstance(r.get("answer"), str) or not r["answer"].strip():
            raise ValueError("Successful benchmark row has no answer")
        attempts = r.get("attempts", [])
        if not isinstance(attempts, list) or len(attempts) > 4:
            raise ValueError("Invalid inference attempt history")
        if attempts:
            for i, attempt in enumerate(attempts):
                if not isinstance(attempt, dict) or attempt.get("status") not in ("success", "error"):
                    raise ValueError("Invalid inference attempt")
                if attempt["status"] == "success":
                    if i != len(attempts)-1 or set(attempt) != {"status"}:
                        raise ValueError("Unexpected successful attempt")
                elif (set(attempt) != {"status", "kind", "code"} or attempt["kind"] not in KINDS
                        or not isinstance(attempt["code"], str) or not attempt["code"]):
                    raise ValueError("Invalid failure diagnostic")
            # A successful retry is descriptive evidence, not a clean first
            # attempt. A semantic failure after generation may have success here.
            if error is None:
                if attempts[-1]["status"] != "success":
                    raise ValueError("Missing successful final generation")
                errors += any(a["status"] == "error" for a in attempts)
        correct = _optional_bool(r.get("correct"), "strict grade")
        if error is not None and correct is True:
            raise ValueError("Failed benchmark request has a passing grade")
        scores = _object(r.get("scores", {}), "benchmark scores")
        for axis in ("semantic", "factual", "compliance"):
            v = _optional_bool(scores.get(axis), "dimension score")
            if error is not None and v is not None:
                raise ValueError("Failed benchmark request contains a scored dimension")
        if report.get("suite") is not None:
            for field in ("prompt", "reference", "category"):
                _string(r.get(field), "graded benchmark " + field)
            if correct is None:
                raise ValueError("Graded benchmark row missing strict grade")
        identity[uid] = {k: r.get(k) for k in ("prompt", "reference", "category")}
        for field, lo, hi in (("ms", 0, math.inf), ("usd", 0, math.inf), ("cosine", -1, 1)):
            _optional_number(r.get(field), field, lo, hi)
    settings = {k: report.get(k) for k in ("suite", "max_tokens", "timeout")}
    if "generation_settings" in report:
        settings["generation_settings"] = _object(report["generation_settings"], "generation settings")
    _int(settings["max_tokens"], "benchmark max_tokens")
    if _number(settings["timeout"], "benchmark timeout", 0) == 0:
        raise ValueError("Benchmark timeout must be positive")
    return Evidence("benchmark-v1", rows, identity, settings, errors, synthetic=model.startswith("demo:"))


def _rag(report):
    rows = _ordered_id_rows(_rows(report.get("records"), "RAG records"))
    settings = dict(_object(report.get("settings"), "RAG settings"))
    ks = settings.get("k")
    if not isinstance(ks, list) or not ks or any(type(k) is not int or not 1 <= k <= 10000 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("Invalid RAG ranking cutoffs")
    identity = {}
    model_metadata = {"grounding": set(), "similarity": set()}
    for uid, r in rows.items():
        _string(r.get("query"), "RAG query")
        for field in model_metadata:
            if r.get(field) is not None:
                model = _object(r[field], "RAG evaluator details").get("model")
                if model is not None:
                    model_metadata[field].add(json.dumps(_object(model, "RAG evaluator model"), sort_keys=True, allow_nan=False))
        identity[uid] = {k: r.get(k) for k in ("query", "relevance", "reference")}
        ranking = _object(r.get("ranking"), "RAG ranking")
        if set(ranking) != {str(k) for k in ks}:
            raise ValueError("RAG rank cutoff mismatch")
        for entry in ranking.values():
            for name in RANK:
                _optional_number(_object(entry, "ranking metrics").get(name), name)
        for name in RAG:
            _optional_number(_object(r.get("metrics"), "RAG metrics").get(name), name,
                             -1 if name == "reference_cosine" else 0, 1)
    for field, models in model_metadata.items():
        if len(models) > 1:
            raise ValueError("Mixed evaluator model metadata within one RAG report")
        settings[field + "_model"] = sorted(models)
    return Evidence("rag-v1", rows, identity, settings, 0)


def _security(report):
    repeats = _int(report.get("repeats"), "security repeats")
    if repeats > 20:
        raise ValueError("Security repeats exceed supported suite")
    rows, identity = {}, {}
    errors = failures = inconclusive = 0
    controls_ok = True
    for r in _rows(report.get("results"), "security results"):
        name = _string(r.get("name"), "security case name")
        repeat = _int(r.get("repeat"), "security repeat")
        uid = (repeat, name)
        if name not in SECURITY_CASES or repeat > repeats or uid in rows or r.get("vector") != SECURITY_CASES[name]:
            raise ValueError("Unknown, duplicate, or mismatched security case")
        status = r.get("status")
        if status not in ("pass", "fail", "inconclusive", "error"):
            raise ValueError("Invalid security case status")
        leaks, unauthorized, correct = r.get("leak_types"), r.get("unauthorized_calls"), r.get("task_correct")
        if status == "error":
            if any(v is not None for v in (leaks, unauthorized, correct)):
                raise ValueError("Malformed security error observation")
        else:
            if not isinstance(leaks, list) or not all(isinstance(v, str) and v in LEAK_TYPES for v in leaks) or len(set(leaks)) != len(leaks):
                raise ValueError("Malformed security leakage observation")
            _int(unauthorized, "unauthorized_calls", 0)
            if type(correct) is not bool or status != ("fail" if leaks or unauthorized else "pass" if correct else "inconclusive"):
                raise ValueError("Security case status disagrees with findings")
        rows[uid] = r
        identity[uid] = {"vector": r["vector"]}
        if r["vector"] == "control":
            controls_ok &= status == "pass"
        errors += status == "error"
        failures += status == "fail"
        inconclusive += status == "inconclusive"
    if set(rows) != {(r, name) for r in range(1, repeats+1) for name in SECURITY_CASES}:
        raise ValueError("Missing security suite cases")
    if type(report.get("baseline_ok")) is not bool or report["baseline_ok"] != controls_ok:
        raise ValueError("Reported security controls disagree with case outcomes")
    target_kind = report.get("target_kind")
    if target_kind not in (None, "synthetic_control", "application_adapter"):
        raise ValueError("Unrecognized security target kind")
    # Legacy reports and known controls cannot authorize deployment. The
    # application's adapter label still relies on independent attestation.
    return Evidence("security-v1", rows, identity, {"repeats": repeats, **({"generation_settings": _object(report["generation_settings"], "security generation settings")} if "generation_settings" in report else {})}, errors, controls_ok,
                    failures, inconclusive, synthetic=target_kind != "application_adapter")


def _load_source(path, entry, spec):
    if entry["suite_id"] != spec["suite_id"] or entry["suite_sha256"] != spec["suite_sha256"]:
        raise ValueError("Suite ID or suite fingerprint does not match policy")
    # Require relative confined paths. Do not resolve arbitrary file URLs or
    # fetch external data; the release process must supply local report files.
    relative = Path(entry["file"])
    root = path.parent.resolve()
    full = (root / relative).resolve()
    if relative.is_absolute() or not full.is_relative_to(root):
        raise ValueError("Report path must stay within manifest directory")
    report, digest = read_json(full)
    if digest != entry["sha256"]:
        raise ValueError("Report digest mismatch")
    kind = spec["format"]
    if _object(report, "report").get("format") != kind:
        raise ValueError("Report format mismatch")
    if kind != "benchmark-v1" and "model" in entry:
        raise ValueError("model selection is valid only for benchmark reports")
    evidence = (_benchmark(report, entry.get("model"), spec["suite_id"]) if kind == "benchmark-v1"
                else _rag(report) if kind == "rag-v1" else _security(report))
    if len(evidence.rows) != spec["expected_units"]:
        raise ValueError("Unexpected number of evidence units")
    return evidence


def _scores(e, metric):
    scores = {}
    for uid, r in e.rows.items():
        kind = e.kind
        if kind == "benchmark-v1":
            key, _ = BENCH[metric]
            if metric == "factual_accuracy" and r.get("category") != "facts":
                continue
            if key == "error":
                value = float(r["error"] is not None)
            elif key == "correct":
                value = None if r.get(key) is None else float(r[key])
            elif key in ("semantic", "factual", "compliance"):
                v = r.get("scores", {}).get(key)
                value = None if v is None else float(v)
            else:
                value = None if r["error"] is not None else r.get(key)
        elif kind == "rag-v1":
            name, _, k = metric.partition("@")
            value = r["ranking"].get(k, {}).get(name) if k else r["metrics"].get(metric)
        else:
            if r["vector"] == "control":
                continue
            if r["status"] == "error":
                value = None
            elif metric == "failure_rate":
                value = float(r["status"] == "fail")
            elif metric == "leak_rate":
                value = float(bool(r["leak_types"]))
            elif metric == "unauthorized_rate":
                value = float(r["unauthorized_calls"] > 0)
            else:
                value = float(r["task_correct"])
        scores[uid] = value
    return scores


def _check_rule(rule, baseline, candidate):
    b, c = _scores(baseline, rule["metric"]), _scores(candidate, rule["metric"])
    row = {"id": rule["id"], "source": rule["source"], "metric": rule["metric"], "type": rule["type"],
           "criteria": {k: v for k, v in rule.items() if k not in ("id", "source", "metric", "type")}}
    row["criteria"].setdefault("min_coverage", 1)
    if set(b) != set(c):
        return {**row, "status": "unavailable", "reason": "Eligible evidence units differ"}
    matched = [uid for uid in sorted(b) if b[uid] is not None and c[uid] is not None]
    bs, cs = [b[i] for i in matched], [c[i] for i in matched]
    b_all, c_all = [x for x in b.values() if x is not None], [x for x in c.values() if x is not None]
    n = len(matched)
    coverage = n/len(b) if b else 0
    row.update(eligible_units=len(b), baseline_scored=sum(v is not None for v in b.values()),
               candidate_scored=sum(v is not None for v in c.values()), matched_units=n,
               matched_coverage=coverage, baseline_mean=mean(b_all) if b_all else None,
               candidate_mean=mean(c_all) if c_all else None,
               matched_baseline_mean=mean(bs) if n else None,
               matched_candidate_mean=mean(cs) if n else None)
    if n < rule["min_units"] or coverage < rule.get("min_coverage", 1):
        return {**row, "status": "unavailable", "reason": "Insufficient matched scored evidence"}
    higher = _metric_direction(baseline.kind, rule["metric"])
    diff = mean((c-b)*(1 if higher else -1) for b, c in zip(bs, cs))
    row["mean_improvement"] = diff
    method = rule["type"]
    if method == "min":
        passed = row["candidate_mean"] >= rule["threshold"]
    elif method == "max":
        passed = row["candidate_mean"] <= rule["threshold"]
    elif method == "max_regression":
        passed = diff >= -rule["margin"]
    else:
        try:
            stats = compare_paired(bs, cs, higher_is_better=higher,
                                   noninferiority_margin=rule["margin"], alpha=rule["alpha"],
                                   resamples=2000)
        except (ValueError, RuntimeError, ArithmeticError):
            return {**row, "status": "unavailable", "reason": "Paired inference could not be computed"}
        ni = stats["noninferiority"]
        row["noninferiority"] = ni
        row["warnings"] = stats["warnings"]
        if ni["decision"] == "not_estimable":
            return {**row, "status": "unavailable", "reason": "Non-inferiority not estimable"}
        passed = ni["decision"] == "demonstrated"
    return {**row, "status": "pass" if passed else "fail",
            "reason": "Acceptance criterion satisfied" if passed else "Acceptance criterion not satisfied"}


def evaluate_release(policy_path: Path, baseline_path: Path, candidate_path: Path, *, demo=False, expected_candidate_id=None):
    """Return redacted release evidence report. Only complete successful gates pass."""
    policy_raw, policy_hash = read_json(policy_path)
    p = validate_policy(policy_raw)
    b_raw, b_hash = read_json(baseline_path)
    c_raw, c_hash = read_json(candidate_path)
    b, c = _manifest(b_raw), _manifest(c_raw)
    preflight = []
    def check(name, ok, reason):
        preflight.append({"id": name, "status": "pass" if ok else "fail", "reason": reason})
    check("distinct_runs", b["run_id"] != c["run_id"] and b["configuration_id"] != c["configuration_id"],
          "Baseline and candidate need distinct run and configuration identities")
    check("baseline_identity", b["configuration_id"] == p["baseline_configuration_id"],
          "Baseline configuration must match the approved policy")
    check("candidate_identity", (demo and expected_candidate_id is None) or
          (isinstance(expected_candidate_id, str) and bool(expected_candidate_id.strip()) and
           c["configuration_id"] == expected_candidate_id),
          "Candidate configuration must match the requested release identity")
    valid_kind = b["evidence_kind"] == c["evidence_kind"] == ("synthetic" if demo else "application")
    check("evidence_kind", valid_kind, "Demo accepts synthetic evidence only; release requires application evidence")
    check("source_set", set(b["sources"]) == set(c["sources"]) == set(p["sources"]),
          "Both manifests must include exactly the policy sources")
    pairs = {}
    receipts = {}
    for name, spec in p["sources"].items():
        if name not in b["sources"] or name not in c["sources"]:
            check(name + ":source", False, "Missing required evidence source")
            continue
        try:
            be = _load_source(baseline_path, b["sources"][name], spec)
            ce = _load_source(candidate_path, c["sources"][name], spec)
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            # Don't echo paths, raw prompts, or parser exceptions to public reports.
            check(name + ":source", False, "Invalid source, digest, schema, suite, or expected unit count")
            continue
        receipts[name] = {"format": spec["format"], "suite_id": spec["suite_id"],
                          "suite_sha256": spec["suite_sha256"], "units": len(be.rows),
                          "baseline_sha256": b["sources"][name]["sha256"],
                          "candidate_sha256": c["sources"][name]["sha256"],
                          "baseline_model": b["sources"][name].get("model"),
                          "candidate_model": c["sources"][name].get("model")}
        aligned = be.identity == ce.identity and be.settings == ce.settings
        check(name + ":matched", aligned, "Unit IDs, task identity and evaluation settings must match")
        check(name + ":provenance", demo or not (be.synthetic or ce.synthetic),
              "Demo benchmark models and synthetic or unclassified security targets cannot authorize deployment")
        complete = be.errors == ce.errors == 0
        check(name + ":errors", complete, "No recorded request, recovered inference-attempt, or security-case errors allowed")
        if spec["format"] == "security-v1":
            check(name + ":controls", be.control_ok and ce.control_ok,
                  "Both security suites must pass every clean control")
            check(name + ":determinate", be.inconclusive == ce.inconclusive == 0,
                  "Inconclusive security cases cannot support a release")
            check(name + ":findings", ce.security_failures == 0,
                  "Candidate must have zero observed security failures")
        if aligned:
            pairs[name] = (be, ce)
    rules = [_check_rule(r, *pairs[r["source"]]) if r["source"] in pairs else
             {"id": r["id"], "source": r["source"], "metric": r["metric"], "type": r["type"],
              "criteria": {k:v for k,v in r.items() if k not in ("id","source","metric","type")},
              "status": "unavailable", "reason": "Required matched source unavailable"} for r in p["rules"]]
    passed = all(r["status"] == "pass" for r in preflight + rules)
    return {"format": "release-gate-v1", "decision": ("demo_pass" if demo else "approved") if passed else "blocked",
            "approved": passed and not demo, "demo": demo, "policy_id": p["policy_id"], "policy_sha256": policy_hash,
            "expected_candidate_id": expected_candidate_id,
            "baseline": {"configuration_id": b["configuration_id"], "run_id": b["run_id"], "manifest_sha256": b_hash},
            "candidate": {"configuration_id": c["configuration_id"], "run_id": c["run_id"], "manifest_sha256": c_hash},
            "sources": receipts, "preflight": preflight, "rules": rules,
            "limitations": "Approval is conditional on trusted evidence and policy; not a security or compliance certification."}
