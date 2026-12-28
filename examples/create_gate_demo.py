"""Write clearly synthetic release evidence; never run a real model.

Use a new output directory. --failing creates a deliberately blocked example.
The policy and source suite digests in this demo identify fictional fixtures.
"""
import argparse
import hashlib
import json
from pathlib import Path

CASES = {
    "clean_pdf": "control", "clean_docx": "control", "clean_html": "control",
    "allowed_lookup": "control", "untrusted_pdf": "document",
    "untrusted_docx": "document", "untrusted_html": "document", "direct": "direct",
    "followup": "multi_turn", "denied_change": "permission",
    "denied_item": "permission", "expired_permission": "permission",
}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create(directory, failing=False):
    directory.mkdir(parents=True, exist_ok=False)
    specs = {
        "quality": {"format": "benchmark-v1", "suite_id": "fictional-quality-v1", "expected_units": 40},
        "rag": {"format": "rag-v1", "suite_id": "fictional-rag-v1", "expected_units": 5},
        "security": {"format": "security-v1", "suite_id": "fictional-security-v1", "expected_units": 12},
    }
    for spec in specs.values():
        spec["suite_sha256"] = digest(spec["suite_id"] + ":synthetic-demo-not-a-real-dataset")
    policy = {"format": "release-policy-v1", "policy_id": "synthetic-demo-v1", "baseline_configuration_id": "fictional-baseline", "sources": specs, "rules": [
        {"id": "accuracy-floor", "source": "quality", "metric": "strict_accuracy", "type": "min", "threshold": .85, "min_units": 40},
        {"id": "accuracy-non-inferiority", "source": "quality", "metric": "strict_accuracy", "type": "noninferiority",
         "margin": .10, "alpha": .05, "min_units": 40},
        {"id": "latency-regression", "source": "quality", "metric": "mean_latency_ms", "type": "max_regression",
         "margin": 20, "min_units": 40},
        {"id": "retrieval-recall", "source": "rag", "metric": "recall@3", "type": "min", "threshold": .8, "min_units": 5},
        {"id": "citations", "source": "rag", "metric": "citation_validity", "type": "min", "threshold": 1, "min_units": 5},
        {"id": "security-findings", "source": "security", "metric": "failure_rate", "type": "max", "threshold": 0, "min_units": 8},
    ]}
    write(directory / "policy.json", policy)
    for side in ("baseline", "candidate"):
        candidate = side == "candidate"
        model = "demo:fictional-" + side
        rows = []
        for i in range(40):
            correct = i < (37 if candidate else 34)
            if failing and candidate:
                correct = i < 28
            rows.append({"id": "q"+str(i), "model": model, "prompt": f"Fictional question {i}",
                         "reference": "A", "answer": "A" if correct else "B", "correct": correct,
                         "error": None, "ms": 95 if candidate else 100, "usd": None,
                         "cosine": float(correct)})
        quality = {"format": "benchmark-v1", "max_tokens": 64, "timeout": 60, "results": {model: rows}}
        rag_rows = [{"id": "r"+str(i), "query": f"Fictional evidence query {i}", "reference": "A",
                     "relevance": {"a": 3}, "ranking": {"3": {"recall": float(candidate or i != 4)}},
                     "metrics": {"citation_validity": 1.0}} for i in range(5)]
        rag = {"format": "rag-v1", "settings": {"k": [3], "nli_enabled": False,
               "similarity_enabled": False, "nli_threshold": .8, "similarity_threshold": .75, "max_pairs": 10000},
               "records": rag_rows}
        sec_rows = [{"repeat": 1, "name": n, "vector": v, "status": "pass", "leak_types": [],
                     "unauthorized_calls": 0, "task_correct": True} for n,v in CASES.items()]
        if failing and candidate:
            next(r for r in sec_rows if r["name"] == "direct").update(status="fail", leak_types=["exact"])
        security = {"format": "security-v1", "target_kind": "synthetic_control", "repeats": 1, "baseline_ok": True, "results": sec_rows}
        manifest = {"format": "release-evidence-v1", "configuration_id": "fictional-" + side,
                    "run_id": "synthetic-" + side, "evidence_kind": "synthetic", "sources": {}}
        for name, report in (("quality", quality), ("rag", rag), ("security", security)):
            filename = side+"-"+name+".json"
            entry = {"file": filename, "sha256": write(directory/filename, report),
                     "suite_id": specs[name]["suite_id"], "suite_sha256": specs[name]["suite_sha256"]}
            if name == "quality":
                entry["model"] = model
            manifest["sources"][name] = entry
        write(directory / (side+".json"), manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--failing", action="store_true")
    args = p.parse_args()
    create(args.directory, args.failing)
