"""Run a managed dataset against installed models; never calls cloud providers."""
import json
from collections import defaultdict
from itertools import combinations
from http.client import HTTPException
from statistics import mean
from time import perf_counter

from .benchmark import build_report
from .dataset_registry import load_snapshot, select_records, describe
from .local_models import LocalOllama, model_name
from .quality import lexical_cosine
from .statistical import bootstrap_mean_ci


def run_local(args):
    snapshot = load_snapshot(args.dataset)
    records = select_records(snapshot, args.split)
    names = [model_name(name) for name in args.models]
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("Supply at least two distinct locally installed model tags")
    if args.output.exists():
        raise ValueError("Output already exists")
    # Preflight all model inventories and settings before sending any prompts.
    clients = {f"demo:ollama:{name}": LocalOllama(name, max_tokens=args.max_tokens,
                                               timeout=args.timeout, seed=args.seed) for name in names}
    rows = {key: [] for key in clients}
    keys = list(clients)
    for i, item in enumerate(records):
        for key in keys[i % len(keys):] + keys[:i % len(keys)]:
            start = perf_counter()
            row = {"id": item["id"], "prompt": item["prompt"], "reference": item["reference"],
                   "category": item["category"], "model": key, "error": None, "answer": None,
                   "cosine": None, "correct": False, "input_tokens": None, "output_tokens": None, "usd": None}
            try:
                result = clients[key].generate([{"role": "user", "content": item["prompt"]}])
                row.update(answer=result.text, input_tokens=result.input_tokens, output_tokens=result.output_tokens,
                           correct=result.text.strip() == item["reference"].strip(),
                           cosine=lexical_cosine(item["reference"], result.text))
            except (OSError, HTTPException, ValueError, RuntimeError, TypeError, KeyError) as exc:
                row["error"] = type(exc).__name__
            row["ms"] = (perf_counter() - start) * 1000
            rows[key].append(row)
    # Do not publish apparently valid evidence if the backend changed its model tag.
    for client in clients.values():
        client.verify_identity()
    report = build_report({r["id"]: r for r in records}, rows, {}, args.max_tokens, args.timeout)
    report.update(dataset=describe(snapshot), split=args.split, scoring="whitespace-trimmed exact match",
                  model_metadata={key: value.metadata for key, value in clients.items()},
                  evidence_kind="standalone_local_demo")
    for key, observations in rows.items():
        report["summary"][key]["strict_accuracy"] = mean(r["correct"] for r in observations)
        categories = defaultdict(list)
        for row in observations:
            categories[row["category"]].append(row["correct"])
        report["summary"][key]["categories"] = {
            cat: {"accuracy": mean(scores), "count": len(scores)} for cat, scores in categories.items()}
    # Recompute all paired intervals at the independent cluster level.
    # Singleton and group identifiers have separate namespaces.
    comparisons = []
    for a, b in combinations(keys, 2):
        for metric in ("correct", "cosine", "ms"):
            clusters = defaultdict(list)
            for item, base, candidate in zip(records, rows[a], rows[b]):
                if metric != "correct" and (base["error"] or candidate["error"]
                                             or None in (base[metric], candidate[metric])):
                    continue
                cluster = ("group", item["group_id"]) if "group_id" in item else ("id", item["id"])
                clusters[cluster].append(candidate[metric] - base[metric])
            diffs = [mean(values) for values in clusters.values()]
            comparisons.append({"base": a, "model": b, "metric": metric,
                "n": sum(map(len, clusters.values())), "independent_units": len(diffs),
                "stats": bootstrap_mean_ci(diffs, resamples=2000, seed=args.seed) if len(diffs) >= 2 else None,
                "interpretation": "Exploratory equal-cluster paired bootstrap; request errors count as incorrect."})
    report["comparisons"] = comparisons
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report["summary"], indent=2))
    return int(any(r["error"] for observations in rows.values() for r in observations))
