"""Score saved Core 100 trials. Embeddings measure relatedness, never truth."""
from collections import defaultdict
from decimal import Decimal
from itertools import combinations, product
import json
import re
from statistics import mean

from .dimensions import meaning
from .grading import grade, validate_suite, SUITE
from .semantic import _normalize, _cosine
from .statistical import bootstrap_mean_ci


def conclusion(q, text):
    """Return a canonical answer when recoverable without guessing."""
    value = text.strip()
    if grade(q, value) or meaning(q, value) is True:
        return q["reference"]
    category = q["category"]
    if category == "hallucination":
        match = re.fullmatch(r'(?:label:\s*)?"?(un)?supported\.?"?', value, re.I)
        if match:
            return "UNSUPPORTED" if match[1] else "SUPPORTED"
    if category == "mathematics":
        match = re.fullmatch(r"(?:(?:the )?(?:answer|result)\s*(?:is|:)\s*)?"
                             r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))\.?", value, re.I)
        if match:
            return str(Decimal(match[1]).normalize())
    if category == "reasoning":
        short = value.casefold().removesuffix(".")
        if "yes or no" in q["prompt"].lower():
            return short if short in ("yes", "no") else None
        if re.fullmatch(r"[a-z]+|[+-]?\d+", short):
            return short
    if category == "facts" and meaning(q, value) is False:
        return value.casefold().removesuffix(".").split(" is ")[-1]
    return None


def key(row):
    return tuple(row[k] for k in ("model", "condition", "id", "trial"))


def compare(left, right, vectors, fact):
    """Within-condition unordered pairs or all cross-condition pairs."""
    pairs = combinations(left, 2) if right is None else product(left, right)
    values = defaultdict(list)
    for x, y in pairs:
        if x["error"] or y["error"]:
            continue
        a, b = x["answer"].strip(), y["answer"].strip()
        similarity = _cosine(vectors[a], vectors[b])
        values["cosine"].append(similarity)
        values["exact"].append(a == b)
        if a != b:
            values["changed_cosine"].append(similarity)
        u, v = x["conclusion"], y["conclusion"]
        if None in (u, v):
            continue
        values["agreement"].append(u == v)
        if a != b:
            values["changed_agreement"].append(u == v)
        if fact:
            correct = x["reference"]
            values["both_correct"].append(u == v == correct)
            values["fact_flip"].append((u == correct) != (v == correct))
            values["same_wrong"].append(u == v != correct)
    return {k: dict(value=mean(v), pairs=len(v)) for k, v in values.items()}


def analyze(report, questions, encoder, reviews=()):
    plan = report["plan"]
    models, names, repeats = plan["models"], plan["conditions"], plan["repeats"]
    items = {q["id"]: q for q in questions}
    validate_suite(items)
    if (report["format"] != "robustness-v1" or not items or len(items) != len(questions)
            or any(q.get("suite") != SUITE for q in questions) or len(items) != plan["prompts"]
            or not models or len(set(models)) != len(models) or repeats < 2
            or names[0] != "original" or len(set(names)) != len(names)):
        raise ValueError("Expected Core 100 robustness report and matching dataset")
    expected = set(product(models, names, items, range(1, repeats+1)))
    overrides = {}
    for review in reviews:
        if key(review) in overrides or key(review) not in expected:
            raise ValueError("Duplicate or unknown review")
        overrides[key(review)] = review
    groups = defaultdict(list)
    prompts = {}
    texts = {}
    for r in report["results"]:
        k = key(r)
        if k not in expected:
            raise ValueError("Unknown or duplicate trial")
        expected.remove(k)
        q = items[r["id"]]
        pk = r["condition"], r["id"]
        if (r["reference"] != q["reference"] or r["category"] != q["category"]
                or (r["condition"] == "original" and r["prompt"] != q["prompt"])
                or prompts.setdefault(pk, r["prompt"]) != r["prompt"]):
            raise ValueError("Mismatched prompts or references")
        groups[k[:3]].append(r)
        r.update(conclusion=None, conclusion_source="pending")
        if r["error"]:
            if k in overrides:
                raise ValueError("Cannot review failed requests")
            continue
        text = r["answer"].strip()
        if not text:
            raise ValueError("Empty successful response")
        texts[text] = None
        review = overrides.get(k)
        if review:
            label = review["conclusion"]
            if (review["answer"] != r["answer"] or review["prompt"] != r["prompt"]
                    or not review["reviewer"].strip() or
                    (label is not None and (not isinstance(label, str) or not label.strip()))):
                raise ValueError("Review must match the saved trial")
            r.update(conclusion=label, conclusion_source=review["reviewer"])
        else:
            label = conclusion(q, text)
            if label is not None:
                r.update(conclusion=label, conclusion_source="rule")
    if expected:
        raise ValueError("Missing trials")
    vectors = {t: _normalize(v) for t, v in zip(texts, encoder.encode(list(texts)), strict=True)} if texts else {}
    metrics = ["cosine", "exact", "changed_cosine", "agreement", "changed_agreement",
               "both_correct", "fact_flip", "same_wrong"]
    sections = []
    for name in names:
        for cross in ([False] if name == "original" else [False, True]):
            section = dict(condition=name, versus_original=cross, models={}, paired=[])
            sections.append(section)
            for m in models:
                details = {}
                for uid, q in items.items():
                    details[uid] = compare(groups[m, name, uid],
                                           groups[m, "original", uid] if cross else None,
                                           vectors, q["category"] == "facts")
                stats = {}
                for metric in metrics:
                    scores = [s[metric] for s in details.values() if metric in s]
                    stats[metric] = dict(value=mean(s["value"] for s in scores) if scores else None,
                                         prompts=len(scores), pairs=sum(s["pairs"] for s in scores))
                section["models"][m] = dict(stats=stats, by_prompt=details)
            for a, b in combinations(models, 2):
                left, right = [section["models"][m]["by_prompt"] for m in (a,b)]
                for metric in ("cosine", "agreement", "both_correct"):
                    diffs = [left[i][metric]["value"]-right[i][metric]["value"] for i in items
                             if metric in left[i] and metric in right[i]]
                    section["paired"].append(dict(first=a, second=b, metric=metric, n=len(diffs),
                        delta=bootstrap_mean_ci(diffs, resamples=2000, seed=42) if diffs else None))
    report["semantic"] = dict(encoder=getattr(encoder, "metadata", {}), sections=sections,
                              reviews=len(overrides), unique_answers=len(texts))
    return report


def run(args, encoder):
    def read(path):
        return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    data = analyze(json.loads(args.report.read_text(encoding="utf8")), read(args.dataset),
                   encoder, read(args.reviews) if args.reviews else [])
    with args.output.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    return 0
