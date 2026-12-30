"""Replicated prompt trials with paired, prompt-level wording comparisons."""
import json
import random
from collections import Counter
from statistics import mean

from .benchmark import generation_settings, measure, validate
from .grading import grade
from .statistical import bootstrap_mean_ci


def conditions(items):
    names = None
    for q in items.values():
        variants = q.get("variants", {})
        if not isinstance(variants, dict) or "original" in variants:
            raise ValueError("Use a variants object with names other than original")
        if names is None:
            names = list(variants)
        if set(names) != set(variants):
            raise ValueError("Provide the same variant names on every prompt")
        seen = {q["prompt"].strip()}
        for name, text in variants.items():
            if (not name.strip() or not isinstance(text, str) or not text.strip()
                    or text.strip() in seen):
                raise ValueError(f"Empty or duplicate variant for {q['id']}")
            seen.add(text.strip())
    return ["original", *names]


def add_variants(items, perturbations):
    """Generate optional variants without changing any reference or scoring rule."""
    for name in perturbations:
        for item in items.values():
            variants = item.setdefault("variants", {})
            if name in variants:
                raise ValueError(f"Duplicate condition {name}")
            prompt = item["prompt"]
            if name == "preface":
                variants[name] = "Please complete the following task.\n" + prompt
            elif name == "linebreak":
                start = max(prompt.rfind(mark) for mark in ("? ", ". ", ": "))
                if start < 0:
                    start = prompt.find(" ") - 1
                if start < 0:
                    raise ValueError(f"No internal space for {item['id']}")
                variants[name] = prompt[:start+1] + "\n" + prompt[start+2:]
            else:
                raise ValueError("Unknown perturbation")


def schedule(items, models, names, repeats, seed):
    rng = random.Random(seed)
    ids = list(items)
    for trial in range(1, repeats + 1):
        rng.shuffle(ids)
        for uid in ids:
            block = [(m, name) for m in models for name in names]
            rng.shuffle(block)
            for model, name in block:
                yield trial, uid, model, name


def run(args):
    if args.repeats < 2:
        raise ValueError("At least two repeats required")
    items, _ = validate(args)
    if args.perturb:
        conditions(items)
        add_variants(items, args.perturb)
    names = conditions(items)
    plan = dict(models=args.models, prompts=len(items), conditions=names, repeats=args.repeats,
                seed=args.seed, max_tokens=args.max_tokens, timeout=args.timeout,
                generation_settings=generation_settings(args),
                requests=len(items)*len(args.models)*len(names)*args.repeats)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    results = []
    with args.output.open("x", encoding="utf8") as stream:
        for trial, uid, model, name in schedule(items, args.models, names, args.repeats, args.seed):
            q = items[uid]
            prompt = q["prompt"] if name == "original" else q["variants"][name]
            r = measure(model, dict(q, prompt=prompt), args, None)
            correct = None
            if not r["error"] and "reference" in q:
                correct = grade(q, r["answer"]) if "suite" in q else r["answer"].strip() == q["reference"].strip()
            r.update(trial=trial, condition=name, prompt=prompt, reference=q.get("reference"),
                     correct=correct, category=q.get("category"))
            results.append(r)
        report = analyze(plan, results)
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report["summary"], indent=2))
    return int(any(r["error"] for r in results))


def average(values):
    valid = [x for x in values if x is not None]
    return mean(valid) if valid else None


def group_stats(rows):
    answers = [r["answer"].strip() for r in rows if not r["error"]]
    counts = Counter(answers)
    n = len(answers)
    passes = [r["correct"] for r in rows if r["correct"] is not None]
    return dict(success=n, errors=len(rows)-n, distinct=len(counts),
                agreement=sum(c*(c-1) for c in counts.values())/(n*(n-1)) if n > 1 else None,
                accuracy=average(passes), flipped=(len(set(passes)) > 1 if len(passes) >= 2 else None))


def cross_agreement(original, variant):
    """Probability that independent observed draws from the two conditions match."""
    a, b = (Counter(r["answer"].strip() for r in group if not r["error"])
            for group in (original, variant))
    if not a or not b:
        return None
    return sum(n*b[text] for text, n in a.items()) / (sum(a.values())*sum(b.values()))


def analyze(plan, results):
    summary, paired, details = {}, {}, {}
    for model in plan["models"]:
        groups = {}
        for r in results:
            if r["model"] == model:
                groups.setdefault(r["id"], {}).setdefault(r["condition"], []).append(r)
        stats = {uid: {name: group_stats(rows) for name, rows in group.items()}
                 for uid, group in groups.items()}
        details[model] = stats
        summary[model], paired[model] = {}, {}
        for name in plan["conditions"]:
            cells = [s[name] for s in stats.values()]
            summary[model][name] = dict(
                errors=sum(c["errors"] for c in cells),
                agreement=average(c["agreement"] for c in cells),
                comparable=sum(c["agreement"] is not None for c in cells),
                accuracy=average(c["accuracy"] for c in cells),
                scored=sum(c["accuracy"] is not None for c in cells),
                flips=sum(c["flipped"] is True for c in cells),
                flip_eligible=sum(c["flipped"] is not None for c in cells))
            if name == "original":
                continue
            for uid, group in groups.items():
                stats[uid][name]["cross"] = cross_agreement(group["original"], group[name])
            cross = [s[name]["cross"] for s in stats.values()]
            diffs = [s[name]["accuracy"]-s["original"]["accuracy"] for s in stats.values()
                     if all(s[k]["accuracy"] is not None and not s[k]["errors"]
                            for k in ("original", name))]
            paired[model][name] = dict(
                cross=average(cross), cross_n=sum(c is not None for c in cross),
                matched=len(diffs), improved=sum(d > 0 for d in diffs),
                declined=sum(d < 0 for d in diffs),
                delta=bootstrap_mean_ci(diffs, seed=plan["seed"], resamples=2000) if diffs else None)
    return dict(format="robustness-v1", plan=plan, summary=summary, comparisons=paired,
                by_prompt=details, results=results)
