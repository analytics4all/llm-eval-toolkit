"""Consensus on order-stable decisions, with the original panel as denominator."""
import json
from collections import Counter
from math import isfinite, sqrt
from statistics import mean
from types import SimpleNamespace

from . import human, judge


def rate(count, total):
    """95% Wilson interval, treating each item as one trial."""
    if not total:
        return dict(count=count, total=0, estimate=None, interval=None)
    p = count / total
    z = 1.95996398454
    center = count + z*z/2
    delta = z * sqrt(count*(1-p) + z*z/4)
    return dict(count=count, total=total, estimate=p,
                interval=[max(0, (center-delta)/(total+z*z)), min(1, (center+delta)/(total+z*z))])


def fleiss(matrix):
    if not matrix:
        return dict(items=0, estimate=None, observed=None, status="no_complete_items")
    n = len(matrix[0])
    if n < 2 or any(len(row) != n for row in matrix):
        raise ValueError("Fleiss kappa requires a complete panel")
    totals = Counter(v for row in matrix for v in row)
    expected = sum((k/(len(matrix)*n))**2 for k in totals.values())
    observed = mean(sum(k*(k-1) for k in Counter(row).values()) / (n*(n-1)) for row in matrix)
    return dict(items=len(matrix), observed=observed, expected=expected,
                estimate=(observed-expected)/(1-expected) if expected < 1 else None,
                status="ok" if expected < 1 else "constant_category")


def consensus(votes, weights):
    tally = Counter()
    for name, choice in votes.items():
        if choice is not None:
            tally[choice] += weights[name]
    for candidate, support in tally.items():
        if support > sum(weights.values())/2 and list(votes.values()).count(candidate) >= 2:
            return candidate
    return None


def inspect(report, models, rubric, items):
    if (report["format"] != judge.VERSION or report["study"] != judge.digest(items)
            or report["models"] != models or report["rubric"] != rubric
            or report["items"].keys() != items.keys()):
        raise ValueError("Mismatched judge study, protocol or rubric")
    rows, positions, lengths, statuses = {}, Counter(), Counter(), Counter()
    for uid, item in items.items():
        readings = report["items"][uid]["readings"]
        for r in readings:
            if r not in ({"error": "invalid"}, {"error": "provider"}):
                judge.parse(json.dumps(r), rubric)
        row = judge.combine(readings, models, rubric)
        rows[uid] = row
        statuses[row["status"]] += 1
        if "scores" in row:
            positions.update(r["preference"] for r in readings)
        sizes = {m: len(a.split()) for m, a in item["answers"].items()}
        if "preference" in row and len(set(sizes.values())) > 1:
            choice = row["preference"]
            lengths["tie" if choice == "tie" else
                    "longer" if choice == max(sizes, key=sizes.get) else "shorter"] += 1
    constant = [c for c in rubric if len({s[c] for row in rows.values()
                                         for s in row.get("scores", {}).values()}) == 1]
    return rows, dict(statuses=statuses, position=positions, length=lengths,
                      stable=rate(statuses["stable"], len(items)), constant_criteria=constant)


def validate(names, weights, models):
    if len(set(names)) != len(names) or len(names) < 2:
        raise ValueError("Provide at least two distinct judges")
    if set(names).intersection(models):
        raise ValueError("Choose judges independent of the evaluated models")
    if (len(weights) != len(names) or not isfinite(sum(weights))
            or any(w <= 0 for w in weights)):
        raise ValueError("Provide one finite positive weight per judge")


def aggregate(reports, weights, models, rubric, items):
    names = [r["judge"] for r in reports]
    validate(names, weights, models)
    assigned = dict(zip(names, weights))
    rows, stats, audit, complete = {}, {}, {}, []
    for report in reports:
        name = report["judge"]
        judge.validate_model(name, True)
        rows[name], stats[name] = inspect(report, models, rubric, items)
    for uid in sorted(items):
        votes = {n: rows[n][uid].get("preference") for n in names}
        flags = []
        if None in votes.values():
            flags.append("missing stable vote")
        else:
            complete.append(list(votes.values()))
        if len(set(votes.values()) - {None}) > 1:
            flags.append("judge disagreement")
        majority = consensus(votes, dict.fromkeys(names, 1))
        weighted = consensus(votes, assigned)
        if majority != weighted:
            flags.append("weight sensitive")
        audit[uid] = dict(votes=votes, majority=majority, weighted=weighted, flags=flags)
    coverage = {key: rate(sum(v[key] is not None for v in audit.values()), len(items))
                for key in ("majority", "weighted")}
    return dict(format="judge-panel-v1", study=judge.digest(items), models=models,
                weights=assigned, judges=stats, fleiss=fleiss(complete), coverage=coverage,
                items=audit, review=[uid for uid, v in audit.items() if v["flags"]])


def describe(stat):
    lo, hi = stat["interval"]
    return f'{stat["count"]}/{stat["total"]} ({stat["estimate"]:.1%}, 95% CI {lo:.1%}–{hi:.1%})'


def markdown(report):
    def counts(values, keys):
        return " / ".join(str(values.get(k, 0)) for k in keys)

    def cell(value):
        return str(value).replace("|", "&#124;").replace("<", "&lt;").replace("\n", " ")

    lines = ["# Judge reliability", "", "Machine agreement only. Human calibration remains pending.", "",
             "| Judge | Weight | Stable preferences | Order flips | Failed / abstained | A / B / tie | Longer / shorter / tie |",
             "|---|---:|---|---:|---|---|---|"]
    warnings = []
    for name, s in report["judges"].items():
        statuses = s["statuses"]
        lines.append(f'| {name} | {report["weights"][name]} | {describe(s["stable"])} | '
                     f'{statuses.get("disagreement", 0)} | {counts(statuses, ["failed", "abstained"])} | '
                     f'{counts(s["position"], ["A", "B", "tie"])} | '
                     f'{counts(s["length"], ["longer", "shorter", "tie"])} |')
        if not s["length"]:
            warnings.append(f"- {name} had no stable votes on unequal lengths. Verbosity preference is unavailable.")
        if s["constant_criteria"]:
            warnings.append(f'- {name} gave constant averaged ratings for '
                            + ", ".join(map(cell, s["constant_criteria"])) + ".")
    k = report["fleiss"]
    value = f'{k["estimate"]:.3f}' if k["estimate"] is not None else (
        "undefined because all choices were identical" if k["items"] else "unavailable because no pair had a complete panel")
    lines.extend(["", *warnings, "", "## Consensus coverage", "",
                  f'- Majority decisions on {describe(report["coverage"]["majority"])}',
                  f'- Weighted decisions on {describe(report["coverage"]["weighted"])}',
                  f'- Fleiss’ κ is {value} ({k["items"]} complete pairs).',
                  f'- {len(report["review"])} pairs flagged for human review.', "",
                  "Intervals use Wilson limits assuming independent items. Coverage measures how often "
                  "a decision was possible. It does not measure accuracy. Position counts include both "
                  "calls from each fully scored pair. Length counts use stable votes on unequal word counts. "
                  "Content differences can confound length preferences.", "", "## Decision audit", ""])
    headers = ["Item", *report["judges"], "Majority", "Weighted", "Review reason"]
    lines.extend([" | ".join(headers), " | ".join(["---"] * len(headers))])
    for uid, item in report["items"].items():
        cells = [uid, *item["votes"].values(), item["majority"], item["weighted"], ", ".join(item["flags"])]
        lines.append(" | ".join(cell(v) if v else "—" for v in cells))
    return "\n".join(lines) + "\n"


def read_report(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=judge.unique_keys)


def run(args):
    models, rubric, items = judge.study_data(args.private)
    reports = [read_report(p) for p in args.reports or []]
    names = args.judges or [r["judge"] for r in reports]
    weights = args.weights or [1] * len(names)
    validate(names, weights, models)
    if not 0 < args.timeout < float("inf"):
        raise ValueError("Invalid timeout")
    for name in names:
        judge.validate_model(name, args.dry_run or bool(reports))
    result = aggregate(reports, weights, models, rubric, items) if reports else None
    if args.dry_run:
        print(json.dumps(dict(judges=names, items=len(items), weights=weights,
                              requests=0 if reports else 2 * len(names) * len(items))))
        return
    out = args.output
    out.mkdir(mode=0o700)
    if result is None:
        for i, name in enumerate(names, 1):
            path = out / f"judge-{i}.json"
            judge.run(SimpleNamespace(private=args.private, model=name, output=path, dry_run=False,
                                      calibration=None, timeout=args.timeout), allow_failed=True)
            reports.append(read_report(path))
        result = aggregate(reports, weights, models, rubric, items)
    if result["review"]:
        packets = read_report(args.private)["packets"]
        spec = dict(models=models, rubric=rubric, reviewers=[p["reviewer"] for p in packets],
                    items=[dict(id=uid, **items[uid]) for uid in result["review"]])
        source = out / "escalations.json"
        source.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        result["assignments"] = human.prepare(source, out / "review", copies=len(packets))
    (out / "panel.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "report.md").write_text(markdown(result), encoding="utf-8")
    print(f'{len(result["review"])} of {len(items)} pairs queued for review. See {out / "report.md"}')
