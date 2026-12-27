"""Question-clustered comparisons, preserving both judges and both passes."""
import json
from collections import Counter
from itertools import combinations
from statistics import mean

from . import policy
from .protocol import STRATEGIES, evaluate, read_run, validate_cache
from .statistical import bootstrap_mean_ci


def paired_p(differences):
    """Exact two-sided sign-flip test on integer paired success differences."""
    counts = Counter({0: 1})
    for diff in differences:
        nxt = Counter()
        for total, n in counts.items():
            nxt[total+diff] += n
            nxt[total-diff] += n
        counts = nxt
    observed = abs(sum(differences))
    return sum(n for k, n in counts.items() if abs(k) >= observed) / sum(counts.values())


def contrasts(totals, judges):
    results = []
    for a, b in combinations(totals, 2):
        delta = [x-y for x, y in zip(totals[a], totals[b], strict=True)]
        results.append(dict(first=a, second=b, delta=mean(delta)/judges, p=paired_p(delta)))
    adjusted = 0
    for i, result in enumerate(sorted(results, key=lambda x: x["p"])):
        adjusted = max(adjusted, min(1, result["p"]*(len(results)-i)))
        result["holm"] = adjusted
    return results


def summarize(records):
    sums = {k: sum(r[k] for r in records) for k in
            ("exact", "preferred", "stable", "pick_stable", "correct", "valid", "fp", "fn",
             "calls", "tokens", "seconds")}
    return dict(n=len(records), positions=Counter(p for r in records for p in r["positions"]), **sums)


def compare(rows, paths, sim, thresholds=None, *, domain_aware=False, scorer=None, policy_threshold=.8):
    strategies = STRATEGIES + ("domain-aware",) if domain_aware else STRATEGIES
    validate_cache(rows, sim)
    policy_checks = {}
    if domain_aware:
        for row in rows:
            if row["group"] == "policy":
                policy_checks[row["id"]] = [
                    policy.score(row["prompt"], row["reference"], answer,
                                 scorer=scorer, threshold=policy_threshold) for answer in row["answers"]]
    audit = {}
    for path in paths:
        model, calls = read_run(rows, path)
        if model in audit:
            raise ValueError("Duplicate judge")
        cutoff = .65 if thresholds is None else thresholds[model]
        if type(cutoff) not in (int, float) or not 0 <= cutoff <= 1:
            raise ValueError("Invalid hybrid threshold")
        audit[model] = {s: [evaluate(r, s, calls, sim["values"][r["id"]], cutoff, policy_checks=policy_checks) for r in rows]
                        for s in strategies}
    if thresholds is not None and set(thresholds) != set(audit):
        raise ValueError("Thresholds must match the judge roster")
    if not audit:
        raise ValueError("No runs")
    stats, totals = {}, {}
    for s in strategies:
        records = [rec for model in audit.values() for rec in model[s]]
        totals[s] = [sum(m[s][i]["exact"] for m in audit.values()) for i in range(len(rows))]
        stats[s] = dict(overall=summarize(records),
                        judges={name: summarize(m[s]) for name, m in audit.items()},
                        groups={g: summarize([r for r in records if r["group"] == g])
                                for g in sorted({r["group"] for r in rows})},
                        interval=bootstrap_mean_ci([n/len(audit) for n in totals[s]], resamples=5000))
    exact_only = sum([int(a.strip() == r["reference"].strip()) for a in r["answers"]] == r["gold"]
                     for r in rows)
    # A repeated grade on an exact reference can be trivial. Show how much
    # the result changes on questions without that shortcut.
    nonliteral = {r["id"] for r in rows if all(a.strip() != r["reference"].strip()
                                               for a in r["answers"])}
    for name in stats:
        stats[name]["nonliteral"] = summarize([r for m in audit.values() for r in m[name]
                                                if r["item"] in nonliteral])
    routing = None
    if domain_aware:
        records = next(iter(audit.values()))["domain-aware"]
        checks = [c for r in records for c in r.get("checks", [])]
        routing = dict(targeted=len(checks), resolved=sum(c["grade"] is not None for c in checks),
                       hybrid=2*len(rows)-len(checks),
                       review=[dict(item=r["item"], index=i, reason=c["reason"])
                               for r in records for i, c in enumerate(r.get("checks", []))
                               if c["grade"] is None])
    if policy_checks:
        decisions = [d for checks in policy_checks.values() for d in checks]
        clauses = [c for d in decisions for c in d["claims"]]
        routing["policy"] = dict(reasons=Counter(d["reason"] for d in decisions),
                                 threshold=policy_threshold,
                                 model=getattr(scorer, "metadata", None),
                                 nli_claims=sum("nli" in c for c in clauses),
                                 nli_decisions=sum(c["method"] == "nli" for c in clauses),
                                 conflicts=sum(c.get("nli_disagrees", False) for c in clauses))
    return dict(format="judge-protocol-v2", routing=routing, thresholds=thresholds or dict.fromkeys(audit, .65), dataset=sim["dataset"], questions=len(rows),
                positive=sum(sum(r["gold"]) for r in rows), exact_only=exact_only,
                always_accept=sum(r["gold"] == [1, 1] for r in rows),
                always_reject=sum(r["gold"] == [0, 0] for r in rows),
                stats=stats, comparisons=contrasts(totals, len(audit)), audit=audit,
                embedding=sim["encoder"], embedding_seconds=sim["seconds"])


def markdown(report):
    stats = report["stats"]
    best = max(x["overall"]["exact"] for x in stats.values())
    leaders = [s for s, x in stats.items() if x["overall"]["exact"] == best]
    lines = ["# Judge Protocol V2", "", "Hybrid cosine thresholds — " + ", ".join(
             f"{name} {v:.2f}" for name, v in report["thresholds"].items()), "", f'Highest observed repeated grading accuracy — {", ".join(leaders)}.',
             "", "Both answers must be graded correctly on both passes. An unavailable grade counts "
             "as a miss. Preference accuracy requires the correct winner or tie on both passes.", "",
             "| Strategy | Fully correct | 95% interval | Correct grades | FP | FN | Missing | Same grades | Correct preference |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s, x in stats.items():
        r = x["overall"]
        n = r["n"]
        ci = x["interval"]["confidence_interval"]
        interval = " – ".join(f"{v:.1%}" for v in ci) if ci else "Unavailable"
        lines.append(f'| {s} | {r["exact"]}/{n} | {interval} | {r["correct"]}/{4*n} | '
                     f'{r["fp"]} | {r["fn"]} | {4*n-r["valid"]} | {r["stable"]}/{n} | {r["preferred"]}/{n} |')
    lines.extend(["", "FP means accepting a wrong answer. FN means rejecting a correct answer. "
                  "Grade counts include both passes. Uncertainty uses 5,000 bootstrap draws of whole "
                  "questions, retaining the judges and passes together. Small or constant samples can "
                  "produce misleadingly narrow intervals.", "",
                  f'An exact string match alone fully grades {report["exact_only"]}/{report["questions"]} questions correctly. '
                  f'Always accepting succeeds on {report["always_accept"]}/{report["questions"]} and always '
                  f'rejecting on {report["always_reject"]}/{report["questions"]}.',
                  ""])
    for field in ("groups", "judges"):
        labels = list(stats["pairwise"][field])
        lines.extend([f"## Fully correct by {field}", "", "| Strategy | " + " | ".join(labels)+" |",
                      "|---|" + "---|"*len(labels)])
        for s, x in stats.items():
            lines.append("| "+s+" | "+" | ".join(f'{v["exact"]}/{v["n"]}' for v in x[field].values())+" |")
        lines.append("")
    lines.extend(["## Sensitivity to literal matches", "",
                  "Fully correct cases when neither answer exactly equals the reference after trimming whitespace.",
                  "", "| Strategy | Correct cases |", "|---|---|"])
    for name, x in stats.items():
        r = x["nonliteral"]
        lines.append(f'| {name} | {r["exact"]}/{r["n"]} |' if r["n"] else f'| {name} | No cases |')
    lines.append("")
    if report.get("routing"):
        route = report["routing"]
        lines.extend(["## Domain-aware scoring", "",
                      f'Deterministic rules resolved {route["resolved"]}/{route["targeted"]} targeted answers. '
                      f'{len(route["review"])} require review. Hybrid graded the other {route["hybrid"]} answers.',
                      "These counts are per unique answer slot. Deterministic results repeat across both "
                      "passes and all judges. Call counts estimate standalone use. The comparison run "
                      "still collects every baseline.", ""])
    if report.get("routing") and "policy" in report["routing"]:
        info = report["routing"]["policy"]
        lines.extend(["## Policy decisions", ""])
        for reason, count in info["reasons"].items():
            lines.append(f'- {reason.replace("_", " ")} — {count}')
        lines.extend(["", f'NLI evaluated {info["nli_claims"]} clauses and resolved {info["nli_decisions"]}. '
                      f'Explicit rules overrode {info["conflicts"]} confident NLI disagreements.', ""])
    positions = stats["pairwise"]["overall"]["positions"]
    lines.extend(["## Position and cost", "",
                  f'Pairwise raw votes included {positions.get("A",0)} A, {positions.get("B",0)} B and '
                  f'{positions.get("tie",0)} ties. Independent graders never see a pair or a position label.', "",
                  "| Strategy | Same choice | Calls | Input + output tokens | Summed request seconds |",
                  "|---|---|---|---|---|"])
    for s, x in stats.items():
        r = x["overall"]
        lines.append(f'| {s} | {r["pick_stable"]}/{r["n"]} | {r["calls"]} | {r["tokens"]} | {r["seconds"]:.1f} |')
    lines.extend(["", "Hybrid reuses reference calls on nonmatches. Its standalone estimate excludes exact "
                  f'matches and adds {report["embedding_seconds"]:.2f} seconds of shared encoding outside the table. '
                  "Times include local model loading and contention. Missing token usage contributes zero.",
                  "", "## Paired comparisons", "",
                  "Differences use the first strategy minus the second. Two-sided sign flips exchange strategies "
                  "within whole questions. Holm adjustment covers all comparisons.", "",
                  "| First | Second | Difference | Raw p | Holm p |", "|---|---|---|---|---|"])
    for c in report["comparisons"]:
        lines.append(f'| {c["first"]} | {c["second"]} | {100*c["delta"]:+.1f} pp | {c["p"]:.5g} | {c["holm"]:.5g} |')
    significant = [c for c in report["comparisons"] if c["holm"] < .05]
    lines.extend(["", f'{len(significant)} of {len(report["comparisons"])} contrasts met the adjusted 0.05 threshold. '
                  "These results describe this diagnostic set and the selected judges. "
                  "Repeated calls are dependent. Agreement with human reviewers remains untested."])
    return "\n".join(lines)+"\n"


def write(report, output):
    with (output/"report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    (output/"report.md").write_text(markdown(report), encoding="utf-8")
