"""Statistical inference for matched, independently sampled units.

When clusters are supplied, scores are first averaged within each cluster.
All inference then targets the equal-cluster mean (not the row-weighted mean).
"""
from collections import defaultdict
from math import isfinite, sqrt
from random import Random
from statistics import mean, stdev
from typing import Callable, Sequence, TypeVar

T = TypeVar("T")


def _numbers(values: Sequence[float]) -> list[float]:
    if any(isinstance(x, bool) for x in values):
        raise ValueError("Boolean scores are not accepted; supply numeric values")
    try:
        result = [float(x) for x in values]
    except (TypeError, ValueError) as exc:
        raise ValueError("Scores must be numeric and nonmissing") from exc
    if not all(isfinite(x) for x in result):
        raise ValueError("Scores must be finite")
    return result


def _probability(x: float, name: str) -> None:
    if not isfinite(x) or not 0 < x < 1:
        raise ValueError(f"{name} must be strictly between zero and one")


def _resampling_options(confidence: float, resamples: int) -> None:
    _probability(confidence, "confidence")
    if not isinstance(resamples, int) or isinstance(resamples, bool) or resamples < 200:
        raise ValueError("resamples must be an integer >= 200")


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    pos = (len(sorted_values) - 1) * q
    i = int(pos)
    return sorted_values[i] + (sorted_values[min(i+1, len(sorted_values)-1)] - sorted_values[i]) * (pos-i)


def _bootstrap_distribution(units: Sequence[T], statistic: Callable[[Sequence[T]], float | None],
                            resamples: int, seed: int) -> list[float]:
    rng = Random(seed)
    results = []
    for _ in range(resamples):
        value = statistic(rng.choices(units, k=len(units)))
        if value is not None and isfinite(value):
            results.append(value)
    return sorted(results)


def bootstrap_statistic(units: Sequence[T], statistic: Callable[[Sequence[T]], float | None],
                        *, confidence: float = .95, resamples: int = 2_000,
                        seed: int = 42) -> dict:
    """Percentile interval over independently sampled units; for reviewer metrics.

    Undefined replicates are counted. If more than 5% are undefined, no CI is
    returned (a conservative reporting rule, not a statistical theorem).
    """
    _resampling_options(confidence, resamples)
    estimate = statistic(units) if units else None
    metadata = {"method": "percentile_bootstrap", "confidence": confidence,
                "resamples": resamples, "seed": seed, "independent_units": len(units),
                "estimate": estimate}
    if len(units) < 2 or estimate is None or not isfinite(estimate):
        return {**metadata, "status": "not_estimable", "valid_resamples": 0,
                "undefined_resamples": None, "confidence_interval": None}
    draws = _bootstrap_distribution(units, statistic, resamples, seed)
    valid = len(draws)
    interval = None
    if valid >= .95*resamples:
        a = (1-confidence)/2
        interval = [_quantile(draws, a), _quantile(draws, 1-a)]
    status = ("too_many_undefined_resamples" if interval is None else
              "degenerate" if draws[0] == draws[-1] else "estimated")
    return {**metadata, "status": status, "valid_resamples": valid,
            "undefined_resamples": resamples-valid, "confidence_interval": interval}


def _group(values: Sequence[float], clusters: Sequence[str] | None) -> list[float]:
    scores = _numbers(values)
    if clusters is None:
        return scores
    if len(clusters) != len(scores):
        raise ValueError("Cluster labels must match score count")
    groups: dict[str, list[float]] = defaultdict(list)
    for key, score in zip(clusters, scores):
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Cluster labels must be nonempty strings")
        groups[key].append(score)
    return [mean(group) for group in groups.values()]


def bootstrap_mean_ci(values: Sequence[float], *, clusters: Sequence[str] | None = None,
                      confidence: float = .95, resamples: int = 10_000,
                      seed: int = 42) -> dict:
    grouped = _group(values, clusters)
    result = bootstrap_statistic(grouped, mean, confidence=confidence,
                                 resamples=resamples, seed=seed)
    return {**result, "raw_observations": len(values),
            "estimand": "equal_cluster_mean" if clusters is not None else "observation_mean",
            "warning": "Few independent units; intervals can be unstable" if len(grouped) < 10 else None}


def compare_paired(baseline: Sequence[float], candidate: Sequence[float], *,
                   clusters: Sequence[str] | None = None, higher_is_better: bool = True,
                   confidence: float = .95, noninferiority_margin: float | None = None,
                   alpha: float = .05, resamples: int = 10_000, seed: int = 42) -> dict:
    """Paired t comparison and percentile bootstrap on independent-unit differences.

    A positive oriented difference favors the candidate. When a margin is
    supplied, H0: improvement <= -margin, H1: improvement > -margin.
    The t test is the primary NI decision; a bootstrap bound is sensitivity only.
    """
    try:
        from scipy.stats import t, binomtest
    except ImportError as exc:
        raise RuntimeError("Install statistical inference: pip install '.[statistics]'") from exc
    _resampling_options(confidence, resamples)
    _probability(alpha, "alpha")
    if alpha >= .5:
        raise ValueError("One-sided alpha must be less than 0.5")
    if noninferiority_margin is not None and (not isfinite(noninferiority_margin) or noninferiority_margin <= 0):
        raise ValueError("Non-inferiority margin must be positive and finite")
    base, cand = _numbers(baseline), _numbers(candidate)
    if len(base) != len(cand):
        raise ValueError("Baseline and candidate must have equal matched lengths")
    if not isinstance(higher_is_better, bool):
        raise ValueError("higher_is_better must be Boolean")
    direction = 1 if higher_is_better else -1
    diffs = [direction*(c-b) for b,c in zip(base,cand)]
    d = _group(diffs, clusters)
    bg, cg = _group(base, clusters), _group(cand, clusters)
    if len(d) < 2:
        raise ValueError("At least two independent matched units are required")
    n, estimate, sd = len(d), mean(d), stdev(d)
    se = sd/sqrt(n)
    draws = _bootstrap_distribution(d, mean, resamples, seed)
    tail = (1-confidence)/2
    boot = [_quantile(draws, tail), _quantile(draws, 1-tail)]
    wins, losses = sum(x > 0 for x in d), sum(x < 0 for x in d)
    sign = {"wins": wins, "losses": losses, "ties": n-wins-losses,
            "p_value": float(binomtest(wins, wins+losses, .5).pvalue) if wins+losses else None,
            "null": "positive and negative nonzero differences are equally likely"}
    if se == 0:
        t_result = {"status": "undefined_zero_variance", "t_statistic": None,
                    "df": n-1, "p_value_two_sided": None, "confidence_interval": None,
                    "cohens_dz": None}
    else:
        statistic = estimate/se
        critical = float(t.ppf(1-tail, n-1))
        t_result = {"status": "estimated", "t_statistic": statistic,
                    "df": n-1, "p_value_two_sided": float(2*t.sf(abs(statistic), n-1)),
                    "confidence_interval": [estimate-critical*se, estimate+critical*se],
                    "cohens_dz": estimate/sd}
    result = {"raw_pairs": len(base), "independent_units": n,
              "estimand": "equal_cluster_mean_difference" if clusters is not None else "mean_paired_difference",
              "direction": "candidate_minus_baseline" if higher_is_better else "baseline_minus_candidate",
              "baseline_mean": mean(bg), "candidate_mean": mean(cg),
              "mean_improvement": estimate, "sd_improvement": sd, "standard_error": se,
              "confidence": confidence, "paired_t": t_result, "exact_sign_test": sign,
              "bootstrap": {"method": "percentile_bootstrap", "resamples": resamples, "seed": seed,
                            "confidence_interval": boot, "status": "degenerate" if draws[0]==draws[-1] else "estimated"},
              "warnings": []}
    if n < 10:
        result["warnings"].append("Few independent units; inference may be unstable")
    if se == 0:
        result["warnings"].append("Zero observed difference variance; t and non-inferiority inference withheld")
    if clusters is not None:
        result["warnings"].append("Equal cluster weighting; assumes independent clusters and does not model crossed reviewer effects")
    if noninferiority_margin is not None:
        m = noninferiority_margin
        lower = None if se == 0 else estimate-float(t.ppf(1-alpha,n-1))*se
        p = None if se == 0 else float(t.sf((estimate+m)/se,n-1))
        b_lower = _quantile(draws, alpha)
        result["noninferiority"] = {
            "margin": m, "null_boundary": -m, "one_sided_alpha": alpha,
            "one_sided_confidence": 1-alpha, "primary_method": "paired_t_on_independent_units",
            "one_sided_lower_bound": lower, "p_value_one_sided": p,
            "decision": ("not_estimable" if lower is None else
                         "demonstrated" if lower > -m else "not_demonstrated"),
            "bootstrap_sensitivity": {"one_sided_lower_bound": b_lower,
                "supports_noninferiority": None if draws[0] == draws[-1] else b_lower > -m,
                "method": "percentile_bootstrap; exploratory sensitivity analysis"},
        }
    return result
