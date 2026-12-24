"""Inter-rater agreement for item-by-rater matrices with explicit missingness."""
from collections import Counter
from math import fsum, isfinite
from statistics import mean
from typing import Sequence
from .statistical import bootstrap_statistic


def _matrix(rows: Sequence[Sequence], *, minimum_raters: int = 2) -> list[tuple]:
    rows = [tuple(row) for row in rows]
    if not rows:
        raise ValueError("Rating matrix cannot be empty")
    if len(rows[0]) < minimum_raters or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("Each item must have the same rater columns (at least two)")
    return rows


def _ordered(categories: Sequence | None, values: set) -> list:
    if categories is None:
        raise ValueError("Explicit category ordering is required for ordinal agreement")
    order = list(categories)
    if len(order) < 2 or len(set(order)) != len(order) or not values.issubset(set(order)):
        raise ValueError("Categories must be unique, ordered, and contain all observed ratings")
    return order


def _finite_numeric(value) -> float:
    if isinstance(value, bool):
        raise ValueError("Numeric ratings cannot be Boolean")
    value = float(value)
    if not isfinite(value):
        raise ValueError("Numeric ratings must be finite")
    return value


def _bootstrap(eligible, fn, resamples, confidence, seed):
    return None if resamples is None else bootstrap_statistic(
        eligible, fn, resamples=resamples, confidence=confidence, seed=seed)


def cohen_kappa(rows: Sequence[Sequence], *, weights: str = "none",
                categories: Sequence | None = None, resamples: int | None = None,
                confidence: float = .95, seed: int = 42) -> dict:
    """Two-rater Cohen kappa; listwise exclude missing pairs."""
    rows = _matrix(rows)
    if len(rows[0]) != 2 or weights not in ("none", "linear", "quadratic"):
        raise ValueError("Cohen kappa requires exactly two raters and valid weights")
    eligible = [r for r in rows if None not in r]
    # Include all observed nonmissing ratings to validate a declared scale.
    values = {v for row in rows for v in row if v is not None}
    if weights != "none" or categories is not None:
        cats = _ordered(categories, values)
    else:
        cats = list(dict.fromkeys(v for row in rows for v in row if v is not None))
    rank = {v:i for i,v in enumerate(cats)}

    def distance(a,b):
        if weights == "none":
            return float(a != b)
        d = abs(rank[a]-rank[b])/(len(cats)-1)
        return d if weights == "linear" else d*d

    def calculate(sample):
        n = len(sample)
        if n == 0:
            return None, None, None
        a,b = Counter(x for x,_ in sample), Counter(y for _,y in sample)
        observed = fsum(distance(x,y) for x,y in sample)/n
        expected = fsum(a[x]*b[y]*distance(x,y) for x in cats for y in cats)/(n*n)
        return (1-observed/expected if expected > 0 else None), observed, expected

    kappa, observed, expected = calculate(eligible)
    n = len(eligible)
    return {"method": "cohen_kappa", "weights": weights, "estimate": kappa,
            "status": "estimated" if kappa is not None else "undefined_expected_disagreement",
            "items_total": len(rows), "items_scored": n, "items_excluded": len(rows)-n,
            "categories": cats, "exact_agreement": sum(a==b for a,b in eligible)/n if n else None,
            "observed_disagreement": observed, "expected_disagreement": expected,
            "bootstrap": _bootstrap(eligible,lambda sample:calculate(sample)[0],resamples,confidence,seed)}


def krippendorff_alpha(rows: Sequence[Sequence], *, scale: str = "nominal",
                       categories: Sequence | None = None, resamples: int | None = None,
                       confidence: float = .95, seed: int = 42) -> dict:
    """Coincidence-weighted alpha; only units with >=2 ratings enter marginals.

    Ordinal distance uses cumulative marginal frequencies (not equidistant
    category codes). Interval distance uses squared numeric differences.
    """
    rows = _matrix(rows)
    if scale not in ("nominal", "ordinal", "interval"):
        raise ValueError("scale must be nominal, ordinal, or interval")
    if scale == "interval":
        rows = [tuple(None if v is None else _finite_numeric(v) for v in r) for r in rows]
    values = {v for row in rows for v in row if v is not None}
    cats = (_ordered(categories, values) if scale == "ordinal" else
            list(dict.fromkeys(v for row in rows for v in row if v is not None)))
    eligible = [tuple(v for v in row if v is not None) for row in rows]
    eligible = [row for row in eligible if len(row)>=2]

    def calculate(sample):
        marginals = Counter(v for row in sample for v in row)
        total = sum(marginals.values())
        if total < 2:
            return None,None,None
        # Ordinal cumulative midpoint ranks are recomputed for each bootstrap sample.
        midpoint, cumulative = {}, 0
        for v in cats:
            midpoint[v] = cumulative + marginals[v]/2
            cumulative += marginals[v]
        def dist(a,b):
            if scale == "nominal":
                return float(a != b)
            if scale == "interval":
                return (a-b)**2
            return (midpoint[a]-midpoint[b])**2

        observed = 0.0
        for row in sample:
            counts = Counter(row)
            observed += fsum(a*b*dist(x,y) for x,a in counts.items() for y,b in counts.items() if x!=y)/(len(row)-1)
        observed /= total
        expected = fsum(a*b*dist(x,y) for x,a in marginals.items() for y,b in marginals.items() if x!=y)/(total*(total-1))
        return (1-observed/expected if expected>0 else None), observed, expected

    alpha, observed, expected = calculate(eligible)
    return {"method": "krippendorff_alpha", "scale": scale, "estimate": alpha,
            "status": "estimated" if alpha is not None else "undefined_expected_disagreement",
            "items_total": len(rows), "items_scored": len(eligible),
            "items_excluded": len(rows)-len(eligible), "ratings_used": sum(map(len,eligible)),
            "rater_columns": len(rows[0]), "categories": cats if scale!="interval" else None,
            "observed_disagreement": observed, "expected_disagreement": expected,
            "bootstrap": _bootstrap(eligible,lambda sample:calculate(sample)[0],resamples,confidence,seed)}


def intraclass_correlation(rows: Sequence[Sequence], *, drop_incomplete: bool = False,
                           resamples: int | None = None, confidence: float = .95,
                           seed: int = 42) -> dict:
    """Two-way ANOVA ICC(A,1), ICC(A,k), ICC(C,1), ICC(C,k).

    Absolute agreement corresponds to ICC(2,1)/(2,k); consistency corresponds
    to ICC(3,1)/(3,k) under the usual Shrout-Fleiss conventions.
    Negative values are retained. Same raters must score each complete item.
    """
    rows = _matrix(rows)
    rows = [tuple(None if x is None else _finite_numeric(x) for x in r) for r in rows]
    eligible = [r for r in rows if None not in r]
    if len(eligible)!=len(rows) and not drop_incomplete:
        raise ValueError("ICC needs complete rating rows; explicitly choose drop_incomplete to omit missing items")
    k = len(rows[0])
    names = ("icc_2_1","icc_2_k","icc_3_1","icc_3_k")

    def calculate(sample):
        n = len(sample)
        if n<2:
            return dict.fromkeys(names), None
        # Center first for stable ANOVA sums of squares.
        origin = sample[0][0]
        x = [[v-origin for v in row] for row in sample]
        rm, cm = [mean(r) for r in x], [mean(c) for c in zip(*x)]
        grand = mean(rm)
        msr = k*fsum((v-grand)**2 for v in rm)/(n-1)
        msc = n*fsum((v-grand)**2 for v in cm)/(k-1)
        mse = fsum((x[i][j]-rm[i]-cm[j]+grand)**2 for i in range(n) for j in range(k))/((n-1)*(k-1))
        num = msr-mse
        den = (msr+(k-1)*mse+k*(msc-mse)/n, msr+(msc-mse)/n,
               msr+(k-1)*mse, msr)
        metrics = {name: num/d if d>0 else None for name,d in zip(names,den)}
        return metrics, {"items": msr, "raters": msc, "error": mse}

    estimates, mean_squares = calculate(eligible)
    intervals = None if resamples is None else {
        name: _bootstrap(eligible,lambda sample,key=name:calculate(sample)[0][key],resamples,confidence,seed)
        for name in names}
    return {"method": "two_way_anova_icc", "status": "estimated" if any(v is not None for v in estimates.values()) else "not_estimable",
            "estimates": estimates, "mean_squares": mean_squares, "items_total": len(rows),
            "items_scored": len(eligible), "items_excluded": len(rows)-len(eligible),
            "raters": k, "bootstrap": intervals}
