"""Evidence-based NLI scoring using supplied premises and candidate claims."""
from collections import Counter
from math import fsum, isfinite
import re
from typing import Mapping, Protocol, Sequence
from .semantic import _metadata


class NLIScorer(Protocol):
    def predict(self, pairs: Sequence[tuple[str, str]]) -> Sequence[Mapping[str, float]]: ...


LABELS = ("entailment", "contradiction", "neutral")
STATUSES = ("supported", "contradicted", "conflicting", "unsupported", "uncertain", "no_evidence")


def _validated(row: Mapping[str, float]) -> dict[str, float]:
    if set(row) != set(LABELS):
        raise ValueError("NLI adapter must return entailment, contradiction, and neutral")
    result = {k: float(row[k]) for k in LABELS}
    if (not all(isfinite(v) and 0 <= v <= 1 for v in result.values())
            or abs(fsum(result.values()) - 1) > 1e-3):
        raise ValueError("NLI scores must be finite probabilities summing to one")
    return result


def _numeric_hint(evidence: str, claim: str) -> dict | None:
    """Compare numeric literals, not their meaning or relation to a requirement."""
    pattern = r"(?<![\w.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*%)?(?!\w)"
    def numbers(text):
        return {re.sub(r"[\s,]", "", value) for value in re.findall(pattern, text)}
    e, c = numbers(evidence), numbers(claim)
    if not c:
        return None
    return {"claim_numbers_not_in_evidence": sorted(c-e),
            "evidence_numbers_not_in_claim": sorted(e-c),
            "review": bool(c-e),
            "meaning": "literal-only comparison; differences require contextual review"}


def evaluate_groundedness(evidence: Sequence[str], claims: Sequence[str],
                          scorer: NLIScorer, *, threshold: float = 0.8,
                          max_pairs: int = 10_000) -> dict:
    """Compare every claim to every evidence unit, in premise -> hypothesis order.

    Support and contradiction are independently aggregated using maximum
    probability. Conflicting high-confidence evidence is not treated as support.
    'Unsupported' means all evidence pairs were confidently neutral, not that a
    claim is objectively false. 'Uncertain' denotes no confident decision.
    """
    if not isfinite(threshold) or not 0.5 < threshold <= 1:
        raise ValueError("NLI threshold must be above 0.5 and at most 1")
    if max_pairs < 1:
        raise ValueError("max_pairs must be positive")
    evidence = [s.strip() for s in evidence if s.strip()]
    claims = [s.strip() for s in claims if s.strip()]
    if len(evidence) * len(claims) > max_pairs:
        raise ValueError(f"NLI comparison exceeds max_pairs={max_pairs}; split the evaluation")

    rows = []
    for i, claim in enumerate(claims, 1):
        if not evidence:
            rows.append({"claim_index": i, "claim": claim, "status": "no_evidence",
                         "best_entailment": None, "best_contradiction": None,
                         "minimum_neutral_probability": None})
            continue
        probabilities = [_validated(p) for p in scorer.predict([(e, claim) for e in evidence])]
        if len(probabilities) != len(evidence):
            raise ValueError("NLI adapter returned the wrong number of predictions")

        def best(label):
            j = max(range(len(probabilities)), key=lambda j: probabilities[j][label])
            return {"evidence_index": j+1, "evidence": evidence[j],
                    "probability": probabilities[j][label], "probabilities": probabilities[j],
                    "numeric_hint": _numeric_hint(evidence[j], claim)}

        entailment, contradiction = best("entailment"), best("contradiction")
        e, c = entailment["probability"] >= threshold, contradiction["probability"] >= threshold
        minimum_neutral = min(p["neutral"] for p in probabilities)
        if e and c:
            status = "conflicting"
        elif c:
            status = "contradicted"
        elif e:
            status = "supported"
        elif minimum_neutral >= threshold:
            status = "unsupported"
        else:
            status = "uncertain"
        rows.append({"claim_index": i, "claim": claim, "status": status,
                     "best_entailment": entailment, "best_contradiction": contradiction,
                     "minimum_neutral_probability": minimum_neutral})

    counts = Counter(row["status"] for row in rows)
    n = len(claims)
    scored = bool(n and evidence)
    return {"method": "evidence_to_claim_nli", "model": _metadata(scorer),
            "status": "scored" if scored else "not_scored_empty_input",
            "threshold": threshold, "evidence_units": len(evidence), "claim_count": n,
            "counts": {s: counts[s] for s in STATUSES},
            "groundedness_rate": counts["supported"] / n if scored else None,
            "contradiction_rate": (counts["contradicted"] + counts["conflicting"]) / n if scored else None,
            "unsupported_rate": counts["unsupported"] / n if scored else None,
            "uncertain_rate": counts["uncertain"] / n if scored else None,
            "claims": rows}
