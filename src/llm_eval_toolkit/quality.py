"""Dependency-free lexical baselines. Not semantic or factual judgments."""
from collections import Counter
from math import sqrt
import re


def tokens(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.casefold())


def lexical_cosine(reference: str, candidate: str) -> float | None:
    """Token-frequency cosine. None when either text has no tokens."""
    a, b = Counter(tokens(reference)), Counter(tokens(candidate))
    if not a or not b:
        return None
    score = sum(v * b[k] for k, v in a.items()) / (
        sqrt(sum(v*v for v in a.values())) * sqrt(sum(v*v for v in b.values()))
    )
    # Exact matches can exceed 1 by a floating-point rounding unit.
    return min(1.0, score)


def phrase_coverage(required: list[str], candidate: str) -> dict:
    """Exact normalized phrase matching only; semantic paraphrases can be missed."""
    requirements = list(dict.fromkeys(" ".join(tokens(item)) for item in required))
    requirements = [item for item in requirements if item]
    haystack = " " + " ".join(tokens(candidate)) + " "
    covered = [item for item in requirements if " " + item + " " in haystack]
    missing = [item for item in requirements if item not in covered]
    return {
        "covered": covered, "missing": missing,
        "recall": len(covered) / len(requirements) if requirements else None,
        "method": "normalized_exact_phrase",
    }
