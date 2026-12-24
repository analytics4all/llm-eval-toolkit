"""Semantic similarity over caller-provided or automatically segmented text.

Scores measure relatedness, not factual correctness. Encoder adapters are
injectable so that tests and applications need not use a specific model.
"""
from math import fsum, isfinite, sqrt
import re
from typing import Protocol, Sequence


class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


def split_units(text: str, mode: str = "sentences") -> list[str]:
    """Heuristic segmentation; 'lines' preserves pre-annotated atomic units."""
    if mode == "sentences":
        units = re.split(r"(?<=[.!?])\s+|\n+", text)
    elif mode == "lines":
        units = text.splitlines()
    elif mode == "paragraphs":
        units = re.split(r"\n\s*\n", text)
    else:
        raise ValueError("mode must be sentences, lines, or paragraphs")
    return [s.strip() for s in units if s.strip()]


def _normalize(vector: Sequence[float]) -> tuple[float, ...]:
    v = tuple(float(x) for x in vector)
    if not v or not all(isfinite(x) for x in v):
        raise ValueError("Embeddings must be nonempty and finite")
    norm = sqrt(fsum(x * x for x in v))
    if not isfinite(norm) or norm == 0:
        raise ValueError("Embedding norm must be finite and nonzero")
    return tuple(x / norm for x in v)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Embedding dimensions differ")
    return max(-1.0, min(1.0, fsum(x * y for x, y in zip(a, b))))


def _mean(values: Sequence[float]) -> float | None:
    return fsum(values) / len(values) if values else None


def _pooled(vectors: Sequence[Sequence[float]]) -> tuple[float, ...] | None:
    mean = tuple(fsum(col) / len(vectors) for col in zip(*vectors))
    if not any(mean):
        return None
    return _normalize(mean)


def _metadata(model) -> dict:
    return dict(getattr(model, "metadata", {"adapter": type(model).__name__}))


def evaluate_similarity(reference: Sequence[str], candidate: Sequence[str],
                        embedder: Embedder, *, match_threshold: float = 0.75,
                        max_pairs: int = 10_000) -> dict:
    """Return raw cosine matches in both directions and mean-pooled cosine.

    Each unit independently matches its best counterpart; matches may be many
    to one. Threshold coverage is a diagnostic, not an accuracy estimate.
    Empty inputs are explicitly not scored.
    """
    if not isfinite(match_threshold) or not -1 <= match_threshold <= 1:
        raise ValueError("match_threshold must be between -1 and 1")
    if max_pairs < 1:
        raise ValueError("max_pairs must be positive")
    ref = [x.strip() for x in reference if x.strip()]
    cand = [x.strip() for x in candidate if x.strip()]
    result = {"method": "embedding_cosine", "model": _metadata(embedder),
              "threshold": match_threshold, "reference_units": len(ref),
              "candidate_units": len(cand)}
    if not ref or not cand:
        return {**result, "status": "not_scored_empty_input",
                "mean_pooled_cosine": None, "reference_to_candidate": None,
                "candidate_to_reference": None}
    if len(ref) * len(cand) > max_pairs:
        raise ValueError(f"Similarity comparison exceeds max_pairs={max_pairs}; split the evaluation")
    vectors = [_normalize(v) for v in embedder.encode(ref + cand)]
    if len(vectors) != len(ref) + len(cand):
        raise ValueError("Embedder returned the wrong number of vectors")
    if len({len(v) for v in vectors}) != 1:
        raise ValueError("Embedder returned inconsistent dimensions")
    rv, cv = vectors[:len(ref)], vectors[len(ref):]
    matrix = [[_cosine(r, c) for c in cv] for r in rv]

    def direction(left, right, rows):
        matches = []
        for i, row in enumerate(rows):
            j = max(range(len(row)), key=row.__getitem__)
            score = row[j]
            matches.append({"unit_index": i+1, "unit": left[i],
                            "match_index": j+1, "match": right[j],
                            "cosine": score, "meets_threshold": score >= match_threshold})
        return {"mean_best_cosine": _mean([m["cosine"] for m in matches]),
                "threshold_match_rate": sum(m["meets_threshold"] for m in matches) / len(matches),
                "matches": matches}

    rp, cp = _pooled(rv), _pooled(cv)
    return {**result, "status": "scored",
            "mean_pooled_cosine": _cosine(rp, cp) if rp is not None and cp is not None else None,
            "reference_to_candidate": direction(ref, cand, matrix),
            "candidate_to_reference": direction(cand, ref, list(zip(*matrix)))}
