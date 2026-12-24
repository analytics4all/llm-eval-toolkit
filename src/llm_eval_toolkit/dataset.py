"""Batch evaluation of JSONL records; aggregate only numeric, scored results."""
from collections import Counter
from math import fsum
from typing import Iterable, Mapping
from .semantic import evaluate_similarity, split_units
from .groundedness import evaluate_groundedness


def evaluate_records(records: Iterable[Mapping], *, embedder=None, scorer=None,
                     similarity_threshold: float = .75, nli_threshold: float = .8,
                     unit_mode: str = "sentences", evidence_mode: str = "sentences",
                     max_pairs: int = 10_000) -> dict:
    """Evaluate JSONL records without treating missing references as empty strings.

    Each record has id, candidate, optional reference and optional source.
    Supply presegmented lists of strings instead of raw text to override heuristic
    segmentation. Fail fast on malformed records; absent fields are unassessed.
    """
    if embedder is None and scorer is None:
        raise ValueError("At least one model adapter is required")

    def units(value, mode, field):
        if isinstance(value, str):
            return split_units(value, mode)
        if isinstance(value, (list, tuple)) and all(isinstance(x, str) for x in value):
            return list(value)
        raise ValueError(f"{field} must be a string or list of strings")

    rows, seen = [], set()
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("Each record must be a JSON object")
        ident = record.get("id")
        if not isinstance(ident, str) or not ident.strip() or ident in seen:
            raise ValueError("Each record requires a unique nonempty string id")
        seen.add(ident)
        candidate = units(record.get("candidate"), unit_mode, "candidate")
        row = {"id": ident}
        if embedder is not None:
            row["similarity"] = (
                {"status": "not_scored_missing_reference"} if record.get("reference") is None else
                evaluate_similarity(units(record["reference"], unit_mode, "reference"),
                                    candidate, embedder, match_threshold=similarity_threshold,
                                    max_pairs=max_pairs))
        if scorer is not None:
            row["groundedness"] = (
                {"status": "not_scored_missing_source"} if record.get("source") is None else
                evaluate_groundedness(units(record["source"], evidence_mode, "source"),
                                      candidate, scorer, threshold=nli_threshold, max_pairs=max_pairs))
        rows.append(row)

    summary = {"record_count": len(rows)}
    if embedder is not None:
        evaluated = [r["similarity"] for r in rows if r["similarity"]["status"] == "scored"]
        pooled = [r["mean_pooled_cosine"] for r in evaluated if r["mean_pooled_cosine"] is not None]
        summary["similarity"] = {
            "scored_records": len(evaluated), "total_records": len(rows),
            "macro_mean_pooled_cosine": fsum(pooled)/len(pooled) if pooled else None,
            "macro_mean_pooled_cosine_records": len(pooled),
            **{f"macro_{direction}_match_rate":
               fsum(r[direction]["threshold_match_rate"] for r in evaluated)/len(evaluated) if evaluated else None
               for direction in ("reference_to_candidate", "candidate_to_reference")},
        }
    if scorer is not None:
        evaluated = [r["groundedness"] for r in rows if r["groundedness"]["status"] == "scored"]
        counts = Counter()
        for row in evaluated:
            counts.update(row["counts"])
        claims = sum(r["claim_count"] for r in evaluated)
        summary["groundedness"] = {
            "scored_records": len(evaluated), "total_records": len(rows),
            "scored_claims": claims, "counts": dict(counts),
            "micro_supported_rate": counts["supported"]/claims if claims else None,
            "micro_contradiction_rate": (counts["contradicted"]+counts["conflicting"])/claims if claims else None,
            "macro_supported_rate": fsum(r["groundedness_rate"] for r in evaluated)/len(evaluated) if evaluated else None,
        }
    return {"summary": summary, "records": rows}
