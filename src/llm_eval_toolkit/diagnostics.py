"""Redacted, typed inference diagnostics. Never include raw exception messages."""
from dataclasses import dataclass

KINDS = {"model_failure", "infrastructure_error", "evaluator_error"}


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 0
    retry_model_failures: bool = False

    def __post_init__(self):
        if type(self.max_retries) is not int or not 0 <= self.max_retries <= 3:
            raise ValueError("max_retries must be an integer from 0 to 3")
        if type(self.retry_model_failures) is not bool:
            raise ValueError("retry_model_failures must be Boolean")


class GenerationError(ValueError):
    def __init__(self, kind, code, *, retryable=False, attempts=()):
        self.kind, self.code, self.retryable = kind, code, retryable
        self.attempts = tuple(attempts)
        super().__init__(f"{kind}: {code}")


def diagnostic(exc):
    if isinstance(exc, GenerationError):
        return {"kind": exc.kind, "code": exc.code,
                "attempts": [dict(a) for a in exc.attempts]}
    if isinstance(exc, OSError):
        return {"kind": "infrastructure_error", "code": "io_error", "attempts": []}
    return {"kind": "evaluator_error", "code": "unexpected_evaluator_error", "attempts": []}


def summarize_outcomes(rows):
    counts = {k: 0 for k in ("correct", "incorrect", "unscored", "model_failure",
                             "infrastructure_error", "evaluator_error")}
    recovered = first_attempt_failed = inference_attempts = 0
    for row in rows:
        attempts = row.get("attempts", [])
        inference_attempts += len(attempts)
        first_attempt_failed += bool(attempts and attempts[0]["status"] == "error")
        if row.get("error") is not None:
            counts[row.get("failure_kind") or "evaluator_error"] += 1
        else:
            outcome = "correct" if row.get("correct") is True else "incorrect" if row.get("correct") is False else "unscored"
            counts[outcome] += 1
            recovered += len(attempts) > 1 and attempts[0]["status"] == "error"
    return {"outcomes": counts, "total_cases": len(rows), "inference_attempts": inference_attempts,
            "first_attempt_failed": first_attempt_failed, "recovered_cases": recovered}
