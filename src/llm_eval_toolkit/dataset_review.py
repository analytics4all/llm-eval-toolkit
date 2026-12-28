"""Hash-bound, item-level dataset review protocol. No invented human sign-off."""
from collections import Counter
from .dataset_registry import validate_snapshot
from .release_gate import read_json


def review_template(snapshot, author_id):
    snapshot = validate_snapshot(snapshot)
    if not isinstance(author_id, str) or not author_id.strip():
        raise ValueError("Specify the dataset author's ID")
    return {"format": "dataset-review-v1", "dataset_sha256": snapshot["sha256"],
            "author_id": author_id, "reviewer_id": None,
            "items": [{"id": row["id"], "decision": "pending", "notes": ""}
                      for row in snapshot["records"]]}


def validate_review(snapshot, review):
    snapshot = validate_snapshot(snapshot)
    if (not isinstance(review, dict)
            or set(review) != {"format", "dataset_sha256", "author_id", "reviewer_id", "items"}
            or review["format"] != "dataset-review-v1" or review["dataset_sha256"] != snapshot["sha256"]
            or not isinstance(review["author_id"], str) or not review["author_id"].strip()
            or not isinstance(review["items"], list)):
        raise ValueError("Review must bind to this dataset snapshot")
    reviewer = review["reviewer_id"]
    if reviewer is not None and (not isinstance(reviewer, str) or not reviewer.strip()
                                 or reviewer.strip().casefold() == review["author_id"].strip().casefold()):
        raise ValueError("Reviewer must be distinct from author")
    expected = {r["id"] for r in snapshot["records"]}
    seen = set()
    counts = Counter()
    for item in review["items"]:
        if (not isinstance(item, dict) or set(item) != {"id", "decision", "notes"}
                or not isinstance(item["id"], str) or item["id"] not in expected or item["id"] in seen
                or item["decision"] not in ("pending", "accept", "revise")
                or not isinstance(item["notes"], str)):
            raise ValueError("Invalid or duplicate item-level review")
        if item["decision"] != "pending" and reviewer is None:
            raise ValueError("Decisions require a named reviewer distinct from author")
        if item["decision"] == "revise" and not item["notes"].strip():
            raise ValueError("Requested revision needs a rationale")
        seen.add(item["id"])
        counts[item["decision"]] += 1
    if seen != expected:
        raise ValueError("Review must account for every case")
    complete = counts["accept"] == len(expected)
    return {"format": "dataset-review-result-v1", "dataset_sha256": snapshot["sha256"],
            "status": "complete_attested" if complete else "incomplete",
            "counts": {k: counts[k] for k in ("accept", "revise", "pending")},
            "limitation": "IDs and decisions are self-attested; reviewer identity and independence require external verification."}


def load_review(snapshot, path):
    review, sha256 = read_json(path)
    return {**validate_review(snapshot, review), "review_sha256": sha256}
