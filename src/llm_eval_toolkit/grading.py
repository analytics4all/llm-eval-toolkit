"""Deterministic grading for versioned Core 100 prompts."""
import re
from decimal import Decimal

SUITE = "core-100-v1"
RULES = {"facts": "short", "mathematics": "number", "reasoning": "short",
         "instructions": "exact", "hallucination": "short"}
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")


def validate_suite(items):
    if not any("suite" in item for item in items.values()):
        return
    for key, item in items.items():
        category = item.get("category")
        if (item.get("suite") != SUITE or not isinstance(category, str)
                or category not in RULES or item.get("rule") != RULES[category]
                or "reference" not in item or not isinstance(item.get("aliases"), list)
                or not all(isinstance(a, str) and a.strip() for a in item["aliases"])
                or (item["rule"] == "number" and not NUMBER.fullmatch(item["reference"]))):
            raise ValueError(f"Invalid or mixed benchmark metadata at {key}")


def grade(item, answer):
    if not answer:
        return False
    ref = item["reference"]
    answer = answer.strip()
    if item["rule"] == "exact":
        return answer.replace("\r\n", "\n") == ref
    if item["rule"] == "number":
        return bool(NUMBER.fullmatch(answer)) and Decimal(answer) == Decimal(ref)

    def normalize(text):
        return " ".join(text.casefold().split()).removesuffix(".")

    return any(normalize(answer) == normalize(v) for v in [ref, *item["aliases"]])


def annotate(items, rows):
    for row in rows:
        item = items[row["id"]]
        row.update(category=item["category"], reference=item["reference"],
                   correct=grade(item, row["answer"]))


def breakdown(rows):
    def counts(group):
        passed = sum(r["correct"] for r in group)
        return dict(passed=passed, total=len(group), accuracy=passed/len(group),
                    errors=sum(r["error"] is not None for r in group))

    return {name: counts(group) for name in ["overall", *RULES]
            if (group := [r for r in rows if name == "overall" or r["category"] == name])}
