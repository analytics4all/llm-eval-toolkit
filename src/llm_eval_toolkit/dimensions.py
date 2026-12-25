"""Independent Core 100 scores. None means unassessed, never a failed check."""
import json
import re
from collections import Counter

from .grading import NUMBER, SUITE, grade, validate_suite

AXES = ("factual", "semantic", "compliance")
# Output shapes only. The value inside the shape is assessed separately.
SHAPES = (
    r"[a-z]+", r"[A-Z]+_[A-Z]+", r"[a-z]+(?:,[a-z]+){2}", r"[a-z]+",
    r"[0-9]+", r"[A-Z]+", r"[A-Z][a-z]*", r"[a-z]+ [a-z]+ [a-z]+",
    r"[a-z0-9]+", r"[0-9]+ [0-9]+ [0-9]+", r"[0-9]{4}-[0-9]{2}-[0-9]{2}",
    r"[a-z]+\n[a-z]+", r"\[-?[0-9]+,-?[0-9]+\]", r"[a-z]+", r"[0-9]{5}",
    r"[A-Z][a-z]*-[a-z]+", r"\(.{3}\)", r"[a-z](?:,[a-z]){2}", r"[A-Za-z]+!!!", r"[A-Z]+",
)


def compliant(q, text):
    category = q["category"]
    if category == "mathematics":
        return bool(NUMBER.fullmatch(text))
    if category == "hallucination":
        return text in ("SUPPORTED", "UNSUPPORTED")
    if category == "instructions":
        match = re.fullmatch(r"ins-(0[1-9]|1[0-9]|20)", q["id"])
        return bool(re.fullmatch(SHAPES[int(match[1])-1], text)) if match else None
    if category == "reasoning":
        text = text.removesuffix(".")
        if q["id"] in ("rea-07", "rea-13", "rea-17"):
            return bool(NUMBER.fullmatch(text))
        if "yes or no" in q["prompt"].lower():
            return text.lower() in ("yes", "no")
        return bool(re.fullmatch(r"[\w-]+", text))
    # Short named entities can contain several words. Defer ambiguous phrases.
    if grade(q, text) or re.fullmatch(r"[\w-]+[.]?", text):
        return True
    if re.search(r"\b(is|are|was|forms|wrote|has|makes|located|through|flows)\b|[\n:]", text, re.I):
        return False
    return None


# Declarative subject phrases are tied to the corresponding Core 100 item.
SUBJECTS = (
    "capital of Canada", "element with atomic number 8", "author of Pride and Prejudice",
    "largest ocean", "planet closest to the Sun", "SI base unit of electric current",
    "country containing Petra", "outer covering of the human body",
    "official language of Brazil", "painter of Guernica", "most abundant gas in dry air",
    "currency of Japan", "smallest prime number", "instrument that measures atmospheric pressure",
    "capital of Kenya", "composer of The Magic Flute", "natural satellite of Earth",
    "continent containing the South Pole", "vitamin also called ascorbic acid",
    "river that flows through Baghdad",
)


def meaning(q, text):
    if grade(q, text):
        return True
    if q["category"] == "instructions":
        if q["id"] == "ins-13":
            raw = text.removeprefix("```json").removesuffix("```").strip()
            try:
                return json.loads(raw) == json.loads(q["reference"])
            except ValueError:
                return None
        def tokens(s):
            return re.findall(r"\w+", s.casefold().replace("_", " "))
        if tokens(text) == tokens(q["reference"]):
            return True
        return None
    if q["category"] == "mathematics":
        if NUMBER.fullmatch(text):
            return False
        match = re.fullmatch(r"(?:the )?(?:answer|result)\s*(?:is|:)\s*([+-]?[0-9]+(?:\.[0-9]+)?)\.?", text, re.I)
        return grade(q, match[1]) if match else None
    if q["category"] == "hallucination":
        match = re.fullmatch(r'(?:label:\s*)?"?(un)?supported\.?"?', text, re.I)
        if match:
            return ("unsupported" if match[1] else "supported") == q["reference"].lower()
        return None
    if q["id"] in ("fac-01", "fac-05", "fac-15") and re.fullmatch(r"[a-zA-Z]+[.]?", text):
        return False
    if q["category"] == "reasoning" and "yes or no" in q["prompt"].lower() and text.lower().rstrip(".") in ("yes", "no"):
        return False
    # Only strip a complete, unambiguous answer frame. Mere mentions do not count.
    frames = ["the answer is", "answer:"]
    if q["category"] == "facts":
        frames.extend("the " + subject + " is" for i, subject in enumerate(SUBJECTS, 1)
                      if q["id"] == f"fac-{i:02}")
    for frame in frames:
        if text.casefold().startswith(frame.casefold() + " "):
            value = text[len(frame):].strip()
            if grade(q, value):
                return True
            if q["id"] in ("fac-01", "fac-05", "fac-15") and re.fullmatch(r"[a-zA-Z]+[.]?", value):
                return False
    return None


def assess(q, row):
    text = (row.get("answer") or "").strip().replace("\r\n", "\n")
    if not text or row.get("error"):
        return dict.fromkeys(AXES)
    semantic = meaning(q, text)
    factual = semantic if q["category"] == "facts" else None
    return dict(factual=factual, semantic=semantic, compliance=compliant(q, text))


def summarize(rows):
    summary = {}
    for axis in AXES:
        eligible = [r for r in rows if axis != "factual" or r["category"] == "facts"]
        counts = Counter(r["scores"][axis] for r in eligible)
        n = counts[True] + counts[False]
        summary[axis] = dict(passed=counts[True], scored=n, eligible=len(eligible),
                             pending=counts[None], rate=counts[True]/n if n else None)
    return summary


def apply_scores(items, rows, reviews=()):
    pending = {}
    for review in reviews:
        key = review["model"], review["id"]
        if key in pending:
            raise ValueError("Duplicate review")
        pending[key] = review
    for model, records in rows.items():
        for r in records:
            q = items[r["id"]]
            r["prompt"] = q["prompt"]
            r["scores"] = assess(q, r)
            r.pop("review", None)
            review = pending.pop((model, r["id"]), None)
            if review is None:
                continue
            if (r["error"] or review["answer"] != r["answer"] or review["prompt"] != q["prompt"]
                    or not review["reviewer"].strip() or not review["note"].strip()):
                raise ValueError("Unmatched or incomplete review")
            for key, value in review["scores"].items():
                if key not in AXES or type(value) is not bool or (
                        key == "factual" and q["category"] != "facts"):
                    raise ValueError("Invalid review dimension")
                r["scores"][key] = value
            r["review"] = {k: review[k] for k in ("reviewer", "note", "scores")}
    if pending:
        raise ValueError("Review does not match any result")


def rescore(args):
    data = json.loads(args.report.read_text(encoding="utf8"))
    def read(path):
        return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]
    questions = read(args.dataset)
    items = {q["id"]: q for q in questions}
    validate_suite(items)
    if (not items or len(items) != len(questions) or data.get("suite") != SUITE
            or any(q.get("suite") != SUITE for q in questions)):
        raise ValueError("Use a matching Core 100 v1 dataset and report")
    rows = data["results"]
    if not rows or rows.keys() != data["summary"].keys():
        raise ValueError("Model mismatch")
    for model, group in rows.items():
        if [r["id"] for r in group] != list(items):
            raise ValueError("Prompt IDs or order do not match")
        for r in group:
            q = items[r["id"]]
            if (r["model"] != model or r["reference"] != q["reference"]
                    or r["category"] != q["category"] or r.get("prompt", q["prompt"]) != q["prompt"]
                    or r["correct"] != grade(q, r["answer"])):
                raise ValueError("Source data or strict grade mismatch")
    apply_scores(items, rows, read(args.reviews) if args.reviews else [])
    for model, group in rows.items():
        data["summary"][model]["dimensions"] = summarize(group)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    return 0
