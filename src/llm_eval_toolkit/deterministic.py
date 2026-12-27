"""Exact short-answer comparison. No dataset, label or model dependencies."""
import re
from fractions import Fraction

from . import facts, policy

NUMERIC = frozenset({"equivalence", "measurement", "elapsed"})
DOMAINS = NUMERIC | facts.DOMAINS | {"policy"}
_NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
_UNITS = {
    "kg": ("g", 1000), "g": ("g", 1), "mg": ("g", Fraction(1, 1000)),
    "km": ("m", 1000), "m": ("m", 1), "cm": ("m", Fraction(1, 100)),
    "mm": ("m", Fraction(1, 1000)), "L": ("mL", 1000), "l": ("mL", 1000),
    "mL": ("mL", 1), "ml": ("mL", 1),
}
_WORDS = {"kilogram": "kg", "gram": "g", "milligram": "mg"}
for prefix, short in [("", ""), ("kilo", "k"), ("centi", "c"), ("milli", "m")]:
    for suffix in ("meter", "metre"):
        _WORDS[prefix+suffix] = short+"m"
for suffix in ("liter", "litre"):
    _WORDS[suffix] = "L"
    _WORDS["milli"+suffix] = "mL"
_TIME = {word: seconds for seconds, aliases in [
    (86400, "d day days"), (3600, "h hr hrs hour hours"),
    (60, "m min mins minute minutes"), (1, "s sec secs second seconds")
] for word in aliases.split()}
_PART = re.compile(rf"({_NUMBER})\s*([a-z]+)")


def _number(text):
    return Fraction(text.replace(",", ""))


def _scalar(text, *, allow_percent=True):
    if re.fullmatch(_NUMBER, text):
        return _number(text)
    ratio = re.fullmatch(rf"({_NUMBER})\s*(?:/| out of )\s*({_NUMBER})", text, re.I)
    if ratio:
        return _number(ratio[1]) / _number(ratio[2])
    percent = re.fullmatch(rf"({_NUMBER})\s*(?:%|percent)", text, re.I)
    if percent and allow_percent:
        return _number(percent[1])/100
    raise ValueError("Unsupported scalar")


def _duration(text):
    clock = re.fullmatch(r"([0-9]+):([0-5][0-9]):([0-5][0-9])", text)
    if clock:
        return sum(int(v)*scale for v, scale in zip(clock.groups(), (3600, 60, 1)))
    total = Fraction(0)
    previous = None
    while text:
        part = _PART.match(text)
        if not part or part[2] not in _TIME:
            raise ValueError("Unsupported duration")
        scale = _TIME[part[2]]
        amount = _number(part[1])
        if amount < 0 or (previous is not None and scale >= previous):
            raise ValueError("Invalid duration component")
        total += amount*scale
        previous = scale
        text = text[part.end():].strip()
        if text:
            text = re.sub(r"^(?:,\s*(?:and )?|and )", "", text)
            if not text or text.startswith(("+", "-")):
                raise ValueError("Invalid duration separator")
    return total


def normalize(group, text):
    """Return (base unit, exact value), or None outside the supported grammar."""
    if not isinstance(text, str) or len(text) > 256:
        return None
    text = " ".join(text.replace("−", "-").split()).removesuffix(".")
    text = re.sub(r"^(?:the answer is|that equals|it lasts|it takes|the duration is) ",
                  "", text, flags=re.I)
    if not text:
        return None
    try:
        if group == "equivalence":
            return "scalar", _scalar(text)
        if group == "elapsed":
            return "s", _duration(text.lower())
        if group == "measurement":
            match = re.fullmatch(r"(.+?)\s*([a-zA-Z]+)", text)
            if match:
                symbol = match[2]
                if symbol not in _UNITS:
                    symbol = _WORDS.get(symbol.lower().removesuffix("s"))
                if symbol in _UNITS:
                    unit, scale = _UNITS[symbol]
                    return unit, _scalar(match[1], allow_percent=False) * scale
    except (ValueError, ZeroDivisionError):
        return None
    return None


def score(group, reference, answer, *, prompt=None, scorer=None, threshold=.8):
    """Return an auditable 1, 0 or None (review required)."""
    if group == "policy":
        return policy.score(prompt, reference, answer, scorer=scorer, threshold=threshold)
    if group in facts.DOMAINS:
        return facts.score(group, prompt, reference, answer)
    expected = normalize(group, reference)
    actual = normalize(group, answer)
    if group not in DOMAINS:
        reason, grade = "unsupported_domain", None
    elif expected is None:
        reason, grade = "unparsed_reference", None
    elif actual is None:
        reason, grade = "unparsed_answer", None
    elif expected[0] != actual[0]:
        reason, grade = "different_dimensions", 0
    elif expected[1] == actual[1]:
        reason, grade = "equivalent", 1
    else:
        reason, grade = "different_values", 0

    def show(value):
        return None if value is None else {"unit": value[0], "value": str(value[1])}

    return dict(grade=grade, reason=reason, reference=show(expected), answer=show(actual))


def evaluate_numeric(rows):
    return evaluate_rows(rows, numeric_only=True)


def evaluate_rows(rows, *, numeric_only=False, policy_only=False, scorer=None, threshold=.8):
    """Grade targeted answers once per slot without requiring an inference run."""
    domains = {"policy"} if policy_only else NUMERIC if numeric_only else DOMAINS
    audit, skipped = [], []
    for row in rows:
        group = row["group"]
        if group not in domains:
            skipped.append(row["id"])
            continue
        checks = [score(group, row["reference"], a, prompt=row.get("prompt"), scorer=scorer,
                        threshold=threshold) for a in row["answers"]]
        grades = [c["grade"] for c in checks]
        audit.append(dict(item=row["id"], group=group, checks=checks, gold=row["gold"],
                          exact=grades == row["gold"]))
    pairs = [(c["grade"], gold) for row in audit for c, gold in zip(row["checks"], row["gold"])]
    kind = "policy-v1" if policy_only else "numeric-v1" if numeric_only else "deterministic-v1"
    return dict(format=kind, questions=len(audit), answers=len(pairs), skipped=skipped,
                correct=sum(g == label for g, label in pairs), exact=sum(r["exact"] for r in audit),
                review=sum(g is None for g, _ in pairs), audit=audit)
