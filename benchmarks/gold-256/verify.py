"""Recompute verdicts from text, with no generator imports or reliance on gold."""
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from decimal import Decimal
from graphlib import TopologicalSorter
from pathlib import Path

ROOT = Path(__file__).parent
SOURCES = json.loads((ROOT/"sources.json").read_text())
WEEK = "Sun Mon Tue Wed Thu Fri Sat".split()


def require(test, reason):
    if not test:
        raise ValueError(reason)


def match(pattern, text):
    m = re.fullmatch(pattern, text)
    require(m, f"Unrecognized text {text!r}")
    return m.groups()


def proportion(text):
    if " out of " in text or "/" in text:
        a, b = re.split(" out of |/", text)
        return Decimal(a)/Decimal(b)
    if text.endswith("%"):
        return Decimal(text[:-1])/100
    return Decimal(text)


def quantity(text):
    amount, unit = match(r"(?:That equals )?([0-9,]+(?:\.0)?) (g|cm|mL|m)\.?", text)
    if "," in amount:
        match(r"\d{1,3}(?:,\d{3})+", amount)
    return Decimal(amount.replace(",", "")), unit


def duration(text):
    if " h " in text:
        h, m = match(r"(\d+) h (\d+) min", text)
        return int(h)*3600+int(m)*60
    n, unit = match(r"(?:It lasts )?(\d+) (minutes|seconds)\.?", text)
    return int(n)*(60 if unit == "minutes" else 1)


def policy_checker(prompt):
    activity, = re.findall(r"(\w+) is (?:permitted|forbidden)", prompt.lower())
    equivalents = {
        "photography": ("taking photos", "take pictures"),
        "drawing": ("sketching", "draw"),
        "running": ("going for a run", "run"),
        "cycling": ("riding a bike", "ride bicycles"),
        "singing": ("singing a song", "sing"),
        "eating": ("having a snack", "eat food"),
        "filming": ("making a video", "record videos"),
        "dancing": ("dancing to music", "dance"),
    }
    gerund, verb = equivalents[activity]
    require(f"visitors {verb}" in prompt, prompt)

    def decode(text):
        claims = set()
        for clause in text.lower().rstrip(".").split(". "):
            if clause in ("yes", f"visitors may {verb}", f"{gerund} is allowed",
                          f"there is no ban on {activity}"):
                claims.add(True)
            elif clause in ("no", f"{activity} is prohibited", f"visitors may not {verb}",
                            f"{gerund} is banned"):
                claims.add(False)
            else:
                raise ValueError(clause)
        return claims.pop() if len(claims) == 1 else "contradiction"
    return decode


def solve(group, prompt):
    if group == "equivalence":
        nums = list(map(Decimal, re.findall(r"\d+", prompt)))
        value = nums[0]/100 if "percent" in prompt else nums[1]/nums[0]
        return value, proportion, "Decimal division of the stated quantities"
    if group == "measurement":
        n, source, target = re.search(r"(\d+) (kg|km|m|L).* in (\w+)", prompt).groups()
        exponents = {"kg": 3, "g": 0, "km": 3, "m": 0, "cm": -2, "L": 0, "mL": -3}
        require((source, target) in {("kg", "g"), ("km", "m"), ("L", "mL"), ("m", "cm")}, prompt)
        return (Decimal(n).scaleb(exponents[source]-exponents[target]), target), quantity, "SI prefix powers"
    if group == "elapsed":
        start, end = [datetime.strptime(s, "%H:%M") for s in re.findall(r"\d\d:\d\d", prompt)]
        return int((end-start).total_seconds()), duration, "Clock subtraction in seconds"
    if group == "weekday":
        y, m, d = map(int, re.search(r"(\d{4})-(\d\d)-(\d\d)", prompt).groups())
        y -= int(m < 3)
        offsets = (0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4)
        value = WEEK[(y+y//4-y//100+y//400+offsets[m-1]+d) % 7]
        def weekday(s):
            day, = match(r"(?:It fell on a |The day was )?([A-Za-z]+)\.?", s)
            require(day in WEEK + "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(), s)
            return day[:3]
        return value, weekday, "Gregorian weekday congruence"
    if group == "countries":
        name = re.search(r"(?:identify|for) (\w+)", prompt).group(1)
        def code(s):
            return match(rf"(?:{name} uses |The code is |ISO code )?([A-Z]{{2}})\.?", s)[0]
        return SOURCES["zones"]["facts"][name], code, f"tzdata ISO 3166 entry for {name}"
    if group == "elements":
        name = re.search(r"of (\w+)", prompt).group(1)
        def number(s):
            return int(match(r"(?:There are |Its atomic number is )?(\d+)(?: protons)?\.?", s)[0])
        return SOURCES["atoms"]["facts"][name], number, f"Second periodic table entry for {name}"
    if group == "policy":
        word, = re.findall(r"\b(permitted|forbidden)\b", prompt)
        return word == "permitted", policy_checker(prompt), f"Every clause must agree with {word}"
    if group == "ordering":
        graph = TopologicalSorter()
        for clause in prompt.split(". ")[:2]:
            x, relation, y = match(r"(\w+) (?:arrived|finished) (before|after) (\w+)", clause)
            graph.add(y, x) if relation == "before" else graph.add(x, y)
        chain = list(graph.static_order())
        first = prompt.endswith("first?")
        suffix = " was first" if first else " finished last"
        def participant(s):
            name, = match(rf"(?:It was |The answer is )?(\w+)(?:{suffix})?\.?", s)
            require(name in chain, name)
            return name
        return chain[0 if first else -1], participant, " < ".join(chain)
    raise ValueError(group)


def grade(group, prompt, reference, answers):
    expected, decode, method = solve(group, prompt)
    require(decode(reference) == expected, f"Bad reference for {prompt}")
    observed = [decode(a) for a in answers]
    return dict(method=method, expected=str(expected), observed=list(map(str, observed)),
                verdict=[int(v == expected) for v in observed])


def audit():
    ids, prompts, records, splits = set(), set(), {}, {}
    for split, n in [("dev", 64), ("test", 192)]:
        path = ROOT/f"{split}.json"
        rows = json.loads(path.read_text())
        require(len(rows) == n, split)
        balance = Counter()
        for r in rows:
            uid = r["id"]
            prompt = " ".join(r["prompt"].casefold().split())
            require(uid not in ids and prompt not in prompts, uid)
            ids.add(uid)
            prompts.add(prompt)
            require(len(r["answers"]) == len(set(r["answers"])) == 2, uid)
            result = grade(r["group"], r["prompt"], r["reference"], r["answers"])
            require(result["verdict"] == r["gold"] and all(type(x) is int for x in r["gold"]), uid)
            records[uid] = dict(split=split, **result)
            balance[r["group"], tuple(r["gold"])] += 1
        require(len(balance) == 32 and set(balance.values()) == {n//32}, split)
        literal = sum(a == r["reference"] for r in rows for a in r["answers"])
        require(literal == n//4, "Unexpected literal matches")
        splits[split] = dict(questions=n, candidates=2*n, correct=n, incorrect=n, literal=literal,
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return dict(splits=splits, checks=records)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, ensure_ascii=False))
