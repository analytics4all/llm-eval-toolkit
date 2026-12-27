"""Scoped permission inference with optional NLI for indirect wording."""
import re
from .groundedness import _validated

# Forms in each row refer to one activity, including its verb phrase.
ACTIVITIES = (
    ("cycling", "riding a bike", "ride bicycles", "ride a bike", "cycle", "biking"),
    ("photography", "taking photos", "take pictures", "take photos", "taking pictures",
     "take photographs", "taking photographs", "photos", "pictures"),
    ("filming", "making a video", "record videos", "recording videos", "film"),
    ("singing", "singing a song", "sing"),
    ("dancing", "dancing to music", "dance"),
    ("drawing", "sketching", "draw", "sketch"),
    ("eating", "having a snack", "eat food", "eat"),
    ("running", "going for a run", "run"),
    ("parking", "park", "park cars", "parking cars"),
    ("swimming", "swim"),
    ("smoking", "smoke"),
    ("camping", "camp"),
)
ALIASES = {word: group[0] for group in ACTIVITIES for word in group}
ALLOW = {"permitted", "allowed", "authorized"}
QUALIFIER = re.compile(r"\b(?:unless|if|except|only|sometimes|until|during|when|before|after|"
                       r"might|probably|maybe|possibly|seems|could|or|outside|inside|without|"
                       r"staff|employees|children|members|residents|elsewhere|"
                       r"should|must|required|obligatory|with|at|in|on|near|here)\b")
PERMISSION = re.compile(r"\b(?:free to|welcome to|off limits|against the rules|acceptable|"
                        r"rule out|fine|permission|prohibited|forbidden|allowed|permitted|"
                        r"authorized|banned|permissible|okay|allowed to)\b")


def clean(text):
    return (" ".join(text.casefold().split()).replace("’", "'").replace("can't", "cannot")
            .replace("isn't", "is not").replace("aren't", "are not").replace("mustn't", "must not"))


def literal(clause):
    """Return (activity, polarity), or None for an unrecognized proposition."""
    m = re.fullmatch(r"(.+?) (?:is|are) (not )?(permitted|allowed|authorized|banned|forbidden|prohibited)", clause)
    if m:
        return ALIASES.get(m[1]), (m[3] in ALLOW) != bool(m[2])
    m = re.fullmatch(r"(?:visitors|you|guests) (may not|cannot|can not|must not|may|can|"
                     r"are not allowed to|are allowed to|are permitted to) (.+)", clause)
    if m:
        return ALIASES.get(m[2]), m[1] in {"may", "can", "are allowed to", "are permitted to"}
    m = re.fullmatch(r"there is (no|a) ban on (.+)", clause)
    if m:
        return ALIASES.get(m[2]), m[1] == "no"
    if clause.startswith("no "):
        return ALIASES.get(clause[3:]), False
    return None


def parse_prompt(text):
    text = re.sub(r"^(?:only this rule applies at the [a-z -]+\. |the [a-z -]+ sign says |rule: )",
                  "", text)
    rule, sep, question = text.rstrip("?").rpartition(". ")
    match = re.fullmatch(r"(?:can|may) (?:visitors|guests|you) (.+?)(?: there)?", question)
    if not sep or not match or match[1] not in ALIASES:
        return None
    subject = ALIASES[match[1]]
    premises = [literal(c) for c in re.split(r"\. |; | and | but ", rule)]
    if any(not x or x[0] != subject for x in premises):
        return None
    return subject, rule, {x[1] for x in premises}


def score(prompt, reference, answer, *, scorer=None, threshold=.8):
    """Explicit logic takes precedence. Unknown scope and uncertain NLI require review."""
    if not .5 < threshold <= 1:
        raise ValueError("NLI threshold must be above 0.5 and at most 1")
    result = dict(grade=None, reason="unsupported_prompt", claims=[])
    if not all(isinstance(x, str) and 0 < len(x) <= 1024 for x in (prompt, reference, answer)):
        return result
    parsed = parse_prompt(clean(prompt))
    if not parsed:
        return result
    subject, premise, allowed = parsed
    if len(allowed) != 1:
        return dict(result, reason="conflicting_policy")
    expected = allowed.pop()
    result.update(activity=subject, allowed=expected)
    if clean(reference).rstrip(".") != ("yes" if expected else "no"):
        return dict(result, reason="reference_conflict")
    text = clean(answer).rstrip(".!")
    text = re.sub(r"^(yes|no), (?:but )?", r"\1. ", text)
    clauses = re.split(r"(?:[.!;] |,? (?:but|and|yet|however,?) )", text)
    if len(clauses) > 8 or not all(clauses):
        return dict(result, reason="unsupported_answer")

    pairs = []
    outside_scope = False
    for clause in clauses:
        if clause in ("yes", "no"):
            prop = (subject, clause == "yes")
            hypothesis = subject + (" is allowed." if prop[1] else " is forbidden.")
        else:
            prop = literal(clause)
            hypothesis = clause + "."
        direct = prop is not None and prop[0] == subject
        # Limit NLI fallback to a single, unqualified claim about this activity.
        indirect = (prop is None and PERMISSION.search(clause) and not QUALIFIER.search(clause) and "?" not in clause
                    and {topic for form, topic in ALIASES.items()
                         if re.search(rf"\b{form}\b", clause)} == {subject})
        claim = dict(text=clause, allowed=prop[1] if direct else None,
                     method="logic" if direct else "review")
        result["claims"].append(claim)
        if not direct and not indirect:
            outside_scope = True
        elif scorer is not None:
            pairs.append((claim, (premise + ".", hypothesis)))

    if outside_scope:
        return dict(result, reason="unresolved_claim")
    if pairs:
        scores = scorer.predict([pair for _, pair in pairs])
        for (claim, _), raw in zip(pairs, scores, strict=True):
            probs = _validated(raw)
            label = max(probs, key=probs.get)
            claim["nli"] = probs
            if label != "neutral" and probs[label] >= threshold:
                inferred = expected if label == "entailment" else not expected
                if claim["allowed"] is None:
                    claim.update(allowed=inferred, method="nli")
                else:
                    claim["nli_disagrees"] = inferred != claim["allowed"]

    polarities = {c["allowed"] for c in result["claims"]}
    if {True, False} <= polarities:
        return dict(result, grade=0, reason="self_contradiction")
    if None in polarities:
        return dict(result, reason="unresolved_claim")
    if expected not in polarities:
        return dict(result, grade=0, reason="policy_contradiction")
    return dict(result, grade=1, reason="entailed")
