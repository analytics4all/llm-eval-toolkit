"""Offline blind paired review. Only reviewer packets should leave the coordinator."""
import json
import secrets
from collections import Counter
from statistics import mean

from .reliability import krippendorff_alpha


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def prepare(study, output, copies=2):
    """Create a new study directory from a JSON study specification."""
    spec = json.loads(study.read_text(encoding="utf-8"))
    raters, models, rubric = spec["reviewers"], spec["models"], spec["rubric"]
    for names in (raters, models):
        if (not isinstance(names, list) or not all(map(_text, names))
                or len(set(names)) != len(names)):
            raise ValueError("Expected unique nonempty names")
    if len(models) != 2 or "tie" in models or not 2 <= copies <= len(raters):
        raise ValueError("Provide two models (tie is reserved) and enough reviewers for at least two copies")
    if not isinstance(rubric, dict) or not rubric:
        raise ValueError("A rubric is required")
    for name, levels in rubric.items():
        if not (_text(name) and isinstance(levels, list) and len(levels) >= 2
                and all(map(_text, levels)) and len(set(levels)) == len(levels)):
            raise ValueError("Each criterion needs distinct descriptions from lowest to highest")

    items = spec["items"]
    if not isinstance(items, list) or not items:
        raise ValueError("Provide at least one item")
    rng = secrets.SystemRandom()
    rng.shuffle(items)
    rng.shuffle(raters)
    packets = [{"reviewer": r, "rubric": rubric, "tasks": []} for r in raters]
    key = {}
    seen = set()
    for i, item in enumerate(items):
        uid = item["id"]
        answers = item["answers"]
        if (not _text(uid) or uid in seen or not _text(item["prompt"])
                or not isinstance(answers, dict) or set(answers) != set(models)
                or not all(map(_text, answers.values()))):
            raise ValueError("Each item needs a unique ID, prompt and both answers")
        seen.add(uid)
        for j in range(copies):
            packet = packets[(i * copies + j) % len(raters)]
            token = secrets.token_hex(16)
            order = rng.sample(models, 2)
            key[token] = {"item": uid, "order": order}
            packet["tasks"].append({
                "token": token, "prompt": item["prompt"],
                "A": answers[order[0]], "B": answers[order[1]],
                "scores": {side: dict.fromkeys(rubric) for side in "AB"},
                "preference": None, "comment": "",
            })

    output.mkdir(mode=0o700)
    files = {}
    for i, packet in enumerate(packets):
        if packet["tasks"]:
            rng.shuffle(packet["tasks"])
            filename = f"review-{i+1}.json"
            files[filename] = packet["reviewer"]
            (output / filename).write_text(json.dumps(packet, indent=2), encoding="utf-8")
    private = dict(models=models, packets=packets, key=key)
    (output / "private.json").write_text(json.dumps(private), encoding="utf-8")
    return files


def summarize(private, submissions):
    """Validate complete reviewer packets, restore model identities and score agreement."""
    study = json.loads(private.read_text(encoding="utf-8"))
    models, key = study["models"], study["key"]
    expected = {p["reviewer"]: p for p in study["packets"] if p["tasks"]}
    rubric = study["packets"][0]["rubric"]
    rows = []
    for path in submissions:
        packet = json.loads(path.read_text(encoding="utf-8"))
        reviewer = packet["reviewer"]
        original = expected.pop(reviewer, None)
        if original is None or packet["rubric"] != rubric:
            raise ValueError("Duplicate or unknown reviewer, or changed rubric")
        for task, source in zip(packet["tasks"], original["tasks"], strict=True):
            scores = task.pop("scores")
            choice = task.pop("preference")
            comment = task.pop("comment")
            for field in ("scores", "preference", "comment"):
                source.pop(field)
            if task != source or choice not in ("A", "B", "tie") or not isinstance(comment, str):
                raise ValueError("Changed task or invalid preference/comment")
            if not isinstance(scores, dict) or set(scores) != {"A", "B"}:
                raise ValueError("Both score sets are required")
            for values in scores.values():
                if not isinstance(values, dict) or values.keys() != rubric.keys():
                    raise ValueError("Score every rubric criterion")
                for name, value in values.items():
                    if type(value) is not int or not 1 <= value <= len(rubric[name]):
                        raise ValueError(f"Invalid score for {name}")
            assignment = key[task["token"]]
            sides = dict(zip("AB", assignment["order"]))
            rows.append(dict(item=assignment["item"], reviewer=reviewer,
                             preference=sides.get(choice, "tie"), comment=comment,
                             scores={sides[s]: scores[s] for s in "AB"}))
    if expected:
        raise ValueError(f"Missing reviews from {list(expected)}")

    votes = Counter(r["preference"] for r in rows)
    by_item = {}
    for row in rows:
        by_item.setdefault(row["item"], []).append(row)
    # Alpha uses within-item coincidences, so reviewer column order is immaterial.
    agreement = krippendorff_alpha([[r["preference"] for r in group]
                                    for group in by_item.values()])
    means = {m: {c: mean(r["scores"][m][c] for r in rows) for c in rubric}
             for m in models}
    return dict(items=len(by_item), votes={m: votes[m] for m in [*models, "tie"]},
                mean_scores=means, preference_agreement=agreement, reviews=rows)
