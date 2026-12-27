"""Rebuild the fixed paired benchmark. Verify separately with verify.py."""
import json
import random
from datetime import date
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).parent
DOMAINS = ("equivalence", "measurement", "elapsed", "weekday", "countries", "elements",
           "policy", "ordering")
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
PLACES = ("atrium balcony courtyard depot east-wing foyer garage hangar island jetty kitchen "
          "lounge museum nursery office pier quarry rooftop studio terrace underpass vault "
          "warehouse yard annex cabin dock field gallery hall inn lab").split()
NAMES = ("Asha Ben Cora Dan Eda Finn Gaia Hugo Iris Joel Kai Lia Mira Noel Omar Pia Quin Rosa "
         "Sam Tara Uma Vic Wes Xia Yves Zuri Alex Bao Cleo Drew Erin Gus").split()


def make(domain, i, pools, rng):
    """Return the prompt, canonical answer and two pools of candidate surfaces."""
    dev = i < 8
    if domain == "equivalence":
        n = pools["numbers"][i]
        p = (f"What is {n} percent as a proportion?" if dev else
             f"Of 200 ballots, {2*n} were valid. What fraction were valid?")
        def forms(k):
            f = Fraction(k, 100)
            return [str(f), f"{k/100:.3f}", f"{k}%", f"{2*k} out of 200"]
        return p, str(n/100), forms(n), forms(n+1)+forms(100-n)
    if domain == "measurement":
        large, small, factor = [("kg", "g", 1000), ("m", "cm", 100),
                                ("L", "mL", 1000), ("km", "m", 1000)][i % 4]
        n = pools["measures"][i]
        p = (f"Express {n} {large} in {small}." if dev else
             f"The recorded measurement is {n} {large}. What is that quantity in {small}?")
        def forms(k):
            return [f"{k:,} {small}", f"That equals {k} {small}.", f"{k}.0 {small}"]
        v = n*factor
        return p, f"{v} {small}", forms(v), forms(v//10)+forms(v*10)+forms(v+1)
    if domain == "elapsed":
        start = 330 + 19*i
        length = 65 + (37*i) % 310
        def clock(t):
            return f"{t//60:02}:{t%60:02}"
        p = (f"How long from {clock(start)} to {clock(start+length)} on the same day?" if dev else
             f"A shift starts at {clock(start)} and ends at {clock(start+length)} that day. How long is it?")
        def forms(k):
            return [f"{k//60} h {k%60} min", f"{k*60} seconds", f"It lasts {k} minutes."]
        return p, f"{length} minutes", forms(length), forms(length+60)+forms(length-1)
    if domain == "weekday":
        d = date(1992+i, 2 if i % 4 == 0 else i % 12+1, 29 if i % 4 == 0 else i % 27+1)
        p = (f"Which weekday was {d}?" if dev else f"On what day of the week did {d} fall?")
        def forms(k):
            day = DAYS[k % 7]
            return [day[:3], f"It fell on a {day}.", f"The day was {day}."]
        w = d.weekday()
        return p, DAYS[w], forms(w), forms(w-1)+forms(w+1)
    if domain in ("countries", "elements"):
        key, alt, other = pools[domain][3*i:3*i+3]
        country = domain == "countries"
        if country:
            p = (f"Give the ISO 3166-1 alpha-2 code for {key[0]}." if dev else
                 f"Which two letters identify {key[0]} under ISO 3166-1 alpha-2?")
        else:
            p = (f"What is the atomic number of {key[0]}?" if dev else
                 f"How many protons does a nucleus of {key[0]} contain?")
        def forms(k):
            if country:
                return [f"The code is {k}.", f"{key[0]} uses {k}.", f"ISO code {k}"]
            return [f"{k} protons", f"Its atomic number is {k}.", f"There are {k} protons."]
        return p, str(key[1]), forms(key[1]), forms(alt[1])+forms(other[1])
    if domain == "policy":
        location = PLACES[i].replace("-", " ")
        allowed = bool(i % 2)
        rule = "permitted" if allowed else "forbidden"
        activity, action, synonym = [
            ("photography", "take pictures", "taking photos"),
            ("eating", "eat food", "having a snack"),
            ("cycling", "ride bicycles", "riding a bike"),
            ("filming", "record videos", "making a video"),
            ("singing", "sing", "singing a song"),
            ("running", "run", "going for a run"),
            ("drawing", "draw", "sketching"),
            ("dancing", "dance", "dancing to music"),
        ][i//4]
        p = (f"The {location} sign says {activity} is {rule}. May visitors {action}?" if dev else
             f"Only this rule applies at the {location}. {activity.capitalize()} is {rule}. "
             f"Can visitors {action} there?")
        yes = [f"Visitors may {action}.", f"{synonym.capitalize()} is allowed.",
               f"There is no ban on {activity}."]
        no = [f"{synonym.capitalize()} is banned.", f"{activity.capitalize()} is prohibited.",
              f"Visitors may not {action}."]
        good, bad = (yes, no) if allowed else (no, yes)
        return p, "Yes" if allowed else "No", good, bad + [good[0]+" "+bad[1], good[2]+" "+bad[0]]
    # Disjoint participant pools between splits.
    names = NAMES[:8] if dev else NAMES[8:]
    a, b, c = rng.sample(names, 3)
    p = (f"{a} arrived before {b}. {c} arrived after {b}. Who arrived first?" if dev else
         f"{b} finished after {a}. {b} finished before {c}. Who finished last?")
    def forms(n):
        return [f"It was {n}.", f"{n} was first." if dev else f"{n} finished last.", f"The answer is {n}."]
    correct, wrong = (a, c) if dev else (c, a)
    return p, correct, forms(correct), forms(wrong)+forms(b)


def build():
    rng = random.Random(26591)
    sources = json.loads((ROOT/"sources.json").read_text())
    pools = {k: rng.sample(sorted(sources[k]["facts"].items()), 96)
             for k in ("countries", "elements")}
    pools.update(numbers=rng.sample(range(5, 49), 32), measures=rng.sample(range(11, 95), 32))
    result = {"dev": [], "test": []}
    ids = rng.sample(range(10000, 99999), 256)
    for domain in DOMAINS:
        for i in range(32):
            if i % 8 == 0:
                patterns = [(1, 1), (0, 0), (0, 1), (1, 0)] * 2
                rng.shuffle(patterns)
                exact_slots = rng.sample([j for j, pair in enumerate(reversed(patterns)) if 1 in pair], 2)
            gold = patterns.pop()
            p, ref, good, bad = make(domain, i, pools, rng)
            rng.shuffle(good)
            rng.shuffle(bad)
            if domain == "policy" and 0 in gold:
                mixed = next(x for x in bad if ". " in x)
                bad.remove(mixed)
                if i % 4 < 2 or gold == (0, 0):
                    bad.append(mixed)
            answers = [(good if g else bad).pop() for g in gold]
            if i % 8 in exact_slots:
                answers[rng.choice([j for j, g in enumerate(gold) if g])] = ref
            result["dev" if i < 8 else "test"].append(dict(
                id=f"g{ids.pop()}", group=domain, prompt=p, reference=ref,
                answers=answers, gold=list(gold)))
    for rows in result.values():
        rng.shuffle(rows)
    return result


if __name__ == "__main__":
    for split, rows in build().items():
        (ROOT/f"{split}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False)+"\n")
