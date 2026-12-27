"""Freeze only the factual fields used for generation and cross-checks."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).parent
SOURCES = {
    "countries": "/usr/share/iso-codes/json/iso_3166-1.json",
    "zones": "/usr/share/zoneinfo/iso3166.tab",
    "elements": "https://raw.githubusercontent.com/Bowserinator/Periodic-Table-JSON/master/PeriodicTableJSON.json",
    "atoms": "https://raw.githubusercontent.com/andrejewski/periodic-table/master/data.json",
}


def snapshot():
    raw = {k: urlopen(v, timeout=30).read() if v.startswith("https:") else Path(v).read_bytes()
           for k, v in SOURCES.items()}
    facts = {
        "countries": {x["name"]: x["alpha_2"] for x in json.loads(raw["countries"])["3166-1"]},
        "zones": {n: c for c, n in (line.split("\t") for line in raw["zones"].decode().splitlines()
                                    if line and not line.startswith("#"))},
        "elements": {x["name"]: x["number"] for x in json.loads(raw["elements"])["elements"]},
        "atoms": {x["name"]: x["atomicNumber"] for x in json.loads(raw["atoms"])},
    }
    for a, b in [("countries", "zones"), ("elements", "atoms")]:
        names = sorted(k for k, v in facts[a].items() if k.isalpha() and facts[b].get(k) == v)
        for key in (a, b):
            facts[key] = {k: facts[key][k] for k in names}
    return {k: dict(source=v, sha256=hashlib.sha256(raw[k]).hexdigest(), facts=facts[k])
            for k, v in SOURCES.items()}


if __name__ == "__main__":
    print(json.dumps(snapshot(), indent=2, ensure_ascii=False))
