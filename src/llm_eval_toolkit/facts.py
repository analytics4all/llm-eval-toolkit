"""Derive short factual answers from constrained natural-language prompts."""
import re
from datetime import date, timedelta
from graphlib import CycleError, TopologicalSorter

from .fact_tables import COUNTRIES, ELEMENTS

DOMAINS = frozenset({"weekday", "calendar", "countries", "elements", "ordering"})
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
COUNTRY = {name.casefold(): codes for name, codes in COUNTRIES.items()}
ATOM = {name.casefold(): pair for name, pair in ELEMENTS.items()}
ATOM.update({"aluminum": ATOM["aluminium"], "caesium": ATOM["cesium"]})
SYMBOLS = {symbol: (n, symbol) for n, symbol in ELEMENTS.values()}


def _match(pattern, text):
    result = re.fullmatch(pattern, text, re.I)
    if not result:
        raise ValueError("unsupported form")
    return result.groups()


def _weekday(prompt):
    offset, direction, iso = _match(
        r"(?:which weekday|what (?:weekday|day of the week)|on what day of the week) "
        r"(?:was|is|did|will) (?:([0-9]{1,6}) days? (before|after) )?"
        r"([0-9]{4}-[0-9]{2}-[0-9]{2})(?: fall| be)?", prompt)
    day = date.fromisoformat(iso)
    if offset:
        day += timedelta(days=int(offset)*(-1 if direction.lower() == "before" else 1))

    def decode(text):
        value, = _match(r"(?:it fell on a |the day was |it is |it was )?([a-z]+)", text)
        return next(d for d in DAYS if value.lower() in (d.lower(), d[:3].lower()))

    return DAYS[day.weekday()], decode


def _calendar(prompt):
    iso = r"([0-9]{4}-[0-9]{2}-[0-9]{2})"
    if prompt.lower().startswith("how many days"):
        start, end = _match(rf"how many days (?:are there )?from {iso} to {iso}", prompt)
        days = (date.fromisoformat(end) - date.fromisoformat(start)).days
        if days < 0:
            raise ValueError("reversed interval")

        def decode_days(text):
            return int(_match(r"([0-9]+)(?: days?)?", text)[0])

        return days, decode_days
    if prompt.lower().startswith("what date"):
        offset, direction, start = _match(
            rf"what date is ([0-9]{{1,6}}) days? (before|after) {iso}", prompt)
        sign = -1 if direction.lower() == "before" else 1
        expected = date.fromisoformat(start) + timedelta(days=sign*int(offset))

        def decode_date(text):
            return date.fromisoformat(_match(iso, text)[0]).isoformat()

        return expected.isoformat(), decode_date
    return _weekday(prompt)


def _countries(prompt):
    if prompt.lower().startswith("which two letters"):
        name, = _match(r"Which two letters identify (.+) under ISO 3166-1 alpha-2", prompt)
        digits = "2"
    else:
        digits, name = _match(r"(?:give|what is) the ISO (?:3166-1 )?alpha-([23]) code for (.+)", prompt)
    expected = COUNTRY[name.casefold()][int(digits)-2]

    def decode(text):
        code, = _match(rf"(?:the code is |ISO code |{re.escape(name)} uses )?([a-z]{{2,3}})", text)
        return code.upper()

    return expected, decode


def _elements(prompt):
    if prompt.lower().startswith("how many"):
        name, = _match(r"how many protons does (?:a nucleus of )?([a-z]+) (?:contain|have)", prompt)
        field = "atomic number"
    else:
        field, name = _match(r"what is the (atomic number|chemical symbol) (?:of|for) ([a-z]+)", prompt)
    number, symbol = SYMBOLS[name] if name in SYMBOLS else ATOM[name.lower()]
    if field.lower() == "chemical symbol":
        def decode_symbol(text):
            value, = _match(r"(?:the (?:chemical )?symbol is )?([a-z]{1,2})", text)
            return value  # Chemical symbols are case sensitive.
        return symbol, decode_symbol

    def decode_number(text):
        value, = _match(r"(?:its atomic number is |there are |there is )?([0-9]+)(?: protons?)?", text)
        return int(value)

    return number, decode_number


def _ordering(prompt):
    clauses = prompt.split(". ")
    action, target = _match(r"Who (arrived|finished) (first|last)", clauses[-1])
    # A unique source forces the first participant. Reverse all edges for last.
    graph = TopologicalSorter()
    for clause in clauses[:-1]:
        x, relation, y = _match(rf"([a-z]+) {action} (before|after) ([a-z]+)", clause)
        if (relation.lower() == "after") != (target.lower() == "last"):
            x, y = y, x
        graph.add(y.casefold(), x.casefold())
    graph.prepare()
    candidates = graph.get_ready()
    if len(candidates) != 1:
        raise ValueError("no unique endpoint")

    def decode(text):
        name, = _match(rf"(?:it was |the answer is )?([a-z]+)(?: (?:was|{action}) {target})?", text)
        return name.casefold()

    return candidates[0], decode


_SOLVERS = {"weekday": _weekday, "calendar": _calendar, "countries": _countries, "elements": _elements,
            "ordering": _ordering}


def score(group, prompt, reference, answer):
    """Abstain on ambiguous questions, conflicting keys and unparsed responses."""
    result = dict(grade=None, reason="unsupported_prompt", expected=None, reference=None, answer=None)
    if not isinstance(prompt, str) or len(prompt) > 2048:
        return result
    try:
        expected, decode = _SOLVERS[group](" ".join(prompt.split()).rstrip("?."))
    except CycleError:
        result["reason"] = "cyclic_order"
        return result
    except (ValueError, OverflowError, KeyError):
        return result
    result["expected"] = expected
    for field, text in (("reference", reference), ("answer", answer)):
        result["reason"] = "unparsed_" + field
        if not isinstance(text, str) or len(text) > 256:
            return result
        try:
            result[field] = decode(" ".join(text.split()).removesuffix("."))
        except (ValueError, StopIteration):
            return result
        if field == "reference" and result[field] != expected:
            result["reason"] = "reference_conflict"
            return result
    correct = result["answer"] == expected
    result.update(grade=int(correct), reason="equivalent" if correct else "different_values")
    return result
