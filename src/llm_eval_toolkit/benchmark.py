"""Sequential text generation benchmarks with per-prompt paired comparisons."""
import json
import math
import os
import re
import time
from http.client import HTTPException
from itertools import combinations
from statistics import mean, median
from urllib import request, error

from .dimensions import apply_scores, summarize
from .grading import annotate, breakdown, validate_suite
from .quality import lexical_cosine
from .statistical import bootstrap_mean_ci

KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY"}


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def generate(spec, prompt, limit, timeout, *, schema=None):
    provider, model = spec.split(":", 1)
    headers = {"Content-Type": "application/json"}
    messages = [{"role": "user", "content": prompt}]
    if provider == "demo":
        return (prompt if model == "echo" else prompt.split()[-1]), None, None
    if provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        headers["Authorization"] = "Bearer " + os.environ[KEYS[provider]]
        body = dict(model=model, messages=messages, max_completion_tokens=limit)
    elif provider == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        headers.update({"x-api-key": os.environ[KEYS[provider]], "anthropic-version": "2023-06-01"})
        body = dict(model=model, messages=messages, max_tokens=limit)
    elif provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers["x-goog-api-key"] = os.environ[KEYS[provider]]
        body = dict(contents=[{"parts": [{"text": prompt}]}],
                    generationConfig={"maxOutputTokens": limit})
    else:
        url = "http://127.0.0.1:11434/api/chat"
        body = dict(model=model, messages=messages, stream=False, options={"num_predict": limit})
        if schema is not None:
            body["format"] = schema
            body["options"].update(temperature=0, num_thread=1)
    handlers = [NoRedirect()]
    if provider == "ollama":
        handlers.append(request.ProxyHandler({}))
    req = request.Request(url, json.dumps(body).encode(), headers)
    with request.build_opener(*handlers).open(req, timeout=timeout) as response:
        data = json.load(response)
    usage = data.get("usage") or {}
    if provider == "openai":
        return (data["choices"][0]["message"]["content"], usage.get("prompt_tokens"),
                usage.get("completion_tokens"))
    if provider == "anthropic":
        answer = "".join(b["text"] for b in data["content"] if b["type"] == "text")
        return answer, usage.get("input_tokens"), usage.get("output_tokens")
    if provider == "gemini":
        parts = data["candidates"][0]["content"]["parts"]
        usage = data.get("usageMetadata") or {}
        count = usage.get("candidatesTokenCount")
        if count is not None:
            count += usage.get("thoughtsTokenCount", 0)
        return ("".join(p.get("text", "") for p in parts if not p.get("thought")),
                usage.get("promptTokenCount"), count)
    return data["message"]["content"], data.get("prompt_eval_count"), data.get("eval_count")


def validate(args):
    if args.max_tokens < 1 or not 0 < args.timeout < math.inf:
        raise ValueError("Use positive max tokens and a finite positive timeout")
    if len(set(args.models)) != len(args.models):
        raise ValueError("Duplicate models")
    prices = json.loads(args.prices.read_text(encoding="utf8")) if args.prices else {}
    if not isinstance(prices, dict):
        raise ValueError("Expected a price mapping")
    for spec in args.models:
        provider, _, model = spec.partition(":")
        if provider not in (*KEYS, "ollama", "demo") or not re.fullmatch(r'[A-Za-z0-9][\w.:-]*', model):
            raise ValueError("Use provider:model for openai, anthropic, gemini, ollama or demo")
        if provider == "demo" and model not in ("echo", "last"):
            raise ValueError("Use demo:echo or demo:last")
        if provider in KEYS and not getattr(args, "dry_run", False) and not os.getenv(KEYS[provider], "").strip():
            raise ValueError("Set " + KEYS[provider])
        if spec in prices:
            rates = prices[spec]
            if not (isinstance(rates, list) and len(rates) == 2 and all(
                    type(v) in (int, float) and 0 <= v < math.inf for v in rates)):
                raise ValueError("Prices require [input, output] USD per million tokens")
    items = {}
    for i, line in enumerate(args.dataset.read_text(encoding="utf8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k].strip()
                for k in ("id", "prompt") + (("reference",) if "reference" in row else ())):
            raise ValueError(f"Expected string id, prompt and optional reference at line {i}")
        if row["id"] in items:
            raise ValueError(f"Duplicate ID at line {i}")
        items[row["id"]] = row
    if not items:
        raise ValueError("Empty dataset")
    validate_suite(items)
    return items, prices


def measure(spec, item, args, rates):
    start = time.perf_counter()
    result = dict(model=spec, id=item["id"], error=None, input_tokens=None,
                  output_tokens=None, usd=None, cosine=None, answer=None)
    try:
        answer, inp, out = generate(spec, item["prompt"], args.max_tokens, args.timeout)
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Missing text")
        for count in (inp, out):
            if count is not None and (type(count) is not int or count < 0):
                raise ValueError("Invalid usage")
        result.update(answer=answer, input_tokens=inp, output_tokens=out)
        if rates and inp is not None and out is not None:
            result["usd"] = (inp*rates[0] + out*rates[1])/1e6
    except error.HTTPError as exc:
        result["error"] = f"HTTP {exc.code}"
    except (HTTPException, OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        result["error"] = type(exc).__name__
    result["ms"] = (time.perf_counter()-start)*1000
    if result["answer"] and "reference" in item:
        result["cosine"] = lexical_cosine(item["reference"], result["answer"])
    return result


def summary(rows):
    ok = [r for r in rows if not r["error"]]
    times = sorted(r["ms"] for r in ok)
    scores = [r["cosine"] for r in ok if r["cosine"] is not None]

    def total(key):
        if ok and all(r[key] is not None for r in ok):
            return sum(r[key] for r in ok)
        return None

    tokens = total("output_tokens")
    return dict(success=len(ok), attempts=len(rows), scored=len(scores),
                cosine=mean(scores) if scores else None,
                median_ms=median(times) if times else None,
                p95_ms=times[math.ceil(.95*len(times))-1] if times else None,
                requests_s=1000*len(ok)/sum(r["ms"] for r in rows) if any(r["ms"] for r in rows) else None,
                tokens_s=1000*tokens/sum(times) if tokens is not None and sum(times) else None,
                input_tokens=total("input_tokens"), output_tokens=tokens, usd=total("usd"))


def run(args):
    items, prices = validate(args)
    models = args.models
    rows = {m: [] for m in models}
    with args.output.open("x", encoding="utf8") as stream:
        for i, item in enumerate(items.values()):
            offset = i % len(models)
            for m in models[offset:] + models[:offset]:
                rows[m].append(measure(m, item, args, prices.get(m)))
        report = build_report(items, rows, prices, args.max_tokens, args.timeout)
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report["summary"], indent=2))
    return int(any(s["success"] < s["attempts"] for s in report["summary"].values()))


def build_report(items, rows, prices, max_tokens, timeout):
    """Summarize aligned observations in prompt order."""
    models = list(rows)
    graded = "suite" in next(iter(items.values()))
    if graded:
        for records in rows.values():
            annotate(items, records)
        apply_scores(items, rows)
    comparisons = []
    for a, b in combinations(models, 2):
        for metric in (("correct", "cosine", "ms") if graded else ("cosine", "ms")):
            diffs = [y[metric]-x[metric] for x, y in zip(rows[a], rows[b])
                     if (metric == "correct" or (not x["error"] and not y["error"]))
                     and None not in (x[metric], y[metric])]
            stats = bootstrap_mean_ci(diffs, resamples=2000) if diffs else None
            comparisons.append(dict(base=a, model=b, metric=metric, n=len(diffs), stats=stats))
    report = dict(format="benchmark-v1", max_tokens=max_tokens, timeout=timeout,
                  prices={m: prices[m] for m in models if m in prices},
                  summary={m: summary(rows[m]) for m in models},
                  comparisons=comparisons, results=rows)
    if graded:
        report["suite"] = next(iter(items.values()))["suite"]
        for m in models:
            report["summary"][m]["grades"] = breakdown(rows[m])
            report["summary"][m]["dimensions"] = summarize(rows[m])
    return report
