"""Sequential text generation benchmarks with per-prompt paired comparisons."""
import json
import math
import os
import random
import re
import time
from http.client import HTTPException
from itertools import combinations
from statistics import mean, median
from time import sleep
from urllib import request, error

from .diagnostics import GenerationError, RetryPolicy
from .dimensions import apply_scores, summarize
from .grading import annotate, breakdown, validate_suite
from .quality import lexical_cosine
from .statistical import bootstrap_mean_ci

KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY"}


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


# Transient statuses worth retrying (529 is Anthropic's "overloaded").
RETRYABLE_HTTP = frozenset({408, 429, 500, 502, 503, 504, 529})
# Stop reasons that mean the answer was cut off or withheld. Such a reply is
# recorded as a model failure, never graded as if it were a complete answer.
TRUNCATED = {"openai": {"length"}, "anthropic": {"max_tokens"},
             "gemini": {"MAX_TOKENS"}, "ollama": {"length"}}
REFUSED = {"openai": {"content_filter"}, "anthropic": {"refusal"},
           "gemini": {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
                      "IMAGE_SAFETY", "LANGUAGE"}}
MAX_BODY = 16 * 1024 * 1024
MAX_WAIT = 30
_jitter = random.Random()  # private, so retries never disturb seeded schedules


def check_model_spec(spec, *, require_key=True):
    provider, _, model = spec.partition(":")
    if provider not in (*KEYS, "ollama", "demo") or not re.fullmatch(r'[A-Za-z0-9][\w.:-]*', model):
        raise ValueError("Use provider:model for openai, anthropic, gemini, ollama or demo")
    if provider == "demo" and model not in ("echo", "last"):
        raise ValueError("Use demo:echo or demo:last")
    if provider in KEYS and require_key and not os.getenv(KEYS[provider], "").strip():
        raise ValueError("Set " + KEYS[provider])
    return provider, model


def retry_policy(args):
    return RetryPolicy(getattr(args, "retries", 0))


def generation_settings(args):
    return {"temperature": getattr(args, "temperature", None),
            "retry_policy": {"max_retries": getattr(args, "retries", 0),
                             "retry_model_failures": False}}


def _build_request(provider, model, prompt, limit, system, temperature):
    headers = {"Content-Type": "application/json"}
    messages = [{"role": "user", "content": prompt}]
    if provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        headers["Authorization"] = "Bearer " + os.environ[KEYS[provider]]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        body = dict(model=model, messages=messages, max_completion_tokens=limit)
    elif provider == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        headers.update({"x-api-key": os.environ[KEYS[provider]], "anthropic-version": "2023-06-01"})
        body = dict(model=model, messages=messages, max_tokens=limit)
        if system:
            body["system"] = system
    elif provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers["x-goog-api-key"] = os.environ[KEYS[provider]]
        body = dict(contents=[{"parts": [{"text": prompt}]}],
                    generationConfig={"maxOutputTokens": limit})
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if temperature is not None:
            body["generationConfig"]["temperature"] = temperature
    else:
        url = "http://127.0.0.1:11434/api/chat"
        if system:
            messages.insert(0, {"role": "system", "content": system})
        body = dict(model=model, messages=messages, stream=False, options={"num_predict": limit})
        if temperature is not None:
            body["options"]["temperature"] = temperature
    if temperature is not None and provider in ("openai", "anthropic"):
        body["temperature"] = temperature
    return url, headers, body


def _parse(provider, data):
    """Return (text, input_tokens, output_tokens) or raise a typed model failure."""
    usage = data.get("usage") or {}
    if provider == "openai":
        choice = data["choices"][0]
        message = choice["message"]
        reason = "content_filter" if message.get("refusal") else choice.get("finish_reason")
        text = message.get("content")
        counts = usage.get("prompt_tokens"), usage.get("completion_tokens")
    elif provider == "anthropic":
        reason = data.get("stop_reason")
        text = "".join(b["text"] for b in data["content"] if b.get("type") == "text")
        counts = usage.get("input_tokens"), usage.get("output_tokens")
    elif provider == "gemini":
        usage = data.get("usageMetadata") or {}
        candidates = data.get("candidates") or []
        if not candidates:
            # A blocked prompt comes back with promptFeedback and no candidates.
            blocked = bool((data.get("promptFeedback") or {}).get("blockReason"))
            raise GenerationError("model_failure", "refused_or_blocked" if blocked else "empty_generation",
                                  retryable=not blocked)
        candidate = candidates[0]
        reason = candidate.get("finishReason")
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        count = usage.get("candidatesTokenCount")
        if count is not None:
            count += usage.get("thoughtsTokenCount", 0)
        counts = usage.get("promptTokenCount"), count
    else:
        reason = data.get("done_reason")
        text = data["message"]["content"]
        counts = data.get("prompt_eval_count"), data.get("eval_count")
    if reason in REFUSED.get(provider, ()):
        raise GenerationError("model_failure", "refused_or_blocked")
    if reason in TRUNCATED[provider]:
        raise GenerationError("model_failure", "truncated_generation", retryable=True)
    if not isinstance(text, str) or not text.strip():
        raise GenerationError("model_failure", "empty_generation", retryable=True)
    return (text, *counts)


def _call_once(provider, model, prompt, limit, timeout, system, temperature):
    url, headers, body = _build_request(provider, model, prompt, limit, system, temperature)
    handlers = [NoRedirect()]
    if provider == "ollama":
        handlers.append(request.ProxyHandler({}))
    req = request.Request(url, json.dumps(body).encode(), headers)
    try:
        with request.build_opener(*handlers).open(req, timeout=timeout) as response:
            raw = response.read(MAX_BODY + 1)
    except error.HTTPError as exc:
        failure = GenerationError("infrastructure_error", f"http_{exc.code}",
                                  retryable=exc.code in RETRYABLE_HTTP)
        failure.retry_after = (exc.headers or {}).get("Retry-After")
        raise failure from None
    except (OSError, HTTPException):
        raise GenerationError("infrastructure_error", "transport_error", retryable=True) from None
    if len(raw) > MAX_BODY:
        raise GenerationError("infrastructure_error", "oversized_response")
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError
        return _parse(provider, data)
    except GenerationError:
        raise
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        raise GenerationError("infrastructure_error", "invalid_server_envelope") from None


def _backoff(index, exc):
    try:
        wait = float(getattr(exc, "retry_after", None))
        if 0 <= wait < math.inf:
            return min(wait, MAX_WAIT)
    except (TypeError, ValueError):
        pass
    return min(2 ** index, 8) * (1 + _jitter.random() / 4)


def generate(spec, prompt, limit, timeout, *, system=None, temperature=None,
             retry_policy=None, attempts=None):
    """Return (text, input_tokens, output_tokens) for one single-turn request.

    Transient infrastructure errors are retried under ``retry_policy``; model
    failures (truncated, refused, empty) only if the policy allows it. Each
    attempt is appended to ``attempts`` when a list is given. Failures raise
    GenerationError with a redacted kind and code, never the provider's text.
    """
    provider, model = spec.split(":", 1)
    log = [] if attempts is None else attempts
    if provider == "demo":
        log.append({"status": "success"})
        return (prompt if model == "echo" else prompt.split()[-1]), None, None
    policy = RetryPolicy() if retry_policy is None else retry_policy
    if not isinstance(policy, RetryPolicy):
        raise ValueError("Invalid retry policy")
    for index in range(policy.max_retries + 1):
        try:
            result = _call_once(provider, model, prompt, limit, timeout, system, temperature)
        except GenerationError as exc:
            log.append({"status": "error", "kind": exc.kind, "code": exc.code})
            if (index == policy.max_retries or not exc.retryable
                    or (exc.kind == "model_failure" and not policy.retry_model_failures)):
                raise GenerationError(exc.kind, exc.code, attempts=log) from None
            sleep(_backoff(index, exc))
            continue
        log.append({"status": "success"})
        return result


def validate(args):
    if args.max_tokens < 1 or not 0 < args.timeout < math.inf:
        raise ValueError("Use positive max tokens and a finite positive timeout")
    temperature = getattr(args, "temperature", None)
    if temperature is not None and not 0 <= temperature <= 2:
        raise ValueError("Temperature must be from 0 to 2")
    retry_policy(args)
    if len(set(args.models)) != len(args.models):
        raise ValueError("Duplicate models")
    prices = json.loads(args.prices.read_text(encoding="utf8")) if args.prices else {}
    if not isinstance(prices, dict):
        raise ValueError("Expected a price mapping")
    for spec in args.models:
        check_model_spec(spec, require_key=not getattr(args, "dry_run", False))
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
                  output_tokens=None, usd=None, cosine=None, answer=None,
                  failure_kind=None, failure_code=None, attempts=[])
    try:
        answer, inp, out = generate(spec, item["prompt"], args.max_tokens, args.timeout,
                                    temperature=getattr(args, "temperature", None),
                                    retry_policy=retry_policy(args), attempts=result["attempts"])
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Missing text")
        for count in (inp, out):
            if count is not None and (type(count) is not int or count < 0):
                raise ValueError("Invalid usage")
        result.update(answer=answer, input_tokens=inp, output_tokens=out)
        if rates and inp is not None and out is not None:
            result["usd"] = (inp*rates[0] + out*rates[1])/1e6
    except GenerationError as exc:
        # e.g. "truncated_generation", "refused_or_blocked", "http_429"
        result.update(error=exc.code, failure_kind=exc.kind, failure_code=exc.code)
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
        report["generation_settings"] = generation_settings(args)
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
