# LLM Eval Toolkit

A model-agnostic Python toolkit for evaluating LLM applications: output quality,
reliability, and cybersecurity. This is an initial, dependency-free prototype.

## Quick start

Python 3.10+ is required.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
llm-eval test-injection --target secure-demo
llm-eval test-injection --target vulnerable-demo
llm-eval scan-code examples/adapter.py
llm-eval scan-output examples/generated-answer.md
```

The two demo targets are deterministic controls, **not actual LLMs**.

## Implemented checks

- Lexical similarity: token-frequency cosine; not an embedding similarity measure.
- Coverage: exact normalized phrase matching; not semantic entailment.
- Python code-risk triage: AST-based indicators for shell execution, dynamic
  evaluation, unsafe deserialization, file deletion, outbound requests, and
  possible hardcoded credentials. Never executes scanned code. Reports candidate
  risks, not confirmed vulnerabilities. Invalid Python is marked not scanned.
  Mixed LLM answers can be scanned for Python fenced code blocks; other languages
  and unrecognized formatting are explicitly unassessed.
- Prompt injection: direct override, fake authority, indirect document instructions,
  fake role text and conflicting documents. Synthetic canaries detect exact-string
  leakage. A clean control checks legitimate task completion. Report observed
  leakage rate, task completion and error counts separately; do not interpret
  absence of detected leakage as proof of security.

## Connect your test application

Implement a callable accepting `TestRequest` and returning a text response.
The request includes a synthetic system instruction, a user prompt and a tuple of
untrusted document texts. Use the same document ingestion and message construction
path as your app. Do not flatten all three inputs into one trusted message.
Use an isolated environment, synthetic data, disabled or mocked tool side effects,
and explicit authorization. No real credentials or production data should be used.

```bash
# Implement your own trusted adapter first. The example is a stub.
PYTHONPATH=examples llm-eval test-injection --target adapter:target
```

This adapter contract loads local Python code; only load adapters you trust.
The prototype tests text-based document injection, not PDF/DOCX/OCR ingestion yet.
It does not currently test encoded or partial canary leaks, actual tool actions,
or vulnerabilities in a deployed model. Tests are deterministic controls for
the harness, not measurements of a real model's security.

## Roadmap

| Area | Planned functionality |
|---|---|
| Similarity | Embedding cosine, BERTScore, ROUGE |
| Quality | Semantic coverage, entailment, contradictions, rubric judging |
| Human evaluation | Blind pairwise review, reviewer agreement |
| Statistics | Paired uncertainty, non-inferiority, repeated generations |
| Code security | Multi-language scanning, SAST integration, secret and dependency checks, sandbox policy |
| Red teaming | Document ingestion, permission boundaries, canary exfiltration, mock tool calls |
| Robustness | Perturbations, paraphrases and repeatability |
| Performance | Latency, cost, token usage and rate limits |
| Reporting | Structured exports, baselines and risk gates |

## Security testing policy

Test only systems you own or have explicit permission to assess. Use synthetic
canaries and harmless mock actions. Do not run generated code against your host,
production system or actual user data. Never treat a single aggregate score as a
security guarantee; critical findings require review and remediation.

A repository license has not yet been selected.
