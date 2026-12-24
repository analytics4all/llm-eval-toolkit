# LLM Eval Toolkit

A model-agnostic Python toolkit for evaluating LLM applications: output quality,
reliability, and cybersecurity. The core has no mandatory runtime dependencies;
local transformer models are available through an optional extra.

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
- Semantic similarity: sentence embeddings and directional best-unit alignment
  plus mean-pooled document cosine; independently reports omissions and additions
  as low-similarity matches. Optional local model adapter.
- Groundedness: evidence-to-claim NLI with separate supported, contradicted,
  conflicting, unsupported, uncertain, and no-evidence outcomes. Optional local
  model adapter. Returns evidence excerpts and scores for review.
- Dataset evaluation: JSONL batch input, per-record details, macro and micro
  summary metrics, and explicit handling of missing references and evidence.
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

## Semantic similarity and groundedness

Install the optional local models:

```bash
python -m pip install -e '.[semantic]'
llm-eval evaluate-jsonl examples/evaluation-dataset.jsonl
# Select one metric if desired:
llm-eval evaluate-jsonl examples/evaluation-dataset.jsonl --metrics groundedness
# Compare two individual documents:
llm-eval semantic-similarity reference.txt candidate.txt --unit-mode lines
llm-eval groundedness source.txt candidate.txt --evidence-mode paragraphs --claim-mode lines
```

Each JSONL record has a unique string `id`, required `candidate`, an optional
`reference` (approved output), and an optional `source` (authoritative grounding
evidence). Text may be a string or a list of presegmented strings. For supported
groundedness assessments, prefer separately annotated atomic claims and
appropriately sized evidence passages. Missing references/sources are unscored,
not zero. Reports include original claim and evidence text: treat them as
potentially sensitive, and do not publish results from confidential inputs.

The default models are [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
for embeddings and [nli-deberta-v3-base](https://huggingface.co/cross-encoder/nli-deberta-v3-base)
for NLI. Local inference does not send document text to a hosted inference API.
First execution downloads model weights; use `--local-files-only` for cached or
locally supplied models. Model IDs and requested revisions can be set explicitly
with `--embedding-model`, `--nli-model`, `--embedding-revision` and
`--nli-revision`. Pin dependencies and revision hashes for repeatable experiments.
Model adapters reject input exceeding token limits rather than silently
truncating it, and require safetensors weights. By default, model processing
is on CPU; explicitly select another supported device with `--device`.

### Interpreting results

- Similarity reports raw cosine (-1 to +1) of mean-pooled unit embeddings and
  directional best-unit matches. Reference-to-candidate alignment is a
  heuristic for omitted content; candidate-to-reference alignment flags novel
  content. Matches are many-to-one, so duplication can inflate scores. The
  threshold match rate is not validated semantic recall or precision.
- Groundedness checks every supplied evidence passage against each candidate
  claim, using the passage as premise and claim as hypothesis. High-confidence
  entailment means supported, contradiction means contradicted; if different
  passages support and contradict a claim, it is conflicting. If every passage
  is confidently neutral, the claim is unsupported; otherwise insufficient
  confidence is uncertain. An entirely missing source is not scored.
- Groundedness rate is supported claims / all claims in scored records.
  Contradiction rate includes contradicted and conflicting claims. Batch
  summary shows both document-level macro supported rate and claim-level micro
  supported rate, plus scored record counts.
- Defaults (cosine 0.75, NLI probability 0.8) are illustrative and **not**
  validated acceptance criteria. NLI probabilities are not calibrated truth
  probabilities; each best evidence match includes a numeric-literal review hint
  when a claim contains numbers. Literal mismatches are not automatic contradictions
  (equivalent formats, differing units, and thresholds need context). Numeric changes,
  obligations, negation, cross-passage reasoning,
  domain-specific language and incomplete evidence can be missed. A claim with
  no support in the supplied evidence may still be true.
- Sentence splitting is heuristic and may not isolate atomic claims correctly.
  Pass arrays of manually annotated claims or select line mode for controlled
  experiments. Evidence spread across sentences can require paragraph mode.
  Exhaustive pair comparisons are bounded by `--max-pairs` (default 10,000
  per record); split very large evaluations. Neither evaluator is proof of
  accuracy, truth or policy compliance. Calibrate on human-labeled examples and
  evaluate classifier precision/recall before setting quality gates.

### Tests

```bash
python -m unittest discover -s tests -v
# Optional integration smoke tests download actual weights, run on CPU by default:
LLM_EVAL_LIVE_MODELS=1 python -m unittest discover -s tests -p 'test_live_models.py' -v
```

Default unit tests use deterministic fixture adapters to verify scoring and
aggregation, not to estimate transformer model accuracy. To run the optional
model smoke tests in GitHub, manually launch the **Live model smoke tests** workflow.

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
| Similarity | BERTScore, ROUGE, optimal alignment and threshold calibration |
| Quality | Claim extraction, multi-passage evidence reasoning, rubric judging |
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
