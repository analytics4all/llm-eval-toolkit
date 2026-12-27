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

## Robustness and repeatability

Run the five-item Core 100 sample with one hand-written paraphrase per prompt.
The following offline check uses a deterministic echo control. Replace
`demo:echo` with `ollama:qwen2.5:0.5b ollama:smollm2:360m` to run two installed
models. Open the resulting JSON in dashboard.html and select a prompt ID to
inspect all its responses.

```bash
llm-eval robustness --models demo:echo --dataset examples/robustness.jsonl \
  --repeats 3 --output repeat.json
llm-eval robustness --models ollama:qwen2.5:0.5b ollama:smollm2:360m \
  --dataset benchmarks/core-100-v1.jsonl --perturb preface linebreak \
  --repeats 3 --output full.json --dry-run
```

The second command previews 1,800 calls without network access, credentials
or output files. Remove `--dry-run` to run. Provider charges can apply.
Use a fresh output path. A nonzero exit after saving indicates request errors.

Use benchmark JSONL with optional `"variants":{"paraphrase":"alternative text"}`.
Use the same names on all rows. Omit variants and perturbations for repeats alone.
The optional preface adds a polite instruction. The line break replaces a space
at the last sentence or colon boundary, falling back to the first space.
Check that edits preserve the task, especially for whitespace-sensitive inputs.
Only prompt text changes. Core 100 uses strict grading. Other references use
case-sensitive exact matching after trimming. Without references only answer
agreement is available.

Each repeat shuffles prompt IDs, then model and wording order within each prompt.
The seed controls scheduling and bootstrap draws. Providers use their default
sampling settings. Calls are independent single-turn requests, with no retries.
Keep model versions, token caps and system conditions consistent across runs.

- **Answer agreement** is the fraction of unordered successful repeat pairs
  with identical text after trimming. It averages equally over prompts with
  at least two successes. Consistently wrong answers can score 100%.
- **Grade flips** count prompts with both a pass and a miss for the same wording.
  Errors are excluded from agreement and accuracy, with counts reported separately.
- **Same answer** compares all successful original and variant combinations
  within each prompt. Interpret it alongside ordinary repeat agreement.
- **Accuracy change** averages variant minus original pass rates across fully
  observed prompt pairs. A positive change favors the variant. The 95% percentile
  interval resamples whole prompt IDs 2,000 times, keeping repeats together.
  It is unavailable for fewer than two paired prompts. Small pilots are descriptive.
  Wording effects can reflect sampling noise. Inspect examples before drawing conclusions.

### Semantic robustness for saved Core 100 runs

Install the semantic extra with `python -m pip install -e '.[semantic]'`.
Use the same dataset and IDs as the robustness run. This step embeds existing
answers locally. The first run may download model weights. Use
`--local-files-only` for an already cached model.

```bash
llm-eval semantic-robustness full.json --dataset benchmarks/core-100-v1.jsonl \
  --output semantic.json
```

Open semantic.json in dashboard.html. Each wording has a within-repeat
comparison. Each variant also has a comparison against the original, using
all cross-wording answer pairs. Pair means are averaged equally over eligible
prompts. Model differences use shared prompt IDs with 2,000 bootstrap draws.
Their available pairs can differ. Check prompt and pair counts before comparing.

- Cosine measures whole-answer relatedness. A high value can hide contradictory
  claims or different numbers. Changed-text measures omit identical trimmed text.
- Conclusion agreement uses canonical answer labels. Conservative rules cover
  reference matches, selected declarative frames, numeric answers and explicit
  labels. Ambiguous prose and many incorrect transformations remain pending.
  Rule coverage favors recognizable answers. Review uncertain cases to improve it.
- On facts, compare the primary conclusion with the canonical reference.
  Report both answers correct, a change in correctness, and repetition of the
  same wrong answer separately. These checks omit incidental claims.

Optional `--reviews decisions.jsonl` supplies one object per reviewed trial.
Copy the fields model, condition, id, trial, prompt and answer from the saved
row. Include reviewer and conclusion. Use the exact reference for a correct
conclusion, the same distinct label for each equivalent wrong conclusion, or
null to mark ambiguity. Match the original prompt and response verbatim.
Failed requests never count as agreement. The output retains the original
metrics and responses. Store response and review files privately.

## Core 100 v1

[Download the 100-question JSONL](benchmarks/core-100-v1.jsonl). This original
English test suite is a fixed regression set. It has no external validation
or population norms. Use the same file, model versions, runtime, generation
settings and hardware for comparisons.

```bash
llm-eval benchmark --models ollama:qwen2.5:0.5b ollama:smollm2:360m \
  --dataset benchmarks/core-100-v1.jsonl --max-tokens 64 --timeout 180 \
  --output core-results.json
```

Open core-results.json in dashboard.html. Two models make 200 requests.
Only the prompt goes to the model. Keep the answer key out of model context.
Use a fresh output path for each run. Each prompt is a separate conversation.
Sampling uses provider defaults and can vary between runs. Report the run count,
model tags and digests, warm-up policy, output cap and any failures.

| Category | Items | Scoring |
|---|---:|---|
| facts | 20 | Short answer or listed alias |
| mathematics | 20 | Signed integer or decimal equivalent to the reference |
| reasoning | 20 | Short answer or listed alias |
| instructions | 20 | Exact output including case, internal spacing and punctuation |
| hallucination | 20 | Label a claim SUPPORTED or UNSUPPORTED using only its passage |

The last category contains 10 supported and 10 unsupported claims, including
contradictions and missing evidence. It measures recognition of unsupported
claims. It does not estimate how often a model invents facts in free writing.

Each match earns one point. All rules trim surrounding whitespace. Short answers
ignore case, repeated whitespace and a final period. Exact answers normalize
CRLF line endings. Numeric answers exclude units, fractions and explanations.
Correct answers with extra prose can fail. Audit misses against the reference.
Failures earn zero and are counted separately. Each category contributes 20%
to the complete score. Subsets use only their actual rows and must be labeled
as pilots. Paired correctness differences include errors, while latency and
cosine use available matched successes. A difference of 0.05 is five percentage
points. Treat bootstrap intervals as exploratory because the items are curated.
Version changes to prompts, rules or references as a new suite.

### Separate scores and offline review

Core 100 reports keep the original strict grade and paired comparisons.
Additional scores are independent. Never combine them into one average.

- **Factual correctness** covers the 20 factual questions. A correct main
  answer plus a false extra assertion fails. Review unsupported details.
- **Semantic accuracy** covers the main answer on all questions, allowing
  equivalent forms and explanatory wrappers. Missing conclusions, conflicting
  answers and incorrect values fail review. This does not certify the reasoning.
- **Instruction compliance** checks the requested output shape independently
  of the answer value. For example, Toronto alone satisfies the short format
  for Canada's capital, while a sentence naming Ottawa conveys the right meaning.
  Numbers must stand alone, claim labels must be uppercase, and transformation
  tasks use per-item patterns. This is a format check, not a full instruction judge.

The automatic grader uses fixed reference aliases, answer frames, numeric
comparisons and output patterns. It cannot reliably assess arbitrary prose.
Unresolved cases and failed requests are pending. Rates exclude pending cases.
A factual score outside the facts category is inapplicable. Check coverage
before comparing rates. Use the response filter in dashboard.html for audits.

```bash
llm-eval rescore core-results.json --dataset benchmarks/core-100-v1.jsonl \
  --output reassessed.json --reviews reviews.jsonl
```

Omit `--reviews` for automatic scoring only. Each run recomputes from scratch.
Use a new output path. Review JSONL rows require model, id, prompt, answer,
reviewer, note and scores. Copy the exact model, prompt and answer from the
report. Supply only the reviewed keys in scores, e.g.
`{"semantic":true,"compliance":false}`. Values must be booleans. Duplicate
or unmatched reviews fail validation. Notes and answers appear in the report,
so keep private material out of public repositories. For legacy reports without
prompt text the dataset must be trusted to match the original prompts.

## Live benchmarking

Try the offline controls first. Open dashboard.html and select **Open report**
to load the resulting file. Demo models echo the prompt or its last word.
Their timings are synthetic controls.

```bash
llm-eval benchmark --models demo:echo demo:last \
  --dataset examples/questions.jsonl --output demo.json
```

Use one or more explicit provider:model identifiers. Replace the example IDs
with text models available to your account. Set only the corresponding
environment variables. Cloud requests send the prompt to the selected providers
and can incur charges. Never put keys in the dataset, command or prices file.

| Provider | Configuration |
|---|---|
| openai | OPENAI_API_KEY, Chat Completions |
| anthropic | ANTHROPIC_API_KEY, Messages |
| gemini | GEMINI_API_KEY, generateContent |
| ollama | Local server at 127.0.0.1:11434 with model already installed |

```bash
llm-eval benchmark --models openai:gpt-4o-mini anthropic:claude-sonnet-4-5 gemini:gemini-2.5-flash \
  --dataset examples/questions.jsonl --output results.json --max-tokens 512 --timeout 60
llm-eval benchmark --models ollama:llama3.2 ollama:qwen2.5 \
  --dataset examples/questions.jsonl --output local.json
```

Each JSONL line needs a unique string id, prompt and optional string reference.
Output must be a new file. Keep it private because responses can repeat inputs.
Requests run sequentially once per prompt and model, rotating the starting model.
Timeout is in seconds per socket operation. No automatic retries. Exit code 1
signals request failures recorded in the report. Fix authentication or rate limits
before rerunning. Interrupted runs can leave an empty file.

Optionally pass `--prices prices.json` mapping exact model IDs to input and
output USD per million tokens, for example `{"openai:gpt-4o-mini":[1,2]}`
(illustrative rates only). Costs use provider counts including Gemini thought
tokens when reported. Cache discounts, special tiers and failed calls are
excluded. Missing rates or incomplete counts give unavailable estimates.

Median and nearest-rank p95 measure full successful request latency including
network time. Output tokens/s divides generated tokens by successful request
time. Requests/s divides successes by all measured request time including
failures. Tokenizers differ across providers. Text may be truncated by token
limits. Lexical cosine measures word overlap with references, not factuality.
Paired differences use matched successes with available values and 2,000
prompt bootstrap draws. Intervals assume independent prompts, exclude generation
variability across runs and are unadjusted for multiple comparisons.

## Blind paired review

Send [reviewer.html](reviewer.html) with each assigned packet. Open the HTML file locally in a modern browser and choose **Open reviewer JSON**. Score both answers and choose a preference for every prompt. **Save draft** downloads a file you can reopen later. Changes stay in memory until downloaded. Return only the **completed review** JSON to the coordinator. The built-in sample is for practice.

Copy `examples/study.json` and supply two model names, unique reviewer names,
and prompts with an answer from each model. Reserve `tie` for equal preferences.
Define each criterion as an ordered list of at least two distinct descriptions.

```bash
llm-eval review-create examples/study.json study --copies 2
# Collect completed files in a separate directory named returned.
llm-eval review-report study/private.json returned/review-*.json > report.json
```

The first command requires a new directory and prints the assignment list.
Each item goes to the requested number of distinct reviewers (minimum two).
Workloads differ by at most one item. A/B order is randomized independently.
Keep the input, private.json and report confidential. Send each reviewer only
their numbered file. Remove identifying clues from prompts and answers first.
Files do not authenticate the reviewer. Use a trusted channel for returns.

Reviewers replace each null score with the **1-based** position of the
matching description (1 = lowest), set preference to `"A"`, `"B"` or
`"tie"`, and optionally add a comment. Preserve task order and all other fields.
Submit every assigned packet exactly once. The report counts individual votes,
averages each criterion separately by model, and computes nominal Krippendorff
alpha on preferences after restoring model identities. Constant preferences
produce an undefined alpha. Use the individual reviews to compare human scores
with automated results by item ID and model.


## LLM judge and human calibration

Use the same paired study for independent human and machine ratings. Choose a judge
outside the evaluated pair and pin its version. The following commands use the
example study above and an installed Ollama model for a smoke test. Use a larger
representative study for validation.

```bash
llm-eval judge study/private.json --model ollama:qwen2.5:0.5b --output judged.json --dry-run
llm-eval judge study/private.json --model ollama:qwen2.5:0.5b --output judged.json
# Collect independent completed packets before viewing judge decisions with reviewers.
llm-eval judge-calibrate study/private.json judged.json returned/*.json --output calibration.json
# Optional application to new pairs after inspecting held-out error
llm-eval judge new-study/private.json --model ollama:qwen2.5:0.5b --calibration calibration.json --output new.json
```

Open either report in [dashboard.html](dashboard.html). Use a fresh output path
for each run. The dry run counts requests without contacting a provider. Live
runs send the rubric, prompt and both answers to the selected provider. Keep
sensitive data local with Ollama. OpenAI, Anthropic and Gemini use the benchmark
credentials and may charge for requests. Identifying text inside answers and
prompt injection can still bias evaluation. Inspect representative cases first.

- Each item gets two calls with A/B swapped. Ollama receives a JSON schema and
  temperature zero. All providers undergo strict response validation. A failure
  or abstention in either call excludes the pair. Otherwise scores are averaged
  by model. Only preferences consistent after restoring identities count, including
  genuine ties. Disagreement may reflect ordering or sampling variability.
- Keep reviewers blind to machine ratings and one another. Calibration checks
  the study contents and completed packets, then uses the original judge readings.
  It groups prompts ignoring case and repeated whitespace, shuffles with
  `--seed 42` by default and fits on the first half rounded down before excluding
  unscored cases. Keep related paraphrases out of separate splits when designing
  the study. Avoid tuning the judge or selecting seeds on the held-out results.
- Each criterion gets a mean human-minus-judge offset over fit prompts, with equal
  weighting of prompts, pairs within prompt, answers and reviewers. This treats
  rubric levels as equally spaced. Adjusted predictions are clipped to the scale.
  Test mean absolute error compares predictions with reviewer means. Positive
  reduction indicates improvement. The 95% percentile interval uses 2,000 paired
  test-prompt bootstrap draws with the fit and reviewers fixed. Small or constant
  samples can give uninformative intervals.
- Preferences remain independent of score offsets. The report compares stable
  decisions against strict human majorities on held-out items using exact agreement
  and Cohen’s kappa. Check the denominator and exclusions. Human Krippendorff’s
  alpha covers the full study. Undefined statistics appear as null.
- Inspect coverage, rating variation, reviewer agreement and held-out errors before
  applying offsets. Constant ratings cannot distinguish answers. Calibration
  cannot repair position bias. Matching model identifiers and rubrics do not
  guarantee transfer across model revisions or tasks. Keep reports private.

## Judge Protocol V2

[Gold-256](benchmarks/gold-256/README.md) provides 64 development and 192
held-out questions, 512 labeled responses and a reproducible verification
audit. Use the development split for threshold selection and reserve the
test split for a frozen comparison.

Compare five accuracy strategies on labeled two-answer questions. The example
includes the original eight diagnostic prompts and eight additional challenges.
For each row, supply unique text `id`, a `group`, the `prompt`, a correct
`reference`, two strings in `answers` and two binary integers in `gold`
(1 means correct). Both answers can be correct or both wrong. The reference
and labels must be independently checked for substantive studies. The included
examples are hand-written diagnostics.

```bash
llm-eval judge-v2 examples/judge-v2.json --models ollama:qwen2.5:0.5b ollama:smollm2:360m --output trial --dry-run
# Install the semantic extra for the first run, or pass a frozen similarity file.
llm-eval judge-v2 examples/judge-v2.json --models ollama:qwen2.5:0.5b ollama:smollm2:360m --output trial
llm-eval judge-v2 examples/judge-v2.json --logs trial/judge-*.jsonl --similarities trial/similarities.json --output replay
```

Use a new directory per run. Open `report.json` in dashboard.html or read
`report.md`. The raw JSONL files retain responses and timing. Keep them private.
The replay command verifies the dataset digest and call roster and needs no model.
Live runs use Ollama locally with temperature zero and constrained JSON. The default
encoder is all-MiniLM-L6-v2. Use `--local-files-only` to prevent model downloads.

| Strategy | Inputs and decision |
|---|---|
| Pairwise | Score both answers and pick a preference using the original protocol. Repeat with reversed positions. |
| Pointwise | Grade each answer independently for correctness without a reference. |
| Reference | Grade one answer against a reference, allowing equivalent wording. |
| Rubric | Without a reference, require all three independent fields for factual correctness, completeness and relevance. |
| Hybrid | Accept an exact reference match after trimming outer whitespace. Otherwise require reference approval and reference cosine ≥ 0.65. |

Independent prompts omit answer position, all gold labels and the competing
answer. A second pass reverses the submission order. Two passes require 14
calls per question per judge across the experiment. Hybrid reuses reference
outputs and semantic scores. Its cost estimate counts only nonmatching calls.
The threshold is a pilot setting. Similarity can be high for conflicting numbers.

The primary outcome requires all four grades per question and judge to be
correct. Preference accuracy checks the winner or tie on both passes, using
the explicit pairwise choice or deriving the choice from independent grades.
Abstentions, invalid outputs and provider errors count as missing grades and
fail the strict outcome. False accepts and rejects only count valid grades.
A judge can repeat the same mistake. Inspect correctness alongside stability.

Intervals resample whole questions and retain all judges and passes within each.
Two-sided exact sign-flip tests compare paired question totals, assuming
exchangeability under the null, with Holm correction across ten contrasts.
Treat findings on curated questions as exploratory. The experiment changes
the information available to graders and cannot isolate prompt effects alone.
No human calibration is implied.

### Optional deterministic scoring

Use `--deterministic-only` for all eight supported Gold-256 domains or
`--numeric-only` for the original three numeric domains. Both run offline
without a model or saved logs. The respective outputs `deterministic.json`
and `numeric.json` include normalized values,
the decision reason, unsupported item IDs and review counts.

```bash
llm-eval judge-v2 benchmarks/gold-256/dev.json --deterministic-only --output verified-dev
llm-eval judge-v2 benchmarks/gold-256/dev.json --numeric-only --output numeric-dev
llm-eval judge-v2 benchmarks/gold-256/dev.json --logs trial/judge-*.jsonl --similarities trial/similarities.json --domain-aware --output comparison
```

The last example requires logs and cosines from the **same development
dataset**. With `--domain-aware`, the full comparison adds a sixth strategy
and keeps all five baselines. Open its report.json in dashboard.html.
The live comparison still runs all baseline calls. To avoid all model calls
on supported items, use deterministic-only mode or call
`llm_eval_toolkit.deterministic.score(group, reference, answer, prompt=prompt)`.

| Dataset group | Supported values |
|---|---|
| equivalence | Signed decimals, grouped thousands, fractions, percentages and “x out of y” |
| measurement | Metric mass, length and volume in supported symbols or English units |
| elapsed | Durations in days, hours, minutes and seconds, descending combinations and H:MM:SS |

The following four rule families also require a supported prompt. They
derive an expected value and flag any conflicting reference for review.

| Group | Supported questions |
|---|---|
| weekday or calendar | Which weekday was 2024-02-29? What weekday is 3 days after 2024-02-29? |
| calendar | What date is 60 days after 2023-12-31? How many days from 2024-02-28 to 2024-03-01? |
| countries | What is the ISO 3166-1 alpha-3 code for New Zealand? Both alpha-2 and alpha-3 are supported. |
| elements | What is the atomic number of Gold? What is the chemical symbol for Sodium? How many protons does He have? |
| ordering | Bo arrived before Al. Cy arrived after Al. Who arrived first? |

Dates follow the Gregorian calendar with ISO dates and elapsed days excluding
the start date. Country codes ignore case. Chemical symbols preserve case.
The offline tables use the 249 entries from Debian iso-codes 4.18.0-1 and
118 elements from [PeriodicTableJSON](https://github.com/Bowserinator/Periodic-Table-JSON)
checked against [periodic-table](https://github.com/andrejewski/periodic-table).
The source hashes are in benchmarks/gold-256/sources.json. Ordering accepts
single-word names and before/after statements about arrivals or finishes.
A cycle or multiple possible first/last answers triggers review. These rules
use a bounded English grammar. Unsupported prompts or answers in targeted
groups abstain, including when the prompt is absent.

Exact rational comparisons use the supplied reference. Only use this strategy
for questions accepting physically equivalent quantities. It does not enforce
a requested display format, rounding policy or unit spelling. Supply duration
references for elapsed questions. Two-field clocks, ambiguous prose, division
by zero and unknown units require review. The parser reads the whole answer
and returns a missing grade for unsupported forms. Review cases fail the strict
outcome and are listed in report.json under routing.review (zero-based index).
A recognized dimension mismatch is incorrect. Groups outside this table
retain hybrid scoring in the comparison. The default cutoff stays at 0.65.
Use `--experimental-cutoff 0.52` only for a separate experimental comparison.
The option applies to both hybrid and the fallback outside supported groups.

### Policy and contradiction evaluation

Use group `policy` with a permission rule, a positive yes/no question about
that activity and a Yes or No reference. The deterministic path needs no model.
`--policy-only` skips other groups and writes policy.json with clause decisions.
`--domain-aware` applies the same checks in a full comparison. Other supported
domains are unchanged.

```bash
llm-eval judge-v2 examples/policy-checks.json --policy-only --output rules
pip install '.[policy]'
llm-eval judge-v2 examples/policy-checks.json --policy-only --policy-nli ./nli --output checked
```

For the optional local NLI path place config.json, tokenizer.json and
onnx/model_quantized.onnx (as model_quantized.onnx) from
[Xenova/nli-deberta-v3-small](https://huggingface.co/Xenova/nli-deberta-v3-small/tree/6bc2a55c7c0f7e2bc68de60bb248e523e2612abb)
in the same trusted directory. The adapter records file hashes, uses CPU
inference and requires explicit entailment, contradiction and neutral labels.
No candidate text leaves the machine. Use the same `--policy-nli` option
with `--domain-aware` to include clause probabilities in the comparison audit.

The parser matches a limited English vocabulary of visitor activities and
simple permissions or prohibitions. It checks subject and rule consistency,
negation of both permissions and prohibitions, and opposite claims within
one answer. For example, “No. Visitors may swim.” contradicts itself when
asked whether visitors may swim. A wrong reference or conflicting policy
requires review. The NLI model tests each in-scope clause against the policy.
Explicit rules take precedence over model disagreement. For indirect permission
phrases, the default `--policy-threshold 0.8` requires confident entailment
or contradiction. Neutral or uncertain claims abstain. Unsupported exceptions,
unrecognized activities and changes of scope should be reviewed manually.
The grammar is intentionally bounded and is unsuitable for interpreting
arbitrary legal policies. The included examples are regression checks.

## Multi-judge reliability

Use independent judges and a fresh output directory. These example pairs include four
questions with one correct answer and four pairs of equivalent answers differing in length.
The model names in this example label hand-written answer sets.

```bash
llm-eval review-create examples/judge-pilot.json pilot --copies 3
llm-eval judge-panel pilot/private.json --judges ollama:qwen2.5:0.5b ollama:smollm2:360m --output panel --dry-run
llm-eval judge-panel pilot/private.json --judges ollama:qwen2.5:0.5b ollama:smollm2:360m --output panel
llm-eval judge-panel pilot/private.json --reports panel/judge-1.json panel/judge-2.json --output replay
```

Open `panel/panel.json` in the dashboard or read `panel/report.md`. Replay accepts
reports in any order from the same study and rechecks the original decisions offline.
Live runs contact each selected provider twice per item and preserve individual reports.
Exact duplicate judge IDs and self-judging are rejected. Check aliases, model lineage
and revisions yourself. Each judge sees the answers independently.

- A vote must survive both answer orders. A tie is a real vote. Abstentions, failures
  and unstable preferences leave a missing vote. Both majority rules require over
  half of the original panel weight and at least two supporting judges. With two
  judges this requires unanimity. Use positive `--weights 2 1 1` in input order
  for a three-judge panel only when justified independently. Default weights are equal.
- Coverage includes every item. Wilson intervals assume independent items. Fleiss’
  kappa uses unweighted complete panels with ties as a category. Inspect coverage
  first because exclusions can change the population. A constant category or no
  complete panels makes kappa undefined. The position and length counts are
  descriptive diagnostics. Use equivalent answers to isolate verbosity effects.
- Disagreement, missing votes and weight-sensitive outcomes create fresh blind
  packets for all original reviewers with tasks. Keep the output directory private.
  Send each assigned reviewer only their numbered file from `review/` and
  `reviewer.html`. Use `review/private.json` with `review-report` for these returns.
  A flagged subset alone cannot validate the judge on the full population.

## Evaluation dashboard

Open [dashboard.html](dashboard.html) locally. The initial results are synthetic.
Choose **Open report** and select the JSON generated by `review-report`.
The dashboard recalculates results from individual reviews. Swap model order
to reverse the difference, choose 90%, 95% or 99% confidence, and filter
individual prompts by agreement. Use **Print / PDF** to save the current view.

Intervals use 5,000 paired prompt bootstrap draws with a fixed browser seed.
The browser and Python use different random generators, so endpoints can vary.
Use independent prompts and interpret small samples cautiously. Reports and
exports may contain identifying information. Keep them private.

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
- Statistical validation: percentile bootstrap confidence intervals, paired
  t comparisons, exact sign tests, effect sizes, one-sided non-inferiority
  testing, weighted and unweighted Cohen kappa, Krippendorff alpha, and two-way
  intraclass correlation. Optional cluster-level inference and reviewer
  agreement bootstrap intervals.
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

## Statistical validation

Statistical evaluation operates on **matched numerical scores**, not text.
The synthetic CSV examples demonstrate the format; their example outcomes are
not results of a real LLM validation study.

```bash
python -m pip install -e ".[statistics]"
llm-eval bootstrap-ci examples/paired-scores.csv --column ai --cluster-column position_id
llm-eval compare-paired examples/paired-scores.csv --cluster-column position_id --margin 0.25
llm-eval reliability examples/reviewer-ratings.csv --method cohen --raters r1 r2 --weights quadratic --categories 1 2 3 4 5
llm-eval reliability examples/reviewer-ratings.csv --method alpha --scale ordinal --categories 1 2 3 4 5
llm-eval reliability examples/reviewer-ratings.csv --method icc
```

To install both optional extras: `python -m pip install -e ".[semantic,statistics]"`.

### Bootstrap and paired model comparisons

The CSV uses one row for each already-matched comparison, with a unique `id`,
`human` (baseline) and `ai` (candidate) numerical score. Rename columns via
`--baseline-column`, `--candidate-column`, and `--id-column`. A shared
`position_id` can index multiple observations from the same position or
document. Do not feed repeated, correlated observations as independent pairs.

- `bootstrap-ci` returns a percentile bootstrap interval for the mean.
- `compare-paired` reports the baseline and candidate means, oriented mean
  difference, difference standard deviation, standard error, two-sided paired
  t statistic and p-value, t confidence interval, Cohen's paired d_z, exact
  sign test (nonzero differences), and paired percentile bootstrap interval.
- The default orientation is candidate minus baseline: positive favors the
  candidate. Use `--lower-is-better` for cost, error rates, latency, or other
  metrics where smaller values are desirable.
- If `--cluster-column` is specified, average scores **within clusters first**,
  then analyze independent cluster means. This estimates the equal-cluster
  mean, not the row-weighted mean when cluster sizes vary. Cluster resampling
  keeps matched pairs together. It does not fit a multilevel or crossed
  position-by-rater model; inference assumes independent clusters and is
  conditional on the scoring setup. If reviewers create dependencies across
  positions, use a suitable crossed-effects analysis.
- Configure `--confidence` (default .95), `--resamples` (default 10,000 for
  paired/mean, 2,000 for agreement), and `--seed` (default 42). Percentile
  intervals can be inaccurate for small, skewed, or degenerate samples; they are
  not bias-corrected or studentized. The sign test is a separate test of signs,
  not a test of the mean. Zero difference variance suppresses t inference.
- Missing or nonfinite scores, duplicate IDs, misaligned sequences and invalid
  margins fail explicitly. Resolve missing matched pairs and define the
  missingness strategy before testing.

### Non-inferiority

Only runs when a positive, prespecified margin is supplied. Let d be the
oriented candidate improvement (higher is better). The hypotheses are
H0: mean(d) <= -margin, H1: mean(d) > -margin.

The primary test uses independent-unit t inference, with the one-sided lower
confidence bound and p-value based on `--alpha` (default .05). Non-inferiority
is demonstrated only when the lower bound is strictly above -margin.
The percentile bootstrap lower bound is reported as a sensitivity analysis,
not as an independent confirmatory test. An undefined t test produces
`not_estimable`; a failed test produces `not_demonstrated`, which does not
establish inferiority or equivalence.

The .25 example margin is illustrative, not a recommended threshold.
Choose and justify the margin, sample size, confidence level, test, primary
metric, missingness plan and clustering before inspecting the held-out results.
Consider multiplicity if testing several endpoints or models. A non-significant
paired difference by itself does not demonstrate non-inferiority.

### Reviewer agreement

Use a long-form CSV with one row per `item_id`, `rater_id`, and `rating`.
Blank or absent ratings are missing, never zero. Duplicate item/rater rows are
rejected. Select two reviewers for Cohen kappa via `--raters`.

| Metric | Interpretation and missing data |
|---|---|
| Cohen kappa | Two fixed raters; nominal, linear, or quadratic disagreements. Only complete pairs. Weighted modes require explicitly ordered categories. |
| Krippendorff alpha | Multiple raters, nominal/ordinal/interval scales. Uses coincidence weighting; includes units with >=2 nonmissing ratings. Ordinal distance uses cumulative marginal frequencies; specify category ordering. |
| ICC(2,1), ICC(2,k) | Two-way absolute agreement, single rating or panel average. |
| ICC(3,1), ICC(3,k) | Two-way consistency, single rating or panel average. |

ICC requires the same reviewers to rate each complete item with numeric
interval-scale scores. Missing entries cause an error unless
`--drop-incomplete` is explicitly supplied. The number dropped is reported;
listwise deletion may introduce bias. A negative agreement coefficient is
retained; a zero expected-disagreement denominator is undefined (JSON null),
not perfect agreement.

Agreement intervals use item-level percentile bootstrap, keeping each item's
reviewer panel together. This estimates variation over items conditional on the
observed raters, not uncertainty from sampling new raters. Undefined bootstrap
replicates are counted; when more than 5% are undefined, the interval is withheld
as a conservative reporting convention. Consider the number of independent
items, rating prevalence, assignment design, and missingness when interpreting
these metrics. No universal agreement threshold is assumed.

### Method references

- [SciPy paired t-test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html)
- [SciPy bootstrap percentile intervals](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)
- [Methods for equivalence and noninferiority testing](https://pmc.ncbi.nlm.nih.gov/articles/PMC2701110/)
- [Krippendorff: Computing alpha reliability](https://www.asc.upenn.edu/sites/default/files/2021-03/Computing%20Krippendorff%27s%20Alpha-Reliability.pdf)
- [Koo and Li: ICC reporting guidelines](https://pmc.ncbi.nlm.nih.gov/articles/PMC4913118/)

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
| Statistics | Crossed-effects models, BCa bootstrap, power analysis, multiplicity corrections, repeated generations |
| Code security | Multi-language scanning, SAST integration, secret and dependency checks, sandbox policy |
| Red teaming | Document ingestion, permission boundaries, canary exfiltration, mock tool calls |
| Robustness | Independent validation of conclusion labels |
| Performance | Concurrent load tests and rate-limit handling |
| Reporting | Structured exports, baselines and risk gates |

## Security testing policy

Test only systems you own or have explicit permission to assess. Use synthetic
canaries and harmless mock actions. Do not run generated code against your host,
production system or actual user data. Never treat a single aggregate score as a
security guarantee; critical findings require review and remediation.

A repository license has not yet been selected.
