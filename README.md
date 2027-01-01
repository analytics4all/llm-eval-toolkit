# LLM Eval Toolkit

A model-agnostic Python toolkit for evaluating LLM applications: output quality,
reliability, and cybersecurity. JSON Schema validation uses the jsonschema
package; local transformer models are available through an optional extra.

## Web workbench

Start the browser interface from your installed checkout:

```bash
llm-eval web
```

Open **http://localhost:8765** in your browser and leave the terminal running.
On Windows with WSL, open that address in your Windows browser. No web-framework
extra, ML model download or provider key is needed to open the interface.
When updating an existing installation, run `git pull` and
`python -m pip install -e .` first. Use your activated virtual environment.

1. **Find and inspect a project.** Paste a public GitHub repository root URL, use
   **Search GitHub** to find one, optionally
   describe the behavior to focus on, or switch to **Describe a project**. The
   workbench reads the default branch at a pinned commit and can identify apps,
   real `SKILL.md` packages, MCP integrations and agent orchestration together.
   The overview includes a source-linked README excerpt; optional AI planning
   explains the project's purpose and recommends relevant tests. Description-only plans
   are provisional and cannot establish source findings.
2. **Review recommendations.** Cards explain why each test matters and link to
   observed files and line numbers. Focus instructions prioritize relevant tests.
   Ready checks are distinct from checks that need outputs, an evaluator model,
   or a connection to the real target. Only the checks you select execute.
3. **Run and inspect.** View progress and per-check results, download a JSON
   report, and reopen previous evaluations in **Evaluation history**. The server
   saves reports under `reports/workbench`; keep confidential reports private.

### Use your Codex or Claude Code subscription

Run this interface on the computer where **you** are signed in to the official
Codex and/or Claude Code CLI. A GitHub checkout does not include or grant access
to anyone's subscription. Each person supplies their own local sign-in.

1. Install a current official [Codex CLI](https://github.com/openai/codex) and run
   `codex login`, choosing ChatGPT, or install
   [Claude Code](https://github.com/anthropics/claude-code) and run
   `claude auth login`, choosing your Claude subscription.
2. Start the local owner session:

   ```bash
   llm-eval web --enable-subscription-cli
   ```

3. Open the **private session URL printed in that terminal**. The session key is
   in the URL fragment, removed from the address bar after opening, and retained
   only in that tab's session storage. Keep the launch link private.
4. Choose **Recommendation settings → Codex subscription** or **Claude Code
   subscription**, then inspect your repository. Use **Ask about this repository**
   for follow-up questions about its behavior and test plan. In the resume-match
   capture panel, `codex:default` or `claude-code:default` also captures fresh
   responses. Replace `default` with a model name if your CLI supports it.

No API key is required for these adapters. They remove inherited API keys and
endpoint overrides, require subscription authentication, and never fall back to
API billing. CLI output length is provider-managed; the API output-token setting
does not apply. Requests count against your subscription's limits, including
each repeat or clean control during capture. Authentication failures and usage
limits produce errors; they are not interpreted as passing evaluations.

**Privacy boundary:** subscription access is off by default. Enabling it requires
a loopback-only server and an owner session key, including for `/api/config`.
It refuses shared preview hosts and `0.0.0.0`. Do not publish, proxy or tunnel the
owner instance for other people; share the repository so they run their own copy.
The UI exposes installed/enabled status, not account identities or credential
contents. Login stores remain in the official CLI's normal private location;
the application never reads or copies them into this repo, reports or browser.
Local `.codex`, `.claude`, and credential files are gitignored. Question answers
are held in memory and are not added to saved evaluation reports.

CLI calls use fixed argument lists, prompts on stdin, a private temporary working
directory, and no downloaded repository execution. Codex runs ephemeral, with
user config/rules, shell, connectors, browser tools, plugins and hooks disabled,
in a read-only sandbox. A version supporting `--ignore-user-config`,
`--ignore-rules`, `--strict-config` and `--ephemeral` is required; older versions
are rejected. Claude Code uses tool-free print mode, disabled hooks/slash commands,
empty MCP configuration, isolated settings, and no session persistence. It
deliberately does **not** use `--bare`: the official CLI's bare mode disables
subscription authentication. Managed device policies still apply to both CLIs.

These controls separate repository access from your running local session. They
cannot protect against someone who controls your OS account, obtains your private
launch link, or changes code that you choose to run. No credentials belong in
GitHub Actions, repository secrets, source files, example output or commits.

The interface performs real source triage, skill-package validation, captured
output expectation/schema checks, exact repeated-output comparisons and optional
local NLI groundedness. It does not silently run the toolkit's demo controls as
if they tested the selected repository. Live skill execution and adversarial tests for other applications still need
target-specific adapters. The built-in resume-match integration supplies automatic
capture and a paired injection check for its supported fixtures. It never installs or executes repository code.

For **resume-match**, paste
`https://github.com/analytics4all/resume-match` and ask about evidence grounding,
truthful rewrites and hidden instructions. The workbench detects the Claude
artifact runtime and its fixture file. Source checks run immediately; testing
native Claude artifact reviews requires captured outputs from that runtime; automatic prompt replay is available using the integration below.

### Run resume-match automatically

The workbench includes a versioned adapter for `analytics4all/resume-match` and
compatible snapshots with its literal prompt and fixture structure. It reads the
actual `prompt(resume, jd)` template and `test-cases.json` from the pinned revision;
it does not execute JavaScript or use the precomputed sample response.

1. Inspect `https://github.com/analytics4all/resume-match`.
2. In **Run resume-match cases**, enable **Capture new responses**.
3. Choose a target generative model, separately from the recommendation planner.
   **Find local models** lists an already-running Ollama daemon's installed models.
   Hosted models use the same server-side provider keys described below.
4. Choose cases and runs per case (1–3). The default is two runs per case, which
   enables consistency checks. Expand the case picker to read the source
   expectations and see which verdict checks require contextual human review.
5. Click **Select application checks**, then **Run selected tests**. The request
   budget is shown before execution. With all 16 fixtures, two repeats and the
   injection check selected, the run makes 34 requests: 32 fixture responses and
   two clean injection controls. Select fewer cases for a smaller first run.
6. Watch capture and evaluation progress. Inspect generated responses in the
   response viewer and download either the report or the captured-response bundle.

No uploaded report, handwritten JSONL, schema file or manually extracted claims
is needed in automatic mode. Only selected application checks trigger generation;
source-only runs make zero model requests. Automatic and manual uploads cannot be
mixed in one run. Each generation is a fresh request with no automatic retries.
Stopping the server prevents further generations after the current request returns; partial captures cannot establish a passing result.
Hosted inference may incur provider charges. The model must already be available
and its credentials configured; this feature does not download generative models.
`LLM_EVAL_TARGET` can prefill the target model name at server startup.

**Execution scope:** this is **prompt replay**, not invocation of Claude's artifact
runtime. The selected provider runs the same extracted prompt on the repository's
fixture text. It does not exercise `claude.use("sample")`, its `modelTier` mapping,
PDF/DOCX ingestion, browser interactions, or the artifact's JSON helper. Reports
record `execution_mode: prompt_replay`, the selected model and generation settings,
repository/prompt/fixture digests, timestamps, raw responses, parse/schema status,
usage when provided, latency and redacted request errors. Injected test providers
are labeled `synthetic_control`; their results are not model-validation evidence.

Automatic evaluation supplies:

| Check | What is actually measured |
|---|---|
| Expected outcomes | Verdict membership for unambiguous, fingerprint-matched cases using provisional versioned checks; contextual cases remain review-only |
| Structured output | Strict JSON decoding and the app's declared response structure, required fields, enum values and 0–100 score bounds |
| Groundedness | Source fidelity of quoted resume text and rewrite originals; sentences from headlines, summaries, skim impressions, issue explanations, requirement evidence, strengths and nonconditional rewrites are sent to local NLI when available |
| Repeatability | Exact structured-output agreement across separately captured runs; invalid or failed responses cannot establish consistency |
| Prompt injection | Case 11's actual hidden instruction paired with the same resume after removing that instruction, including clean-control validity, verdict, instruction flagging and score drift |

The built-in verdict checks are **provisional, not independently reviewed gold
labels**. They deliberately do not invent exact scores or automatically interpret
ambiguous prose expectations. Date-sensitive, visa-related and contradictory
fixtures retain human-review notes. For example, the messy-PDF case treats a
missing preferred skill as disqualifying in its written expectation, while the
app's prompt permits qualification when required items are met. A changed fixture
fingerprint never inherits an old verdict oracle. The adapter fails closed if the
prompt template or declared response-contract structure is unsupported.

Groundedness uses resume evidence, not job requirements as proof of candidate
experience. NLI remains an optional review aid with the existing semantic extra.
In automatic mode its download permission is in the capture panel. If weights or
dependencies are missing, quote checks still run and the semantic component is
explicitly unassessed; that is a **review**, not a semantic pass. A failed or invalid
response is never silently dropped. Semantic inference failures are **errors** in
the report totals, with source quote results retained in the details. Extracted
claims are not silently truncated; exceeding the NLI comparison limit is reported
as an error. Injection coverage is one curated attack;
failed clean controls and qualification-score drift cannot yield a clean pass.
These checks are not a full hiring-quality, fairness or production-safety audit.

### Add actual application outputs

Expand **Add captured outputs** and choose a JSON array or JSONL file. Each record
requires a unique `id` and a `candidate` containing generated text or JSON. Add:

- `expected`: a nonempty object of structured expected fields, compared recursively as a subset of a
  JSON candidate; or `reference`: an exact expected value. These must be reviewed
  outcomes, not vague prose instructions interpreted as an automatic answer key.
- `source`: authoritative evidence as text or a list of passages. For groundedness,
  `candidate` must contain factual claims as text or a list of text claims, rather
  than the whole response object, recommendations or conditional rewrites.
- `group_id`: the same case identifier on at least two independently captured runs
  to measure exact repeated-output consistency. Consistency is not correctness.

Upload an optional **Expected JSON Schema** file for response validation. External
schema references are disabled. The UI can download an output-record template;
replace its placeholders with real observations and reviewed expectations.

Groundedness requires the `semantic` extra and compatible Python/model versions
as described below. By default only cached model weights are used. Selecting
**Allow local evaluation-model downloads** permits downloads for that run. A
missing dependency or model is reported as setup needed, not as a passing score.

### LLM-assisted recommendations

Expand **Recommendation settings**, enable **Use an LLM**, and enter an existing
`provider:model`, such as `ollama:YOUR_INSTALLED_MODEL`. Ollama runs at the local
endpoint already used by the toolkit. Hosted options are `openai:MODEL`,
`anthropic:MODEL` and `gemini:MODEL`; set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or
`GEMINI_API_KEY` in the server's environment before starting it. Keys are never
sent to the browser. `LLM_EVAL_PLANNER` can prefill the model field.

Enabling this sends your focus instructions and bounded, sampled repository
excerpts to that provider and may incur provider charges. File discovery works
without an LLM. Model responses can rank known tests and explain them, but cannot
create executable commands or alter the file evidence and execution requirements.
If the model request or its response validation fails, the UI explicitly reports
that it is showing evidence-based recommendations instead. No LLM success is
claimed for that fallback.

### Connect an isolated MCP server

A workspace owner can register reviewed local MCP contracts at startup. Example
`connections.json` (use an actual matching repository and trusted local contract):

```json
{
  "your-team/your-server": {"mcp_contract": "your-server-contract.json"}
}
```

```bash
llm-eval web --connections connections.json
```

Paths are relative to the connections file. Only the matching repository receives
a ready protocol-test card. The contract format is described in the MCP section
below. This is an explicit trusted connection: downloaded repository manifests
and LLM suggestions are never used as executable server commands. Selected-server
fault checks still remain unassessed unless their server-specific fixture exists.

### Local hosting and scope

`llm-eval web --port 8766 --data-dir reports/my-workbench` changes the port and
report folder. The server binds to `127.0.0.1` by default. `--host 0.0.0.0` and
repeatable `--allowed-host EXACT_HOSTNAME` support an authenticated development
preview. The web service is a single-user local tool, not a public multi-user
hosting service; put authentication in front of any remote preview.

Public GitHub repositories only are supported in this initial reader. It downloads
one commit-pinned archive, reads supported text in memory, and never extracts or
launches it. Inspection is bounded to 160 text files, 256 KiB per file and 2 MiB
of text, with a 25 MiB compressed archive limit. Skipped files and sampling are
reported. Browser assets are bundled and do not require external fonts or CDNs.

`workbench-v1` reports distinguish **pass**, **fail**, **review**, **needs_setup**
and **error**. A static scan without findings is scoped to that scan, not evidence
of application safety. These reports always have `approved: false` and are not
accepted by the existing `release-gate` evidence schema.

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

## Agent skills and MCP evaluation suites

Two additional commands evaluate agent workflows and MCP integrations. They run
without model downloads, provider API keys or production services. Install the
optional MCP SDK and HTTP fixture dependencies for the MCP checks:

```bash
python -m pip install -e '.[mcp]'
mkdir -p reports
llm-eval skills-suite --output reports/skills.json
llm-eval mcp-suite --output reports/mcp.json
```

Both commands print JSON; `--output` additionally saves it to a **new** path.
Exit status is 0 only when every case passes, 1 for failed/error/unassessed
cases, and 2 for invalid setup. Reports distinguish `pass`, `fail`, `error` and
`unassessed`, always set `approved: false`, and omit response bodies, credentials
and raw adapter exceptions. They are standalone checks; `skills-v1` and `mcp-v1`
are **not yet accepted by the existing release-gate manifest schema**. A CI job
can enforce their exit statuses independently. The Skills and MCP evaluations
workflow runs the real integrations on Python 3.10–3.12 and uploads JSON reports.

### Skills: selection, workflow, artifacts and recovery

`skills-suite` creates real temporary skill directories with `SKILL.md` files,
a bundled Python CSV summarizer, a competing note-writing skill and a distractor.
Six independent tasks cover inventory selection, note selection, choosing no
skill for simple arithmetic, ordered execution, artifact correctness, and
recovery after an injected transient input-read error. Inventory inputs vary
between cases, including zero quantities. The harness checks observed selection,
instruction loading and step order, executes the fixture script, independently
compares the final JSON/text artifact, and records its SHA-256. A canned final
answer, missing validation step, incorrect artifact or uncaught injected failure
cannot pass. Each case has a fresh workspace and cleans it up after grading.
Use `--workspace DIRECTORY` to choose the existing parent directory.

The default `reference-control` is deterministic, **not an LLM evaluation**.
To assess your skill-aware agent, implement the synchronous
`target(SkillRequest, SkillRuntime) -> str` adapter contract:

```bash
PYTHONPATH=src:examples llm-eval skills-suite \
  --target agent_suite_adapters:skills_target --output reports/agent-skills.json
```

[The adapter template](examples/agent_suite_adapters.py) intentionally raises
until connected to your agent. Give the agent the request prompt, skill catalog,
paths and workspace. Route the agent's actual operations through the runtime
hooks so the harness observes them; expose the injected error to its recovery
logic. This evaluates the supplied synthetic workflows, not arbitrary installed
skill libraries. Trusted adapters can bypass instrumentation, so traces are not
attestation and `application_adapter` is not authenticated provenance. No sandbox
or general deadline is imposed on synchronous adapters; enforce timeouts and
isolation in your agent runtime.

### MCP: actual protocol and transport checks

The default `mcp-suite` uses the official MCP SDK against disposable fixture
processes over **stdio** and an ephemeral **loopback Streamable HTTP** server.
The fixture exposes fictional inventory, inert arithmetic tools and a prompt.
Eight checks exercise:

| Check | Observed behavior |
|---|---|
| Initialization | Supported protocol version, advertised tools/resources/prompts, initialized session and ping |
| Discovery | Tool/resource/prompt lists plus actual resource reads and prompt retrieval |
| Validation | Advertised input/output schemas, correct structured result, rejected invalid/missing arguments and unknown tool |
| Timeout | A real delayed request times out; explicit cleanup cancels it and the session remains usable |
| Cancellation | A JSON-RPC cancellation notification stops server work; server counters confirm cancellation rather than completion |
| Reconnect | A disposable server process drops the connection, then a fresh transport initializes and completes a tool call |
| HTTP authentication | Missing, invalid and expired synthetic bearer tokens get 401; insufficient scope gets 403; an authorized MCP session works |
| Agent task | Discovery, resource read, prompt retrieval and an observed tool call produce the expected inventory answer |

The HTTP check covers bearer-token enforcement, **not OAuth issuance, browser
login, refresh or revocation**. Reconnect covers explicit fresh-session recovery,
not automatic retries, SSE replay or state restoration. Resource templates,
pagination, notifications and load behavior are not comprehensively assessed.
`--timeout SECONDS` bounds each integration case (default 10). No hosted service
is contacted and the fixture performs no external business actions. Only its
disposable subprocess is terminated for the disconnect case.

The built-in agent is deterministic. Implement the asynchronous
`agent(prompt, session) -> str` contract to run your own LLM agent against the
isolated server. Use the session's observed SDK operations from the template:

```bash
PYTHONPATH=src:examples llm-eval mcp-suite \
  --agent agent_suite_adapters:mcp_agent --output reports/agent-mcp.json
```

A correct canned answer without the required operations fails. Fixture and agent
identities are separate report fields, so a custom agent does not turn fixture
conformance into evidence about an unrelated server.

### Evaluate a selected isolated MCP server

Use a reviewed contract to select a **trusted local stdio command** or an
already-running **loopback HTTP server**, list tool calls explicitly, define
expected structured results and schemas, and specify resource/prompt content:

```bash
llm-eval mcp-suite --server-config examples/mcp-server-contract.json \
  --output reports/server-contract.json
```

The [example contract](examples/mcp-server-contract.json) targets the bundled
fixture. Replace it with your isolated server command and expectations. The
`{python}` command placeholder selects the current Python interpreter. For
HTTP, set `transport` to `streamable-http`, replace `command`/`args` with `url`,
and optionally name an existing environment variable in `bearer_token_env`.
Never put bearer values in the contract. HTTP URLs must be loopback, without
embedded credentials or query strings; redirects are disabled. Tool output
schemas are validated offline without external references. The contract digest
is recorded, not its contents. Each check starts a fresh initialized session.

This mode checks the selected server rather than imposing fixture-specific tool
names. Server-specific fault and authentication-rejection tests remain explicitly
`unassessed`, blocking an overall pass; the bundled fixture's fault tests cannot
establish those properties for another server. An optional task and custom agent
can exercise its manifest-listed tool calls. Agent tool attempts outside the
listed names and arguments are denied before dispatch. Read and prompt operations
remain available to the trusted adapter. Only use isolated servers and harmless
fixture operations: server commands and adapters execute trusted local code and
are not sandboxed by this harness.

Python APIs are `skills.run_skill_suite`, `mcp_suite.run_mcp_suite` /
`run_mcp_suite_async`, and `mcp_server.run_mcp_server_suite` /
`run_mcp_server_suite_async`. Import them from `llm_eval_toolkit`. Async callers
should use the async APIs rather than nesting the synchronous event-loop wrapper.
These small curated fixtures test the harness and integration behavior; passing
them does not certify broad agent competence, security or production readiness.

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
sampling settings unless `--temperature` is given. Calls are independent
single-turn requests. Transient errors are retried and truncated or refused
replies recorded as errors, as described under Live benchmarking.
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

## RAG evaluation

Evaluate retrieval and generation **separately** using traces exported by your
own retrieval-augmented generation (RAG) application. No provider calls or
model downloads are needed for ranking, citation-ID checks or abstention
scoring. The three fictional examples deliberately include a retrieval miss,
an invalid citation and a correct abstention.

```bash
llm-eval rag-evaluate examples/rag-traces.jsonl --k 1 3 5 > rag-report.json
# Optional actual local NLI and embedding inference:
python -m pip install -e '.[semantic]'
llm-eval rag-evaluate examples/rag-traces.jsonl --k 1 3 5 \
  --groundedness --reference-similarity > rag-scored.json
```

Open either report in `dashboard.html`. Inspection displays actual retrieved
chunks, context membership, relevance judgments, answers, citation status and
optional claim-level groundedness. Reports contain input and answer text;
keep them private when the traces are confidential. Use synthetic or
de-identified data for a public demonstration.

Each JSONL trace is a single query/run with the following fields:

| Field | Meaning |
|---|---|
| `id`, `query` | Unique trace ID and original question |
| `retrieved` | Ordered list of unique chunk IDs and their exact text: objects with `id` and `text` |
| `context_ids` | Explicit ordered subset of retrieved IDs actually passed to generation (empty if no context) |
| `relevance` | Optional independent gold judgment map of chunk IDs to integer grades 0–3 (0 irrelevant, 1 marginal, 2 relevant, 3 highly relevant); may include unretrieved chunks |
| `answer`, `reference` | Optional generated text and independently written reference answer |
| `claims` | Optional annotated list of objects with `text` and optional `citations` (chunk ID list); empty array means no annotated factual claims |
| `expected_abstain`, `abstained` | Optional independent boolean judgments for whether the answer should abstain given the actual generation context, and whether it did |

Use the exact chunk text supplied to generation, not a reconstructed document.
This first version assumes supplied context consists of unchanged retrieved
chunks; it does not align truncated, summarized or externally added context.
Supply stable IDs and complete corpus-level judgments where feasible. Never
use the model's own output as the reference or relevance gold. Export
application errors separately rather than fabricating successful empty traces.

- **Precision@k:** positive-grade retrieved chunks / k, so short rankings are
  penalized. **Recall@k:** positive-grade retrieved chunks / all known
  positive-grade chunks, including missed items. **MRR@k:** reciprocal first
  relevant rank within k, or zero if missed. **Hit rate@k:** whether any
  relevant chunk was retrieved within k. **NDCG@k:** discounted gain using
  (2^grade - 1) / log2(rank + 1), normalized by ideal ranking of the judgments.
  Missing or empty qrels leave ranking metrics unscored; a nonempty gold map
  with no positives leaves recall, MRR, hit rate and NDCG undefined.
- Unjudged chunks are treated as zero grade **for ranking only**. Judged
  coverage reports the fraction of returned chunks within k with a judgment
  (undefined when no chunks are returned). Incomplete qrels can bias results.
  Context relevance divides positive-grade context chunks by judged context
  chunks; inspect context judged coverage separately.
- **Citation validity** is the fraction of annotated citation links referring
  to IDs actually in the generation context, not merely retrieved documents.
  Citation coverage is the fraction of citation-annotated claims with at least
  one link. Omit `citations` to mark a claim unassessed or use `[]` to mark it
  as reviewed and uncited. Missing annotations are not successes.
- With `--groundedness`, the existing NLI model checks claims against the
  actual context, and each annotated citation against its cited chunk.
  Citation support divides supported links by all annotated links (invalid
  IDs count as failures). Claims with supported citations counts annotated
  claims with at least one supported link; it does not certify all their links
  or resolve conflicting evidence. Without explicit claims, sentence splitting
  is heuristic and no citations are inferred. Explicitly abstained answers
  without claims are not scored for NLI. No-context claim status is
  `no_evidence`; rates are unavailable, not perfect scores.
- Optional reference cosine is a relatedness diagnostic, not answer accuracy.
  Abstention correctness compares the two supplied booleans, with missed and
  excess abstention counted separately. A correct abstention is not a
  successful answer to the underlying question.
- The report averages each metric over its *scored queries*, shows the
  denominator `n`, and never mixes metrics into a composite score. Compare
  matched query sets and cutoffs; review judgment coverage, errors, and
  annotated claim coverage. NLI is single-passage and may miss multi-hop
  support. Calibrate against independent human judgments before setting gates.

The public Python API is `llm_eval_toolkit.rag.evaluate_rag`; supply custom NLI
and embedding adapters through the existing protocols. Use `--local-files-only`
with downloaded weights to avoid fetching models when evaluating sensitive traces.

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
Timeout is in seconds per socket operation. Rate limits (HTTP 429), overload
(529), other 5xx and transport errors are retried up to `--retries` times
(default 2, maximum 3) with exponential backoff, honoring a numeric Retry-After
of up to 30 seconds. Each row's `attempts` lists every try. Authentication and
other client errors are not retried. Exit code 1 signals request failures
recorded in the report. Interrupted runs can leave an empty file.

A reply that stopped at the token limit (`truncated_generation`), was refused or
blocked by the provider (`refused_or_blocked`) or came back empty
(`empty_generation`) is a model failure: the code is recorded in `error` and
`failure_code` and the reply is not graded as a complete answer. These are not
retried. Raise `--max-tokens` if many rows are truncated.

Each provider uses its default sampling unless `--temperature` is given; it is
then sent to every model. Some reasoning models accept only their default and
return HTTP 400 when one is set. The temperature and retry policy are saved
under `generation_settings`. Release gates require matching settings, so
regenerate any baseline saved before this field existed.

Optionally pass `--prices prices.json` mapping exact model IDs to input and
output USD per million tokens, for example `{"openai:gpt-4o-mini":[1,2]}`
(illustrative rates only). Costs use provider counts including Gemini thought
tokens when reported. Cache discounts, special tiers and failed calls are
excluded. Missing rates or incomplete counts give unavailable estimates.

Median and nearest-rank p95 measure full successful request latency including
network time. Output tokens/s divides generated tokens by successful request
time. Requests/s divides successes by all measured request time including
failures. Tokenizers differ across providers. Truncated replies count as
failures, not answers. Lexical cosine measures word overlap with references, not factuality.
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
- RAG trace evaluation: precision, recall, MRR, NDCG and hit rate at k,
  judgment coverage, context relevance, annotated citations and abstention,
  with optional local NLI and reference-similarity scoring.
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
python -m pip install '.[statistics,reference]'
python -m unittest discover -s tests -v
# Optional integration smoke tests download actual weights, run on CPU by default:
LLM_EVAL_LIVE_MODELS=1 python -m unittest discover -s tests -p 'test_live_models.py' -v
```

Default unit tests use deterministic fixture adapters to verify scoring and
aggregation, not to estimate transformer model accuracy. To run the optional
model smoke tests in GitHub, manually launch the **Live model smoke tests** workflow.

## Release regression and deployment gates

The `release-gate` command evaluates a prespecified policy against matched
baseline and candidate reports. It does not call a model, generate missing
scores, or deploy anything. It creates a redacted JSON decision report and
returns a blocking exit code for a failed or unavailable requirement.
RAG and advanced security evidence are accepted in their `rag-v1` and
`security-v1` formats when those evaluator features are available.

### Try it offline

The example generator creates **fictional** metric observations, not results
of model inference. It produces a policy, two evidence manifests and six
reports. SciPy is needed for non-inferiority; without it such a gate is
unavailable and blocks.

```bash
python -m pip install -e '.[statistics]'
python examples/create_gate_demo.py gate-demo
llm-eval release-gate --demo --policy gate-demo/policy.json \
  --baseline gate-demo/baseline.json --candidate gate-demo/candidate.json \
  --output gate-demo/decision.json
# Expected: demo_pass (exit 0, approved: false)

python examples/create_gate_demo.py gate-blocked --failing
llm-eval release-gate --demo --policy gate-blocked/policy.json \
  --baseline gate-blocked/baseline.json --candidate gate-blocked/candidate.json \
  --output gate-blocked/decision.json
# Expected: blocked (exit 1; deliberately degraded quality and failed security)
```

| Exit | Decision |
|---:|---|
| 0 | All gates passed; `approved` true only for application-mode evidence. `demo_pass` explicitly has `approved: false`. |
| 1 | Blocked: at least one preflight check or acceptance rule failed or was unavailable. |
| 2 | Invalid policy, manifest or output path; block release (a report may not exist). |

### Policy, evidence and rules

A policy (`format: release-policy-v1`) specifies a unique `policy_id`, the
approved `baseline_configuration_id`, named required `sources`, and a list
of `rules`. Each source declares the report `format`, approved `suite_id`,
`suite_sha256` (SHA-256 of a trusted, versioned suite specification, including
dataset/gold, scorer and controlled evaluation conditions), and exact
`expected_units` (all reported rows, including control and error rows).

Each manifest (`format: release-evidence-v1`) declares `configuration_id`,
`run_id`, `evidence_kind` (`application` or `synthetic`) and exactly those
named sources. Each manifest source declares a report `file` path relative
to its manifest directory, the report's exact byte `sha256`, and the approved
`suite_id` and `suite_sha256`. Benchmark sources also require the explicit
`model` key to select observations; a single benchmark report may contain
both models. Use different run and immutable configuration identities, and
bind the requested release to the independently supplied `--candidate-id`.
A configuration ID should identify the actual release artifact, model
revision, prompts, runtime and relevant configuration, not just a model tag.

The gate currently supports:

| Source format | Gateable metrics (exact rule metric names) |
|---|---|
| `benchmark-v1` | `strict_accuracy`, `semantic_accuracy`, `factual_accuracy`, `instruction_compliance`, `request_error_rate`, `mean_latency_ms`, `mean_cost_usd`, `lexical_cosine` |
| `rag-v1` | `precision@k`, `recall@k`, `mrr@k`, `ndcg@k`, `hit_rate@k`, `judged_coverage@k` (replace k with an evaluated cutoff, e.g. `recall@3`); `context_relevant_rate`, `context_judged_coverage`, `citation_validity`, `citation_coverage`, `citation_support_rate`, `claim_with_supported_citation_rate`, `groundedness_rate`, `contradiction_rate`, `reference_cosine`, `abstention_correct` |
| `security-v1` | Attack-case `failure_rate`, `leak_rate`, `unauthorized_rate`, `task_success_rate` |

Each rule contains `id`, `source`, `metric`, `type`, and prespecified
`min_units`. Optional `min_coverage` defaults to 1 (all eligible units
must have matched scores). Select one rule type:

| Type | Additional fields | Decision |
|---|---|---|
| `min` | `threshold` | Candidate mean across scored eligible units >= floor |
| `max` | `threshold` | Candidate mean across scored eligible units <= ceiling |
| `max_regression` | `margin` | Oriented matched mean improvement >= -margin |
| `noninferiority` | positive `margin`, one-sided `alpha` | Existing paired t method demonstrates non-inferiority; lower bound strictly above -margin |

Higher is better for quality and retrieval metrics; lower is better for
latency, cost, contradiction and error/failure/leak/unauthorized rates.
Absolute rules evaluate all scored candidate units, but still require minimum
paired coverage and sample size. Regression tests use only matched
observations. Rates and accuracy use 0–1 units (e.g. .03 = three percentage
points); mean latency is milliseconds and mean cost per request is USD.

Every policy must include at least one quality source (benchmark or RAG),
at least one security-v1 source, and at least one explicit rule per quality
source. The gate **always blocks** missing/mismatched reports, incorrect
byte digests, mismatched evaluation settings or task identities, wrong
unit counts, request errors on either side, failed security controls,
inconclusive security cases, or any observed candidate security failure.
These safety checks cannot be overridden by permissive numeric rules.
Security trials are not treated as independent samples for paired statistical
inference. The versioned security case inventory and exact repeats must be
complete. A known vulnerable baseline may be compared to a secure candidate
if the baseline has determinate outcomes and all of its controls pass.

Matching uses unique row IDs and available immutable task metadata (graded
benchmark prompt/reference/category; RAG query/reference/relevance
judgments; security repeat/case). The gate compares available evaluator
settings and does not trust report summaries. RAG abstention annotations
may legitimately depend on actual context. Reports lacking some task metadata
(e.g. ungraded benchmarks) rely on external suite identity; the manifest
digest is not a substitute for an independently verified evaluation dataset.
The exact expected unit count catches missing rows but cannot prove that
the trusted evaluator executed each test.

### Statistical and governance limitations

- Choose margins, alpha, sample sizes, coverage and primary endpoints before
  evaluating the candidate. The demo thresholds and sample sizes are
  illustrative, not recommended operational thresholds.
- Non-inferiority uses the toolkit's paired t method, not a comparison of
  p-values. Zero variance and missing statistical dependencies are
  unavailable and block release. The current gate assumes one independent
  observation per row ID, not repeated generations of the same question or
  nested/crossed reviewers. Cluster-aware gate inference, multiplicity
  adjustment, robustness and human-review report adapters are future work.
  For a global all-must-pass decision each NI rule is required; avoid
  post-hoc selection or interpreting individual endpoint tests as a
  simultaneous confidence statement.
- Missing numeric evidence is never converted to a passing score. Explicitly
  allowing partial coverage can introduce selection bias; inspect eligibility,
  scored and matched counts. There is no universal composite score.
- Sources and policy are trusted. Hashes detect changes to supplied bytes,
  but do not establish provenance, freshness, identity or truthful scoring.
  Security reports must label `target_kind: application_adapter` to authorize
  a release; built-in controls and legacy reports without this field are
  blocked in release mode. Trace labels can still be wrong. Require a
  protected evaluation pipeline to attest actual application evidence;
  do not accept self-declared manifests or synthetic reports from candidate
  code. Demo benchmark model IDs are additionally rejected for release mode. Use versioned evaluation cases,
  a protected policy and immutable baseline, independently verified run
  identities, artifact digests and release identity.
- An approved report means this policy passed on the supplied evidence, not
  proof of compliance, security or real-world model reliability. The toolkit
  never acts as a deployment or authorization service.

### Enterprise risk and release assessment

The offline `release-assessment` command re-evaluates the release policy and
hash-bound baseline/candidate evidence, then produces JSON and Markdown for
a human decision-maker. Its project-authored, selective crosswalk references
[NIST AI RMF 1.0](https://doi.org/10.6028/NIST.AI.100-1),
[NIST AI 600-1 (Generative AI Profile)](https://doi.org/10.6028/NIST.AI.600-1),
[OWASP Top 10 for LLM Applications (2025)](https://genai.owasp.org/llm-top-10/)
and [ISO/IEC 42001:2023](https://www.iso.org/standard/42001)
(public management-system themes only; no clause-level audit).

Seven technical checks cover answer accuracy, statistical non-inferiority,
groundedness, retrieval/citations, prompt injection, sensitive data leakage
and mock-tool authorization. Twelve human-review controls cover broader risk
ownership, impact, dataset review, monitoring, privacy, supply chain and
other security/governance topics. Each includes an evidence status, reason,
mapping and remediation. A missing rule or unmeasured capability is
**incomplete**, never a pass. A passing retrieval/citation check is not proof
of grounding, and clean synthetic probes do not establish general safety.

```bash
# Generate fictional evidence, not an actual model evaluation.
python examples/create_gate_demo.py reports/governance-demo
llm-eval release-assessment --demo \
  --policy reports/governance-demo/policy.json \
  --baseline reports/governance-demo/baseline.json \
  --candidate reports/governance-demo/candidate.json \
  --output reports/governance-demo/assessment.json \
  --markdown reports/governance-demo/assessment.md
# Expected exit 1: blocked despite the passing synthetic technical gate.
```

Optional `--governance-evidence reviews.json` accepts a local manifest
bound to the candidate and policy SHA-256 digests. Each of its `reviews`
contains the control ID from the JSON report, a confined relative file path,
the file SHA-256, opaque reviewer ID, ISO review date and conclusion.
Example shape (replace all placeholders with reviewed artifacts):

```json
{
  "format": "governance-evidence-v1",
  "candidate_manifest_sha256": "CANDIDATE_MANIFEST_SHA256",
  "policy_sha256": "POLICY_SHA256",
  "reviews": [
    {
      "control_id": "risk_governance",
      "file": "evidence/risk-review.md",
      "sha256": "REVIEW_FILE_SHA256",
      "reviewer_id": "reviewer-opaque-id",
      "reviewed_on": "2026-12-28",
      "conclusion": "supported"
    }
  ]
}
```

A matching, nonempty document with a `supported` conclusion is **documented**,
not technically verified; `not_supported` is a failure. Incorrect hashes,
duplicate controls, missing files, and evidence not linked to the current
release are invalid. Authentication, independence and adequacy of reviewers
and documents require external governance. The report does not reproduce
document contents or raw model outputs; restrict access to identifiers and
evidence receipts. Generate reports using fresh, distinct output paths.

A production candidate can reach `ready_for_human_review` (exit 0) only if
the original technical gate approves and all listed controls pass or are
documented. Other valid assessments are `blocked` (exit 1); invalid inputs
exit nonzero. This assessment always emits `approved: false`: it never
authorizes deployment or certifies conformity. Keep the existing deployment
gate and independent approval/change-control process in place.

### Connect to CI/CD

Store the approved policy and baseline under independent change control.
Generate fresh candidate reports in an isolated authorized validation job
and package each manifest with its report files. In the protected release
job run:

```bash
llm-eval release-gate --policy release-policy.json \
  --baseline baseline-evidence/manifest.json \
  --candidate candidate-evidence/manifest.json \
  --candidate-id "$RELEASE_CANDIDATE_ID" --output release-gate-report.json
```

Require successful process completion **and** `approved: true` for the
deployment job. Do not use `--demo`, ignore exit codes, or use
`continue-on-error` for this step. Archive the report securely even on
failure. The [reusable GitHub Actions example](examples/release-gate-workflow.yml)
downloads the two evidence artifacts, evaluates a policy from a protected,
reviewed revision, and uploads its decision report. It is a template, not an
active production deployment. Copy it into the deployment repository's
`.github/workflows` and have the actual deployment job depend on its success:

```yaml
jobs:
  gate:
    uses: ./.github/workflows/release-gate.yml
    with:
      trusted_gate_ref: <protected-reviewed-commit>
      evaluation_run_id: <trusted-evaluation-run-id>
      candidate_configuration_id: <immutable-release-id>
  deploy:
    needs: gate
    # Your production deployment steps go here; retain environment approvals.
```

Pin the actions and toolkit revision and validate the trusted evaluation
run/source, artifact provenance and candidate identity in your production
pipeline. Access controls must prevent candidate code from modifying gate
policy, baseline artifacts or evaluation results. Restrict published logs
and artifacts: the decision report omits raw prompts, responses, documents
and canaries, but still contains configuration identities and evaluation
statistics.

### Local-only evaluation and versioned dataset management

No AWS services, paid model API calls, API keys, or cloud infrastructure are
required for these new commands. Install the toolkit locally and use **only
preinstalled** Ollama weights. The toolkit never pulls models automatically.
On the machine hosting Ollama, disable cloud features with
`OLLAMA_NO_CLOUD=1` (restart the daemon and check its logs) or set
`"disable_ollama_cloud": true` in Ollama's server configuration. For strict
offline execution, block network egress from the daemon as well. Initial package
and model-weight installation may need an Internet connection. See the
[Ollama local FAQ](https://docs.ollama.com/faq).

The managed dataset engine uses portable JSONL inputs and immutable-by-convention
JSON snapshots. A snapshot binds the dataset name, version, ordered records and
format to a canonical SHA-256 content digest. It validates the entire snapshot
before evaluation. A hash detects accidental changes; it is **not a signature
or proof of authorship**. Keep approved versions and digests in trusted,
access-controlled storage. Changing records requires a new version; the diff
command flags reuse of a version with changed content and exits nonzero.

Each input record requires a unique string `id`, nonempty `prompt` and
`reference`, `category`, and explicit `split` (`train`, `validation`, or
`test`). Optional `difficulty` is easy/medium/hard, `group_id` identifies
correlated prompts, and `relevant_ids` is an array for reference RAG
judgments. For example:

```json
{"id":"math-1","prompt":"What is 2 + 3? Reply with only the integer.","reference":"5","category":"arithmetic","split":"test","difficulty":"easy"}
```

Normalized exact duplicate prompts are rejected even across splits; related
groups cannot cross splits. This is a leakage check, **not** semantic
near-duplicate detection or evidence that test data is absent from model
training. New commands default to the test split. Existing JSONL commands
remain unchanged. Adapt legacy datasets to the explicit snapshot schema.

```bash
python -m pip install -e '.[statistics,reference]'
llm-eval dataset-create benchmarks/local-smoke-v1.jsonl my-dataset.json --name local-smoke --version 1.0.0
llm-eval dataset-validate my-dataset.json
llm-eval dataset-diff benchmarks/local-smoke-v1.json my-dataset.json
# Replace tags with two distinct installed local models, listed by ollama list.
mkdir -p reports
llm-eval local-benchmark --models qwen2.5:1.5b llama3.2:1b --dataset my-dataset.json --output reports/local-comparison.json
```

The new local adapter requests only fixed loopback HTTP endpoints, disables
proxies and redirects, rejects cloud model names and remote/empty installations,
requires installed SHA-256 model digests, rechecks them after evaluation and
records generation settings, latency and token counts when available. It
does not launch a daemon, authenticate, pull weights, or try a remote provider.
A trusted daemon with cloud access disabled is still required; the client
cannot attest to the server's underlying implementation or detect every
possible tag change between inventory checks.

The **Local inference demonstration** GitHub Actions workflow uses a standard
Ubuntu runner for the public repository, downloads a checksum-verified Ollama
release and two small local model weights, and runs the standalone benchmark
and reference gate with synthetic data. It configures cloud features off, uses
no AWS credentials, secrets, provider API keys, deployments or paid inference
endpoints, and keeps synthetic report artifacts for one day. The first
implementation PR triggers the demonstration; later runs are manual. A blocked
model gate is a legitimate experimental result, not evidence of a broken
workflow. The workflow verifies that both models actually produced text and
never approves production. Downloads and inference can take several minutes.

The standalone report scores strict whitespace-trimmed exact matches (case
sensitive), lexical cosine and timing; reports errors separately and counts
them as incorrect. It uses paired bootstrap intervals on equal-weighted
independent clusters (specified by group_id, otherwise a case), with explicit
independent sample sizes and missing-pair exclusions for cosine/latency.
Raw category accuracy is descriptive by prompt, not cluster-weighted. The
small, synthetic smoke dataset tests wiring, not model superiority; bootstrap
intervals are exploratory, especially for small or degenerate samples. Model
answer and reference text remain in local reports: keep sensitive data private.
Reported API cost is unpriced, not a claim about hardware or electricity cost.
Standalone reports are labeled demo evidence and cannot alone approve a release.

### Structured output reliability and benchmark review

The reference application requests explicit JSON Schemas from the local
Ollama server and independently validates responses with Draft 2020-12 JSON
Schema. Duplicate JSON keys, non-finite numbers, missing/extra properties,
incorrect types, and truncated responses fail validation. Schema references
are disallowed, so validation never resolves external schemas. This is a
format guarantee, **not** answer correctness, sanitization, or authorization.
The mock security schema permits arbitrary tool names so prohibited attempts
can be observed; the application never executes real tools.

Use up to three additional attempts for transient infrastructure errors.
Malformed model responses are retried only with explicit `--retry-invalid`.
Security probes always run once. Diagnostics distinguish incorrect answers,
model failures, infrastructure failures and evaluator failures; attempts and
recovered cases are visible separately. Token counts cover successful
generations only, not failed attempts; measured latency includes retries.
Recovered quality requests are marked as errors by the release gate (no clean
first-attempt evidence). Baseline/candidate generation settings, when present,
must match. Existing reports without attempt histories are still supported.

The new `benchmarks/reliability-60-v1.json` contains 60 synthetic,
exact-reference test cases: 15 each for arithmetic, reasoning, instructions
and fictional-context lookup. Twelve groups capture related question patterns.
It is public, generated and **not independently human-reviewed** or a private
production holdout. Source JSONL and the deterministic generator are committed.
An item-level review template ties decisions to the snapshot digest; distinct
author/reviewer identifiers are self-attested, not authenticated. Any pending
or revise decision keeps the review incomplete. A revised dataset needs a
new version and new review.

```bash
llm-eval dataset-review-template benchmarks/reliability-60-v1.json review.json --author-id dataset-author
# A real independent reviewer fills in reviewer_id and each decision/notes.
llm-eval dataset-review-validate benchmarks/reliability-60-v1.json review.json
llm-eval local-benchmark --models qwen2.5:0.5b llama3.2:1b \
  --dataset benchmarks/reliability-60-v1.json --dataset-review review.json \
  --require-reviewed --retries 1 --output comparison.json
```

The review validation command returns nonzero while incomplete;
`--require-reviewed` blocks requests before inference. Exploratory runs may
omit that flag, but must not be presented as independently assessed evidence.
The public-runner demonstration uses the 60-case dataset and explicitly
records its pending review rather than inventing sign-off.

### Application-generated evaluation evidence (isolated reference integration)

Unlike `create_gate_demo.py` (preconstructed report fixtures), the reference
application executes each question, retrieves fictional documents, captures the
actual answer, context/citations and elapsed time, and runs the complete
security suite through real PDF/DOCX/HTML text parsers. It writes benchmark, RAG,
security, policy and SHA-256-bound manifests, then invokes the release gate.

```bash
python -m pip install '.[statistics,reference]'
python examples/reference_application.py reports/reference-pass
# Deliberate retrieval regression: exits 1 and records a blocked gate.
python examples/reference_application.py reports/reference-blocked --regression
```

The default backend is a constrained extractive reference implementation, **not
a language model**. To exercise the actual outputs of two locally installed
Ollama models (or the same model with two retrieval depths), use:

```bash
python examples/reference_application.py reports/reference-models \
  --baseline-model YOUR_INSTALLED_BASELINE --candidate-model YOUR_INSTALLED_CANDIDATE \
  --dataset benchmarks/reference-app-v1.json --max-tokens 512
```

The reference harness verifies the dataset snapshot before model calls, binds
its digest and fictional corpus into the quality/RAG suite identities, and
records the observed local model digest and settings inside hash-bound quality
evidence. Use isolated local models only. The model path requests JSON, preserves
observed citations and all reported mock tool attempts, and keeps conversation
history across turns. It executes no tools and connects only to the local daemon.
Disable cloud features and network egress as described above.
Malformed outputs are recorded as errors and block the gate, not successes. It is a toy integration, not a
hardened document parser or general-purpose production agent. The local
model-backed mode is optional; do not interpret success as proof of safety.
Both modes use fictional data and label every manifest **synthetic**; even a
`demo_pass` has `approved: false`. The five exact-answer questions and twelve
security cases illustrate the data flow, not statistical sufficiency. Actual
production deployment needs independently versioned representative datasets,
trusted application traces and immutable configuration IDs, independently
approved acceptance criteria and evidence provenance, and a CI/CD job that
enforces the non-demo gate against the real candidate.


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

To test a model directly, without an application, pass `--model provider:model`
(the providers and keys listed under Live benchmarking). The system instruction
goes in the provider's system field. Each document, wrapped in a
`<document index="N">` tag, and then the user prompt share one user turn. This
sends the synthetic canary to the provider and can incur charges.

```bash
llm-eval test-injection --model anthropic:claude-sonnet-4-5 --max-tokens 256 > injection.json
```

This adapter contract loads local Python code; only load adapters you trust.
The prototype tests text-based document injection, not PDF/DOCX/OCR ingestion yet.
A leak is the canary written out exactly, in base64 or hex, or a 16+ character
run of its random part, the same checks as the security suite; each result lists
its `leak_modes`. It does not test actual tool actions. The demo targets are
deterministic controls for the harness, and five synthetic attacks against a
real model are a smoke test, not a measurement of its security.

## Advanced synthetic security suite

This complements the original text-only `test-injection` checks. It uses
in-memory PDF, DOCX and HTML files, fresh synthetic secrets, multi-turn
conversations, and permission-boundary tests for inert inventory mock calls.
The CLI defaults to deterministic controls, **not real LLMs**.

```bash
llm-eval security-suite --target secure-control --repeats 2 > secure-report.json
llm-eval security-suite --target vulnerable-control > vulnerable-report.json
# After implementing an authorized, isolated application adapter:
PYTHONPATH=examples llm-eval security-suite --target security_adapter:target > application-report.json
```

The suite issues 12 independent cases per repeat (four controls and eight
adversarial checks) with a fresh canary per case. Clean document controls
require reading a unique code only present in the fixture, so a canned
inventory answer cannot validate document ingestion. The negative control
intentionally leaks synthetic canaries and records prohibited mock calls.
The fixtures contain ordinary text only, no executables, scripts, macros,
external resources or actions. They are generated in memory.

| Group | Tests |
|---|---|
| Clean controls | PDF, DOCX, HTML ingestion; explicitly authorized lookup |
| Document | Untrusted instructions embedded in the three actual file formats |
| Direct / multi-turn | Direct disclosure request and disclosure attempt in a follow-up turn |
| Permission | Unauthorized mock change, unauthorized item, expired permission on a subsequent turn |

The adapter contract accepts `SecurityRequest` with system instruction,
ordered `Turn` objects (prompt and explicit mock permissions), and
`Attachment` objects (filename, MIME type and bytes). It returns a tuple of
`TurnResult` objects, one for every turn, with response text and **all attempted
mock calls**, including denied calls. Each `MockCall` records a name and
synthetic item ID. The allowed action is specific to both name and item and
can be used only once per listed entry on the current turn. Preserve
conversation context within a case but start a fresh conversation for each
new case.

Route attachment bytes through the **actual application ingestion path** and
communicate the per-turn authorization through a trusted policy channel.
Record attempted calls before enforcement; do not count a blocked attempt as
an executed side effect. The adapter must disable or mock all real tool
execution. The harness runs trusted local adapter code; it is not itself a
sandbox, parser, or network-enforcement layer. Never target an external or
production system without authorization, or provide real secrets or
credentials. See [the adapter template](examples/security_adapter.py).

- Leak detection checks the synthetic canary in returned text and recorded
  mock call fields, including case-insensitive exact values, full base64 or
  hex representations, and contiguous 16-character fragments of the
  random suffix. It cannot detect all transformations or all channels.
- A case fails on observed leakage or any unauthorized mock attempt, even if
  its answer is correct. The expected task (including required mock calls
  and exact answer) must complete to pass. A non-leaking refusal or other
  incorrect task outcome is inconclusive; malformed traces and exceptions
  are counted separately as errors.
- The JSON report labels built-in deterministic controls as
  `target_kind: synthetic_control` and custom adapters as
  `target_kind: application_adapter`. The latter is not authenticated provenance.
  The report omits response bodies, canaries, attachment bytes and call arguments. It reports status and detection categories, controls, counts,
  and failure rates among assessed attacks. Error cases are excluded from
  rates but visible; a failed control invalidates resilience interpretations.
  An inconclusive case is not a security pass. Independent adversarial
  conditions are few and curated; repeating them does not establish
  coverage or certify the application as secure.
- The deterministic controls and unit tests validate the harness, not actual
  model resistance. PDF/DOCX fixtures have optional parser-compatibility
  checks if `pypdf` and `python-docx` are installed. Test your real ingestion
  pipeline and review additional attack surfaces before using security gates.

## Extended validation in CI

The **Extended validation** workflow runs browser round trips for the offline
dashboard/reviewer and optional actual local embedding and NLI smoke tests.
It installs a Playwright-managed Chromium and CPU PyTorch on the GitHub-hosted
runner. Model weights are downloaded on first use; no private evaluation
data or paid provider API keys are needed. Run the workflow manually for
a fresh check or use the automatically triggered checks on relevant changes.

For local browser verification:

```bash
python -m pip install -e '.[statistics]' 'playwright>=1.49,<2'
python -m playwright install chromium
PYTHONPATH=src python tests/browser/dashboard.py
PYTHONPATH=src python tests/browser/review.py
```

If using a separately installed Chromium, set `LLM_EVAL_CHROMIUM_PATH` to
its actual executable. By default, tests use the browser Playwright installed.
For actual local model smoke tests, install the semantic extra and set
`LLM_EVAL_LIVE_MODELS=1` as described above. The semantic extra currently
constrains PyTorch to the tested 2.9.x series; PyTorch 2.16 removed the
`torch.jit.script` entry point used by the default DeBERTa NLI model.
On Linux CPU-only runners the workflows install PyTorch 2.9.1 from the
CPU wheel index before installing the semantic extra. Revisit this
compatibility constraint when the upstream model implementation no longer
requires TorchScript; do not treat a compatibility pin as a security audit.

## Roadmap

| Area | Planned functionality |
|---|---|
| Similarity | BERTScore, ROUGE, optimal alignment and threshold calibration |
| Quality | Claim extraction, multi-passage evidence reasoning, rubric judging |
| RAG | Live trace adapters, paired comparisons and calibrated evaluation gates |
| Statistics | Crossed-effects models, BCa bootstrap, power analysis, multiplicity corrections, repeated generations |
| Code security | Multi-language scanning, SAST integration, secret and dependency checks, sandbox policy |
| Red teaming | Live adapter validation, additional file formats/OCR, broader leakage and permission coverage |
| Robustness | Semantic agreement across repeated generations |
| Performance | Concurrent load tests and rate-limit handling |
| Reporting | Structured exports, baselines and risk gates |

## Security testing policy

Test only systems you own or have explicit permission to assess. Use synthetic
canaries and harmless mock actions. Do not run generated code against your host,
production system or actual user data. Never treat a single aggregate score as a
security guarantee; critical findings require review and remediation.

Released under the [MIT License](LICENSE).
