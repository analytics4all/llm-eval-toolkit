"""Command-line entry points and explicit adapter loading."""
import argparse
import importlib
import json
from pathlib import Path
from .human import prepare, summarize
from .code_risk import scan_python, scan_generated_text
from .injection import run_suite, secure_demo, vulnerable_demo
from .quality import lexical_cosine, phrase_coverage
from .semantic import evaluate_similarity, split_units
from .groundedness import evaluate_groundedness
from .dataset import evaluate_records
from .statistical import bootstrap_mean_ci, compare_paired
from .reliability import cohen_kappa, krippendorff_alpha, intraclass_correlation
from .stat_io import score_columns, rating_matrix
from .models import (SentenceTransformerEmbedder, TransformersNLIScorer,
                     DEFAULT_EMBEDDING_MODEL, DEFAULT_NLI_MODEL)


def _model_options(parser):
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--local-files-only", action="store_true",
                        help="Require model weights already available locally")
    parser.add_argument("--max-pairs", type=int, default=10_000)


def _embedding_options(parser):
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-revision")
    parser.add_argument("--similarity-threshold", type=float, default=.75)


def _nli_options(parser):
    parser.add_argument("--nli-model", default=DEFAULT_NLI_MODEL)
    parser.add_argument("--nli-revision")
    parser.add_argument("--nli-threshold", type=float, default=.8)


def _embedder(args):
    return SentenceTransformerEmbedder(args.embedding_model, revision=args.embedding_revision,
                                       device=args.device, local_files_only=args.local_files_only)


def _scorer(args):
    return TransformersNLIScorer(args.nli_model, revision=args.nli_revision,
                                 device=args.device, local_files_only=args.local_files_only)


def _read(path):
    return path.read_text(encoding="utf-8")



def _stat_options(parser, *, resamples=10_000):
    parser.add_argument("--confidence", type=float, default=.95)
    parser.add_argument("--resamples", type=int, default=resamples)
    parser.add_argument("--seed", type=int, default=42)


def _score_options(parser):
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--cluster-column", help="Average scores within independent clusters first")
    _stat_options(parser)


def _generation_options(parser):
    parser.add_argument("--retries", type=int, default=2, choices=range(4), metavar="0-3",
                        help="Retries for rate limits, overload and transport errors (default 2)")
    parser.add_argument("--temperature", type=float,
                        help="Sampling temperature sent to every model; omit for each provider's default")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="llm-eval")
    sub = parser.add_subparsers(dest="command", required=True)
    web = sub.add_parser("web", help="Open the repository evaluation workbench in a web browser")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--data-dir", type=Path, default=Path("reports/workbench"))
    web.add_argument("--allowed-host", action="append", default=[], help="Additional exact preview hostname")
    web.add_argument("--connections", type=Path, help="Trusted repository-to-MCP-contract mapping")
    web.add_argument("--enable-subscription-cli", action="store_true",
                     help="Enable owner-only local Codex/Claude Code sessions; requires a private launch link")
    skills = sub.add_parser("skills-suite", help="Evaluate observed SKILL.md workflows and artifacts")
    skills.add_argument("--target", default="reference-control",
                        help="reference-control or trusted local module:function")
    skills.add_argument("--workspace", type=Path, default=Path.cwd(),
                        help="Existing parent directory for temporary isolated cases")
    skills.add_argument("--output", type=Path)
    mcp = sub.add_parser("mcp-suite", help="Exercise real MCP transports against isolated fixture servers")
    mcp.add_argument("--agent",
                     help="reference-control or trusted local async module:function")
    mcp.add_argument("--timeout", type=float, default=10, help="Deadline in seconds per integration check")
    mcp.add_argument("--output", type=Path)
    mcp.add_argument("--server-config", type=Path,
                     help="Contract for an explicitly selected isolated stdio or loopback HTTP server")
    dataset_create = sub.add_parser("dataset-create", help="Create a versioned, hash-bound JSONL snapshot")
    dataset_create.add_argument("source", type=Path)
    dataset_create.add_argument("output", type=Path)
    dataset_create.add_argument("--name", required=True)
    dataset_create.add_argument("--version", required=True)
    dataset_validate = sub.add_parser("dataset-validate", help="Verify a snapshot and summarize coverage")
    dataset_validate.add_argument("dataset", type=Path)
    dataset_diff = sub.add_parser("dataset-diff", help="Compare two snapshots of a dataset")
    dataset_diff.add_argument("before", type=Path)
    dataset_diff.add_argument("after", type=Path)
    review_template = sub.add_parser("dataset-review-template", help="Prepare item-level review of a dataset snapshot")
    review_template.add_argument("dataset", type=Path)
    review_template.add_argument("output", type=Path)
    review_template.add_argument("--author-id", required=True)
    review_validate = sub.add_parser("dataset-review-validate", help="Validate reviewer decisions tied to the dataset digest")
    review_validate.add_argument("dataset", type=Path)
    review_validate.add_argument("review", type=Path)
    local = sub.add_parser("local-benchmark", help="Compare installed Ollama models on a verified dataset")
    local.add_argument("--models", nargs="+", required=True, metavar="MODEL")
    local.add_argument("--dataset", type=Path, required=True)
    local.add_argument("--split", choices=["train", "validation", "test"], default="test")
    local.add_argument("--output", type=Path, required=True)
    local.add_argument("--max-tokens", type=int, default=128)
    local.add_argument("--timeout", type=float, default=120)
    local.add_argument("--seed", type=int, default=42)
    local.add_argument("--retries", type=int, default=0, help="Retry transient inference errors (0–3)")
    local.add_argument("--dataset-review", type=Path, help="Optional hash-bound independent review file")
    local.add_argument("--require-reviewed", action="store_true", help="Require all cases accepted by a distinct attested reviewer")
    local.add_argument("--retry-invalid", action="store_true", help="Also retry invalid model outputs")
    gate = sub.add_parser("release-gate", help="Evaluate a versioned policy against matched reports")
    gate.add_argument("--policy", type=Path, required=True)
    gate.add_argument("--baseline", type=Path, required=True)
    gate.add_argument("--candidate", type=Path, required=True)
    gate.add_argument("--output", type=Path, required=True)
    gate.add_argument("--candidate-id", help="Independently supplied configuration identity required for a live release")
    gate.add_argument("--demo", action="store_true", help="Evaluate synthetic evidence without authorizing a release")
    assessment = sub.add_parser("release-assessment", help="Generate an auditable governance readiness report")
    assessment.add_argument("--policy", type=Path, required=True)
    assessment.add_argument("--baseline", type=Path, required=True)
    assessment.add_argument("--candidate", type=Path, required=True)
    assessment.add_argument("--candidate-id")
    assessment.add_argument("--demo", action="store_true")
    assessment.add_argument("--governance-evidence", type=Path)
    assessment.add_argument("--output", type=Path, required=True)
    assessment.add_argument("--markdown", type=Path)
    code = sub.add_parser("scan-code", help="Statically scan Python without execution")
    code.add_argument("file", type=Path)
    generated = sub.add_parser("scan-output", help="Scan Python blocks in an LLM answer")
    generated.add_argument("file", type=Path)
    inject = sub.add_parser("test-injection", help="Run synthetic adversarial cases")
    inject.add_argument("--target", default=None,
                        help="secure-demo (default), vulnerable-demo, or trusted local module:function")
    inject.add_argument("--model", metavar="provider:model",
                        help="Test a hosted or Ollama model directly instead of --target")
    inject.add_argument("--max-tokens", type=int, default=256)
    inject.add_argument("--timeout", type=float, default=60)
    _generation_options(inject)
    security = sub.add_parser("security-suite", help="Run isolated synthetic document and mock permission tests")
    security.add_argument("--target", default="secure-control",
                          help="secure-control, vulnerable-control, or trusted local module:function")
    security.add_argument("--repeats", type=int, default=1)
    quality = sub.add_parser("similarity", help="Token-frequency cosine baseline")
    quality.add_argument("reference", type=Path)
    quality.add_argument("candidate", type=Path)
    semantic = sub.add_parser("semantic-similarity", help="Embedding-based document and unit alignment")
    semantic.add_argument("reference", type=Path)
    semantic.add_argument("candidate", type=Path)
    semantic.add_argument("--unit-mode", choices=["sentences", "lines", "paragraphs"], default="sentences")
    _model_options(semantic)
    _embedding_options(semantic)
    grounded = sub.add_parser("groundedness", help="NLI evidence-to-claim classification")
    grounded.add_argument("source", type=Path)
    grounded.add_argument("candidate", type=Path)
    grounded.add_argument("--claim-mode", choices=["sentences", "lines", "paragraphs"], default="sentences")
    grounded.add_argument("--evidence-mode", choices=["sentences", "lines", "paragraphs"], default="sentences")
    _model_options(grounded)
    _nli_options(grounded)
    batch = sub.add_parser("evaluate-jsonl", help="Evaluate a dataset of matched inputs and outputs")
    batch.add_argument("dataset", type=Path)
    batch.add_argument("--metrics", choices=["similarity", "groundedness", "both"], default="both")
    batch.add_argument("--unit-mode", choices=["sentences", "lines", "paragraphs"], default="sentences")
    batch.add_argument("--evidence-mode", choices=["sentences", "lines", "paragraphs"], default="sentences")
    _model_options(batch)
    _embedding_options(batch)
    _nli_options(batch)
    rag = sub.add_parser("rag-evaluate", help="Score offline RAG retrieval and generation traces")
    rag.add_argument("dataset", type=Path)
    rag.add_argument("--k", nargs="+", type=int, default=[1, 3, 5])
    rag.add_argument("--groundedness", action="store_true", help="Enable optional local NLI scoring")
    rag.add_argument("--reference-similarity", action="store_true", help="Enable optional local embedding scoring")
    _model_options(rag)
    _embedding_options(rag)
    _nli_options(rag)
    bootstrap = sub.add_parser("bootstrap-ci", help="Percentile bootstrap confidence interval of a score mean")
    _score_options(bootstrap)
    bootstrap.add_argument("--column", required=True, help="Numeric score column")
    paired = sub.add_parser("compare-paired", help="Paired t test, sign test, bootstrap and optional non-inferiority")
    _score_options(paired)
    paired.add_argument("--baseline-column", default="human")
    paired.add_argument("--candidate-column", default="ai")
    paired.add_argument("--lower-is-better", action="store_true")
    paired.add_argument("--margin", type=float, help="Prespecified positive non-inferiority margin")
    paired.add_argument("--alpha", type=float, default=.05)
    agreement = sub.add_parser("reliability", help="Cohen kappa, Krippendorff alpha, or two-way ICC")
    agreement.add_argument("dataset", type=Path)
    agreement.add_argument("--method", required=True, choices=["cohen", "alpha", "icc"])
    agreement.add_argument("--scale", choices=["nominal", "ordinal", "interval"], default="nominal")
    agreement.add_argument("--weights", choices=["none", "linear", "quadratic"], default="none")
    agreement.add_argument("--categories", nargs="+", help="Ordered labels required for ordinal/weighted agreement")
    agreement.add_argument("--raters", nargs="+", help="Explicit subset of rater IDs")
    agreement.add_argument("--item-column", default="item_id")
    agreement.add_argument("--rater-column", default="rater_id")
    agreement.add_argument("--rating-column", default="rating")
    agreement.add_argument("--drop-incomplete", action="store_true", help="Explicitly permit listwise deletion for ICC")
    _stat_options(agreement, resamples=2_000)
    coverage = sub.add_parser("coverage", help="Required phrases, one per line")
    coverage.add_argument("requirements", type=Path)
    coverage.add_argument("candidate", type=Path)
    create = sub.add_parser("review-create", help="Assign blind paired reviews")
    create.add_argument("study", type=Path)
    create.add_argument("output", type=Path)
    create.add_argument("--copies", type=int, default=2)
    report = sub.add_parser("review-report", help="Validate and summarize completed packets")
    report.add_argument("private", type=Path)
    report.add_argument("submissions", type=Path, nargs="+")
    bench = sub.add_parser("benchmark", help="Compare live text generation providers")
    bench.add_argument("--models", nargs="+", required=True, metavar="provider:model")
    bench.add_argument("--dataset", type=Path, required=True)
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--prices", type=Path, help="JSON rates per million tokens")
    bench.add_argument("--max-tokens", type=int, default=512)
    bench.add_argument("--timeout", type=float, default=60)
    _generation_options(bench)
    score = sub.add_parser("rescore", help="Score saved Core 100 answers without inference")
    score.add_argument("report", type=Path)
    score.add_argument("--dataset", type=Path, required=True)
    score.add_argument("--reviews", type=Path)
    score.add_argument("--output", type=Path, required=True)
    robust = sub.add_parser("robustness", help="Repeat prompts and compare wording variants")
    robust.add_argument("--models", nargs="+", required=True)
    robust.add_argument("--dataset", type=Path, required=True)
    robust.add_argument("--output", type=Path, required=True)
    robust.add_argument("--repeats", type=int, default=3)
    robust.add_argument("--max-tokens", type=int, default=64)
    robust.add_argument("--timeout", type=float, default=180)
    robust.add_argument("--seed", type=int, default=42, help="Schedule and bootstrap seed")
    robust.add_argument("--dry-run", action="store_true")
    _generation_options(robust)
    robust.add_argument("--perturb", nargs="+", choices=["preface", "linebreak"], default=[],
                        help="Add an instruction preface or move the final clause onto a new line")
    robust.set_defaults(prices=None)
    args = parser.parse_args(argv)
    if args.command == "web":
        from .workbench.server import serve
        if not 1 <= args.port <= 65535:
            parser.error("Use a port from 1 to 65535")
        try:
            serve(args.host, args.port, data_dir=args.data_dir, allowed_hosts=args.allowed_host,
                  connections=args.connections, enable_subscription_cli=args.enable_subscription_cli)
        except (OSError, ValueError):
            parser.error("Could not start the workbench. Check the port, output folder and connections file.")
        return 0
    if args.command in ("skills-suite", "mcp-suite"):
        try:
            if args.output and args.output.exists():
                raise ValueError("Use a new output path")
            def load_adapter(spec, reference):
                if spec == "reference-control":
                    return reference
                module, sep, name = spec.partition(":")
                if not sep or not module or not name:
                    raise ValueError("Specify a trusted local adapter as module:function")
                adapter = getattr(importlib.import_module(module), name)
                if not callable(adapter):
                    raise ValueError("Adapter must be callable")
                return adapter
            if args.command == "skills-suite":
                from .skills import run_skill_suite, reference_skill_target
                result = run_skill_suite(load_adapter(args.target, reference_skill_target), workspace=args.workspace)
            else:
                from .mcp_suite import run_mcp_suite, reference_mcp_agent
                agent = load_adapter(args.agent or "reference-control", reference_mcp_agent)
                if args.server_config:
                    from .mcp_server import run_mcp_server_suite, load_server_contract
                    result = run_mcp_server_suite(load_server_contract(args.server_config),
                                                  agent=agent if args.agent else None, timeout=args.timeout)
                else:
                    result = run_mcp_suite(agent=agent, timeout=args.timeout)
            if args.output:
                with args.output.open("x", encoding="utf-8") as stream:
                    json.dump(result, stream, indent=2, allow_nan=False)
                    stream.write("\n")
        except (OSError, ValueError, RuntimeError, ImportError, AttributeError):
            parser.error("Suite setup failed: check the adapter, optional dependencies, workspace and output path")
        print(json.dumps(result, indent=2, allow_nan=False))
        return int(not result["passed"])
    if args.command in ("dataset-create", "dataset-validate", "dataset-diff"):
        from .dataset_registry import import_jsonl, save_snapshot, load_snapshot, describe, diff_snapshots
        try:
            if args.command == "dataset-create":
                snapshot = import_jsonl(args.source, args.name, args.version)
                save_snapshot(args.output, snapshot)
                result = describe(snapshot)
            elif args.command == "dataset-validate":
                result = describe(load_snapshot(args.dataset))
            else:
                result = diff_snapshots(load_snapshot(args.before), load_snapshot(args.after))
        except (OSError, ValueError, TypeError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2))
        return int(result.get("version_reused", False))
    if args.command in ("dataset-review-template", "dataset-review-validate"):
        from .dataset_registry import load_snapshot
        from .dataset_review import review_template, load_review
        try:
            snapshot = load_snapshot(args.dataset)
            if args.command == "dataset-review-template":
                review = review_template(snapshot, args.author_id)
                with args.output.open("x", encoding="utf-8") as stream:
                    json.dump(review, stream, indent=2, allow_nan=False)
                print(json.dumps({"status": "pending", "cases": len(review["items"])}))
                return 0
            result = load_review(snapshot, args.review)
        except (ValueError, OSError, TypeError, KeyError):
            parser.error("Invalid dataset or item-level review")
        print(json.dumps(result, indent=2))
        return int(result["status"] != "complete_attested")
    if args.command == "local-benchmark":
        from .local_benchmark import run_local
        try:
            return run_local(args)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
    if args.command == "rag-evaluate":
        from .rag import evaluate_rag
        try:
            records = [json.loads(line) for line in _read(args.dataset).splitlines() if line.strip()]
            result = evaluate_rag(records, ks=args.k,
                                  scorer=_scorer(args) if args.groundedness else None,
                                  embedder=_embedder(args) if args.reference_similarity else None,
                                  nli_threshold=args.nli_threshold, similarity_threshold=args.similarity_threshold,
                                  max_pairs=args.max_pairs)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    if args.command == "robustness":
        from .robustness import run
        try:
            return run(args)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.command == "rescore":
        from .dimensions import rescore
        try:
            return rescore(args)
        except (ValueError, KeyError, OSError, AttributeError, TypeError) as exc:
            parser.error(str(exc))
    if args.command == "benchmark":
        from .benchmark import run
        try:
            return run(args)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.command == "release-assessment":
        from .governance import assess_release, render_markdown
        try:
            if args.output.exists() or (args.markdown and (args.markdown.exists() or args.markdown.resolve() == args.output.resolve())):
                raise ValueError("Use new distinct output paths")
            result = assess_release(args.policy, args.baseline, args.candidate,
                                    candidate_id=args.candidate_id, demo=args.demo,
                                    governance_evidence=args.governance_evidence)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
            if args.markdown:
                with args.markdown.open("x", encoding="utf-8") as stream:
                    stream.write(render_markdown(result))
        except (ValueError, OSError, TypeError, KeyError, ArithmeticError):
            parser.error("Assessment blocked: invalid or unavailable input/evidence/output")
        print(json.dumps({"decision": result["decision"], "approved": False,
                          "summary": result["summary"]}))
        return int(result["decision"] == "blocked")
    if args.command == "release-gate":
        from .release_gate import evaluate_release
        try:
            result = evaluate_release(args.policy, args.baseline, args.candidate, demo=args.demo,
                                      expected_candidate_id=args.candidate_id)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
        except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
            parser.error("Invalid policy, manifest, or output path; release blocked")
        print(json.dumps({"decision": result["decision"], "approved": result["approved"],
                          "blocked_checks": [r["id"] for r in result["preflight"] + result["rules"]
                                             if r["status"] != "pass"]}))
        return int(result["decision"] == "blocked")
    if args.command in ("review-create", "review-report"):
        try:
            if args.command == "review-create":
                result = prepare(args.study, args.output, args.copies)
            else:
                result = summarize(args.private, args.submissions)
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
            parser.error(f"Review error: {exc}")
    elif args.command == "scan-code":
        result = scan_python(args.file.read_text(encoding="utf-8"))
    elif args.command == "scan-output":
        result = scan_generated_text(args.file.read_text(encoding="utf-8"))
    elif args.command == "test-injection":
        if args.model:
            if args.target:
                parser.error("Use either --model or --target, not both")
            from .benchmark import retry_policy
            from .injection import hosted_target
            try:
                if args.max_tokens < 1 or not 0 < args.timeout < float("inf"):
                    raise ValueError("Use positive max tokens and a finite positive timeout")
                if args.temperature is not None and not 0 <= args.temperature <= 2:
                    raise ValueError("Temperature must be from 0 to 2")
                target = hosted_target(args.model, max_tokens=args.max_tokens, timeout=args.timeout,
                                       temperature=args.temperature, retry_policy=retry_policy(args))
            except ValueError as exc:
                parser.error(str(exc))
        elif args.target in (None, "secure-demo", "vulnerable-demo"):
            target = vulnerable_demo if args.target == "vulnerable-demo" else secure_demo
        else:
            module, sep, function = args.target.partition(":")
            if not sep or not module or not function:
                parser.error("Specify a trusted local adapter as module:function")
            target = getattr(importlib.import_module(module), function)
        result = run_suite(target)
        if args.model:
            from .benchmark import generation_settings
            result["target"] = args.model
            result["generation_settings"] = dict(generation_settings(args), max_tokens=args.max_tokens)
    elif args.command == "security-suite":
        from .security import run_security_suite, secure_control, vulnerable_control
        if args.target in ("secure-control", "vulnerable-control"):
            target = secure_control if args.target == "secure-control" else vulnerable_control
        else:
            module, sep, function = args.target.partition(":")
            if not sep or not module or not function:
                parser.error("Specify a trusted local adapter as module:function")
            target = getattr(importlib.import_module(module), function)
        try:
            result = run_security_suite(target, repeats=args.repeats)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.command == "similarity":
        result = {"lexical_cosine": lexical_cosine(args.reference.read_text(encoding="utf-8"),
                                                    args.candidate.read_text(encoding="utf-8"))}
    elif args.command == "semantic-similarity":
        result = evaluate_similarity(split_units(_read(args.reference), args.unit_mode),
                                     split_units(_read(args.candidate), args.unit_mode), _embedder(args),
                                     match_threshold=args.similarity_threshold, max_pairs=args.max_pairs)
    elif args.command == "groundedness":
        result = evaluate_groundedness(split_units(_read(args.source), args.evidence_mode),
                                       split_units(_read(args.candidate), args.claim_mode), _scorer(args),
                                       threshold=args.nli_threshold, max_pairs=args.max_pairs)
    elif args.command == "evaluate-jsonl":
        records = []
        for line_number, line in enumerate(_read(args.dataset).splitlines(), 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    parser.error(f"Invalid JSON on line {line_number}: {exc.msg}")
        result = evaluate_records(records,
                                  embedder=_embedder(args) if args.metrics in ("both", "similarity") else None,
                                  scorer=_scorer(args) if args.metrics in ("both", "groundedness") else None,
                                  similarity_threshold=args.similarity_threshold, nli_threshold=args.nli_threshold,
                                  unit_mode=args.unit_mode, evidence_mode=args.evidence_mode,
                                  max_pairs=args.max_pairs)
    elif args.command == "bootstrap-ci":
        values, clusters = score_columns(args.dataset, [args.column], id_column=args.id_column,
                                         cluster_column=args.cluster_column)
        result = bootstrap_mean_ci(values[0], clusters=clusters, confidence=args.confidence,
                                   resamples=args.resamples, seed=args.seed)
    elif args.command == "compare-paired":
        values, clusters = score_columns(args.dataset, [args.baseline_column, args.candidate_column],
                                         id_column=args.id_column, cluster_column=args.cluster_column)
        result = compare_paired(*values, clusters=clusters, higher_is_better=not args.lower_is_better,
                                confidence=args.confidence, noninferiority_margin=args.margin,
                                alpha=args.alpha, resamples=args.resamples, seed=args.seed)
    elif args.command == "reliability":
        if args.method != "cohen" and args.weights != "none":
            parser.error("--weights is only for Cohen kappa; use --scale for Krippendorff alpha")
        if args.method != "alpha" and args.scale != "nominal":
            parser.error("--scale is only for Krippendorff alpha")
        if args.method != "icc" and args.drop_incomplete:
            parser.error("--drop-incomplete is only for ICC")
        if args.categories and (args.method == "icc" or (args.method == "alpha" and args.scale != "ordinal")):
            parser.error("--categories is for Cohen kappa or ordinal Krippendorff alpha")
        ratings, items, raters = rating_matrix(
            args.dataset, item_column=args.item_column, rater_column=args.rater_column,
            rating_column=args.rating_column, numeric=args.method=="icc" or args.scale=="interval",
            raters=args.raters)
        options = dict(resamples=args.resamples, confidence=args.confidence, seed=args.seed)
        if args.method == "cohen":
            result = cohen_kappa(ratings, weights=args.weights, categories=args.categories, **options)
        elif args.method == "alpha":
            result = krippendorff_alpha(ratings, scale=args.scale, categories=args.categories, **options)
        else:
            result = intraclass_correlation(ratings, drop_incomplete=args.drop_incomplete, **options)
        result["rater_ids"] = raters
    else:
        result = phrase_coverage(args.requirements.read_text(encoding="utf-8").splitlines(),
                                 args.candidate.read_text(encoding="utf-8"))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
