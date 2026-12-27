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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="llm-eval")
    sub = parser.add_subparsers(dest="command", required=True)
    code = sub.add_parser("scan-code", help="Statically scan Python without execution")
    code.add_argument("file", type=Path)
    generated = sub.add_parser("scan-output", help="Scan Python blocks in an LLM answer")
    generated.add_argument("file", type=Path)
    inject = sub.add_parser("test-injection", help="Run synthetic adversarial cases")
    inject.add_argument("--target", default="secure-demo",
                        help="secure-demo, vulnerable-demo, or trusted local module:function")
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
    robust.add_argument("--perturb", nargs="+", choices=["preface", "linebreak"], default=[],
                        help="Add an instruction preface or move the final clause onto a new line")
    robust.set_defaults(prices=None)
    sr = sub.add_parser("semantic-robustness", help="Compare meaning across saved Core 100 trials")
    sr.add_argument("report", type=Path)
    sr.add_argument("--dataset", type=Path, required=True)
    sr.add_argument("--reviews", type=Path)
    sr.add_argument("--output", type=Path, required=True)
    sr.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    sr.add_argument("--embedding-revision")
    sr.add_argument("--local-files-only", action="store_true")
    sr.add_argument("--device", default="cpu")
    judge = sub.add_parser("judge", help="Score blind review pairs in both orders")
    judge.add_argument("private", type=Path)
    judge.add_argument("--model", required=True)
    judge.add_argument("--calibration", type=Path, help="Apply saved offsets alongside raw ratings")
    judge.add_argument("--output", type=Path, required=True)
    judge.add_argument("--timeout", type=float, default=180)
    judge.add_argument("--dry-run", action="store_true")
    cal = sub.add_parser("judge-calibrate", help="Fit and test judge scores against human packets")
    cal.add_argument("private", type=Path)
    cal.add_argument("report", type=Path)
    cal.add_argument("submissions", nargs="+", type=Path)
    cal.add_argument("--seed", type=int, default=42)
    cal.add_argument("--output", type=Path, required=True)
    panel = sub.add_parser("judge-panel", help="Compare live judges or aggregate paired reports")
    panel.add_argument("private", type=Path)
    source = panel.add_mutually_exclusive_group(required=True)
    source.add_argument("--judges", nargs="+")
    source.add_argument("--reports", type=Path, nargs="+")
    panel.add_argument("--weights", type=float, nargs="+")
    panel.add_argument("--output", type=Path, required=True, help="New output directory")
    panel.add_argument("--timeout", type=float, default=180)
    panel.add_argument("--dry-run", action="store_true")
    v2 = sub.add_parser("judge-v2", help="Compare five grading strategies against labeled answers")
    v2.add_argument("dataset", type=Path)
    source = v2.add_mutually_exclusive_group(required=True)
    source.add_argument("--models", nargs="+")
    source.add_argument("--logs", type=Path, nargs="+", help="Replay saved JSONL runs offline")
    source.add_argument("--policy-only", action="store_true", help="Score policy rows with optional local NLI")
    source.add_argument("--deterministic-only", action="store_true",
                        help="Grade all supported deterministic domains without inference")
    source.add_argument("--numeric-only", action="store_true",
                        help="Grade only the three numeric domains without a judge or encoder")
    v2.add_argument("--output", type=Path, required=True, help="New directory")
    v2.add_argument("--similarities", type=Path, help="Reuse frozen reference cosines")
    v2.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    v2.add_argument("--embedding-revision")
    v2.add_argument("--device", default="cpu")
    v2.add_argument("--local-files-only", action="store_true")
    v2.add_argument("--domain-aware", action="store_true",
                    help="Add deterministic grading with hybrid fallback for other domains")
    v2.add_argument("--policy-nli", type=Path, help="Local directory with quantized DeBERTa ONNX files")
    v2.add_argument("--policy-threshold", type=float, default=.8)
    v2.add_argument("--experimental-cutoff", type=float, help="Override the default 0.65 hybrid cutoff")
    v2.add_argument("--timeout", type=float, default=180)
    v2.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "judge-v2":
        from . import protocol
        try:
            return protocol.run(args, _embedder)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            parser.error(str(exc))
    if args.command == "judge-panel":
        from . import panel
        try:
            return panel.run(args)
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            parser.error(str(exc))
    if args.command in ("judge", "judge-calibrate"):
        from . import judge as judging
        try:
            return judging.run(args) if args.command == "judge" else judging.calibrate(args)
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            parser.error(str(exc))
    if args.command == "semantic-robustness":
        from .semantic_robustness import run
        try:
            return run(args, _embedder(args))
        except (ValueError, RuntimeError, OSError, KeyError, TypeError, IndexError, AttributeError) as exc:
            parser.error(str(exc))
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
        if args.target in ("secure-demo", "vulnerable-demo"):
            target = secure_demo if args.target == "secure-demo" else vulnerable_demo
        else:
            module, sep, function = args.target.partition(":")
            if not sep or not module or not function:
                parser.error("Specify a trusted local adapter as module:function")
            target = getattr(importlib.import_module(module), function)
        result = run_suite(target)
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
