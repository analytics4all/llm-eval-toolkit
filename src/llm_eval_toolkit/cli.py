"""Command-line entry points and explicit adapter loading."""
import argparse
import importlib
import json
from pathlib import Path
from .code_risk import scan_python, scan_generated_text
from .injection import run_suite, secure_demo, vulnerable_demo
from .quality import lexical_cosine, phrase_coverage
from .semantic import evaluate_similarity, split_units
from .groundedness import evaluate_groundedness
from .dataset import evaluate_records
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
    coverage = sub.add_parser("coverage", help="Required phrases, one per line")
    coverage.add_argument("requirements", type=Path)
    coverage.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    if args.command == "scan-code":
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
    else:
        result = phrase_coverage(args.requirements.read_text(encoding="utf-8").splitlines(),
                                 args.candidate.read_text(encoding="utf-8"))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
