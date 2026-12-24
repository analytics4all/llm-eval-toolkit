"""Command-line entry points and explicit adapter loading."""
import argparse
import importlib
import json
from pathlib import Path
from .code_risk import scan_python, scan_generated_text
from .injection import run_suite, secure_demo, vulnerable_demo
from .quality import lexical_cosine, phrase_coverage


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
    else:
        result = phrase_coverage(args.requirements.read_text(encoding="utf-8").splitlines(),
                                 args.candidate.read_text(encoding="utf-8"))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
