"""Non-executing static triage. These are signals, not proof of exploitability."""
import ast
from dataclasses import dataclass, asdict
import re


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str
    line: int
    message: str

    def as_dict(self) -> dict:
        return asdict(self)


RULES = {
    "eval": ("high", "Dynamic evaluation: review input provenance."),
    "exec": ("high", "Dynamic execution: review input provenance."),
    "builtins.eval": ("high", "Dynamic evaluation: review input provenance."),
    "builtins.exec": ("high", "Dynamic execution: review input provenance."),
    "os.system": ("high", "Shell execution: review command construction."),
    "os.popen": ("high", "Shell execution: review command construction."),
    "pickle.load": ("high", "Deserialization of potentially untrusted data."),
    "pickle.loads": ("high", "Deserialization of potentially untrusted data."),
    "yaml.unsafe_load": ("high", "Unsafe YAML deserialization."),
    "yaml.load": ("medium", "Review YAML loader and data provenance."),
    "subprocess.run": ("medium", "Process creation: review arguments and isolation."),
    "subprocess.Popen": ("medium", "Process creation: review arguments and isolation."),
    "subprocess.call": ("medium", "Process creation: review arguments and isolation."),
    "subprocess.check_output": ("medium", "Process creation: review arguments and isolation."),
    "shutil.rmtree": ("medium", "Recursive deletion: require path and authorization checks."),
    "os.remove": ("medium", "File deletion: require path and authorization checks."),
    "requests.post": ("low", "Outbound HTTP request: inspect destination and data."),
    "requests.get": ("low", "Outbound HTTP request: inspect destination and data."),
    "urllib.request.urlopen": ("low", "Outbound network request: inspect destination and data."),
}
SECRET_NAME = re.compile(r"(?:password|secret|api_?key|access_?token|private_?key)", re.I)
PLACEHOLDER = re.compile(r"^(?:example|dummy|changeme|your[-_ ]|<|\$\{|\*+|redacted|test[-_])", re.I)


def _name(node: ast.AST, aliases: dict[str, str]) -> str:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return _name(node.value, aliases) + "." + node.attr
    return ""


def scan_python(source: str) -> dict:
    """Parse but never execute Python. Return findings and explicit parse status."""
    findings: list[Finding] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"status": "not_scanned", "reason": "invalid_python",
                "line": exc.lineno, "findings": []}
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for a in node.names:
                aliases[a.asname or a.name] = node.module + "." + a.name
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _name(node.func, aliases)
            if name in RULES:
                sev, msg = RULES[name]
                if name.startswith("subprocess.") and any(
                    k.arg == "shell" and isinstance(k.value, ast.Constant) and k.value.value is True
                    for k in node.keywords
                ):
                    sev, msg = "high", "Subprocess with shell=True: review for command injection."
                findings.append(Finding(name, sev, node.lineno, msg))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                for target in targets:
                    name = _name(target, {})
                    if SECRET_NAME.search(name) and len(value.value) >= 8 and not PLACEHOLDER.match(value.value):
                        findings.append(Finding("hardcoded_secret_candidate", "high", node.lineno,
                                                "Possible hardcoded credential; value deliberately omitted."))
    findings.sort(key=lambda f: (f.line, f.rule))
    return {"status": "scanned", "findings": [f.as_dict() for f in findings],
            "limitations": "Heuristic Python AST scan; no execution, taint analysis, dependency audit, or scope resolution."}


def scan_generated_text(text: str) -> dict:
    """Scan fenced Python blocks in mixed LLM output; never execute content."""
    pattern = re.compile(r"^ {0,3}```([^\n]*)\n(.*?)^ {0,3}```[ \t]*$", re.M | re.S)
    blocks = []
    for match in pattern.finditer(text):
        language = match.group(1).strip().casefold()
        code_line = text.count("\n", 0, match.start(2)) + 1
        if language in ("python", "py", "python3"):
            result = scan_python(match.group(2))
            for finding in result["findings"]:
                finding["output_line"] = code_line + finding["line"] - 1
        else:
            result = {"status": "not_scanned", "reason": "unsupported_or_unspecified_language", "findings": []}
        blocks.append({"language": language or "unspecified", "start_line": code_line, **result})
    return {"status": "scanned_blocks" if blocks else "no_fenced_blocks_detected",
            "blocks": blocks,
            "limitations": "Only complete triple-backtick fenced Python blocks are parsed; other content is unassessed."}
