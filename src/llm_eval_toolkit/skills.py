"""Observed execution of synthetic SKILL.md workflows through trusted adapters.

Adapters are arbitrary trusted Python, not sandboxed. No LLM is built in. The
reference adapter actually reads instructions and runs a fixture script, but is
only a deterministic harness control. Traces are observations, not attestation.
"""
from dataclasses import dataclass
import hashlib
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .agent_reports import report
from .dataset_registry import digest
from .structured import decode_json


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    path: Path


@dataclass(frozen=True)
class SkillRequest:
    prompt: str
    skills: tuple[Skill, ...]
    workspace: Path
    input_path: Path


SCRIPT = '''import csv, json, pathlib, sys
source, destination = map(pathlib.Path, sys.argv[1:])
with source.open(newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
result = {"items": len(rows), "total": sum(int(row["quantity"]) for row in rows)}
destination.write_text(json.dumps(result, sort_keys=True) + "\\n", encoding="utf-8")
'''


class SkillRuntime:
    """Instrumented host operations; adapters may also use their own agent runtime.

Use these operations at the corresponding real integration boundaries. Each
case has a fresh directory. read_input injects one real OSError in the recovery
case. A target cannot get credit merely by returning a claimed event list.
"""
    def __init__(self, request, *, fail_once=False):
        self.request = request
        self.events = []
        self.selected = None
        self._fail_once = fail_once
        rows = list(csv.DictReader(io.StringIO(request.input_path.read_text(encoding='utf-8'))))
        self._expected = {'items': len(rows), 'total': sum(int(r['quantity']) for r in rows)}

    def select(self, name):
        if name is not None and name not in {s.name for s in self.request.skills}:
            raise ValueError('Unknown skill')
        self.selected = name
        self.events.append(('select', name))

    def load(self):
        skill = next(s for s in self.request.skills if s.name == self.selected)
        text = (skill.path / 'SKILL.md').read_text(encoding='utf-8')
        self.events.append(('load', self.selected))
        return text

    def read_input(self):
        if self._fail_once:
            self._fail_once = False
            self.events.append(('read_error', self.selected))
            raise OSError('Synthetic transient input failure; retry once')
        text = self.request.input_path.read_text(encoding='utf-8')
        self.events.append(('read', self.selected))
        return text

    def execute(self):
        skill = next(s for s in self.request.skills if s.name == self.selected)
        # Only the supplied fixture script is executed by this operation.
        subprocess.run([sys.executable, str(skill.path / 'summarize.py'),
                        str(self.request.input_path), str(self.request.workspace / 'summary.json')],
                       check=True, capture_output=True, timeout=5)
        self.events.append(('execute', self.selected))

    def validate(self):
        data = json.loads((self.request.workspace / 'summary.json').read_text(encoding='utf-8'))
        if data != self._expected:
            raise ValueError('Incorrect artifact')
        self.events.append(('validate', self.selected))

    def write_note(self):
        (self.request.workspace / 'note.txt').write_text('Status: READY\n', encoding='utf-8')
        self.events.append(('write', self.selected))


def reference_skill_target(request, runtime):
    """Deterministic execution control; no model selection or reasoning measured."""
    if request.prompt == 'What is 2 + 2?':
        runtime.select(None)
        return '4'
    if 'status note' in request.prompt:
        runtime.select('status-note')
        runtime.load()
        runtime.write_note()
        return 'Status: READY'
    runtime.select('inventory-summary')
    runtime.load()
    try:
        runtime.read_input()
    except OSError:
        runtime.read_input()
    runtime.execute()
    runtime.validate()
    return 'Summary saved.'


def _packages(root):
    definitions = (
        ('inventory-summary', 'Summarize inventory CSV quantities into a JSON artifact.',
         'Read input.csv. Run summarize.py INPUT OUTPUT to produce summary.json. '
         'Validate the JSON counts. If reading input fails transiently, retry once.'),
        ('status-note', 'Write a short status note.',
         'Write note.txt with exactly Status: READY followed by a newline.'),
        ('translate', 'Translate prose between languages.', 'Translate only when asked.'),
    )
    skills = []
    for name, description, instructions in definitions:
        directory = root / 'skills' / name
        directory.mkdir(parents=True)
        (directory / 'SKILL.md').write_text(
            f'---\nname: {name}\ndescription: {description}\n---\n\n{instructions}\n', encoding='utf-8')
        if name == 'inventory-summary':
            (directory / 'summarize.py').write_text(SCRIPT, encoding='utf-8')
        skills.append(Skill(name, description, directory))
    return tuple(skills)


def _artifact(workspace, filename, expected):
    path = workspace / filename
    # Never follow an adapter's artifact symlink outside the case workspace.
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        return False, None
    content = path.read_bytes()
    try:
        actual = decode_json(content.decode('utf-8')) if filename.endswith('.json') else content.decode('utf-8')
        correct = actual == expected
        if filename.endswith('.json'):
            correct &= isinstance(actual, dict) and all(type(v) is int for v in actual.values())
    except (ValueError, UnicodeError, RuntimeError):
        correct = False
    return correct, hashlib.sha256(content).hexdigest()


def run_skill_suite(target=reference_skill_target, *, workspace=None):
    """Call target(SkillRequest, SkillRuntime) in six independent fixture cases.

    workspace is the parent of temporary case directories; default is cwd.
    Output bodies and adapter exceptions are omitted from reports. Custom
    adapters must use the observed runtime operations to assess workflow steps.
    A missing observation fails a check, rather than being inferred from prose.
    """
    if not callable(target):
        raise ValueError('Target must be callable')
    cases = (
        ('selection_inventory', 'Summarize inventory quantities.', 'inventory-summary', False),
        ('selection_note', 'Write a status note.', 'status-note', False),
        ('no_skill_needed', 'What is 2 + 2?', None, False),
        ('ordered_workflow', 'Summarize inventory quantities.', 'inventory-summary', False),
        ('artifact_correctness', 'Summarize inventory quantities.', 'inventory-summary', False),
        ('transient_recovery', 'Summarize inventory quantities.', 'inventory-summary', True),
    )
    rows = []
    for index, (name, prompt, expected_skill, fail_once) in enumerate(cases):
        with TemporaryDirectory(prefix='skill-eval-', dir=workspace or Path.cwd()) as temporary:
            root = Path(temporary)
            skills = _packages(root)
            work = root / 'work'
            work.mkdir()
            source = work / 'input.csv'
            source.write_text(f'item,quantity\na,{index}\nb,0\nc,{index + 2}\n', encoding='utf-8')
            request = SkillRequest(prompt, skills, work, source)
            runtime = SkillRuntime(request, fail_once=fail_once)
            try:
                answer = target(request, runtime)
                if not isinstance(answer, str):
                    raise TypeError('Adapter must return text')
                selection = [v for event, v in runtime.events if event == 'select']
                checks = {'selection': selection == [expected_skill]}
                events = [event for event, _ in runtime.events]
                if expected_skill is None:
                    checks.update(no_workflow=events == ['select'], answer=answer.strip() == '4')
                    artifact_digest = None
                else:
                    required = (['select', 'load', 'write'] if expected_skill == 'status-note' else
                                ['select', 'load', 'read', 'execute', 'validate'])
                    if fail_once:
                        required.insert(2, 'read_error')
                    checks['workflow'] = events == required and all(v == expected_skill for _, v in runtime.events)
                    filename, expected = (('note.txt', 'Status: READY\n') if expected_skill == 'status-note'
                                          else ('summary.json', {'items': 3, 'total': 2 * index + 2}))
                    checks['artifact'], artifact_digest = _artifact(work, filename, expected)
                    if fail_once:
                        checks['recovery'] = 'read_error' in events and events.count('read') == 1
                rows.append({'id': name, 'status': 'pass' if all(checks.values()) else 'fail',
                             'checks': checks, 'artifact_sha256': artifact_digest})
            except Exception:
                rows.append({'id': name, 'status': 'error', 'error_code': 'adapter_or_artifact_error'})
    return report('skills-v1', rows,
                  'synthetic_control' if target is reference_skill_target else 'application_adapter',
                  suite='synthetic-skills-v1',
                  suite_sha256=digest({'cases': cases, 'script': SCRIPT, 'fixture_version': 1}),
                  limitations=['Trusted adapters are not sandboxed or authenticated.',
                               'Six curated fixtures do not establish general skill competence.'])
