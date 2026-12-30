"""Allowlisted evaluations of pinned source and user-captured outputs.

Remote code, package installers, model-suggested commands and downloaded MCP
launch configurations are never executed. The optional MCP connection is loaded
from a trusted, repository-bound server-side configuration.
"""
from collections import Counter, defaultdict
import json
from pathlib import PurePosixPath
import re
import time

from ..code_risk import scan_python
from ..structured import decode_json, validator

SETUP = {
    'repository': 'Add a repository URL so source-based checks can inspect actual files.',
    'workflow-adapter': 'A task-specific execution adapter and expected workflow are needed for this skill. Source inspection alone cannot run it.',
    'adversarial-adapter': 'Connect the actual application to a task-specific adversarial harness. The bundled inventory controls do not test this repository.',
    'mcp-connection': 'Register a trusted local MCP contract for this repository in the server connections file. Downloaded server commands are never launched automatically.',
    'records': 'Add captured application outputs as JSON or JSONL records with id and candidate fields.',
    'expectations': 'Add a reviewed reference or structured expected fields to each captured output record.',
    'schema': 'Add the expected output JSON Schema using the schema file picker.',
    'source': 'Add authoritative source text to every record for groundedness checks.',
    'repeated-records': 'Add at least two output records with the same group_id to compare repeated runs.',
    'semantic-model': "Install the semantic extra (pip install -e '.[semantic]') and use cached weights, or enable model downloads for this run.",
}


def parse_records(text):
    if not text or not text.strip():
        return []
    if len(text) > 2 * 1024 * 1024:
        raise ValueError('Captured outputs exceed the 2 MB limit.')
    if text.lstrip().startswith('['):
        rows = decode_json(text)
    else:
        rows = [decode_json(line) for line in text.splitlines() if line.strip()]
    if not isinstance(rows, list) or not 0 < len(rows) <= 300:
        raise ValueError('Use a JSON array or JSONL with 1–300 captured output records.')
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get('id'), str) or not row['id'].strip()
                or len(row['id']) > 200 or row['id'] in seen or 'candidate' not in row
                or not isinstance(row['candidate'], (str, dict, list))):
            raise ValueError('Each record needs a unique string id and a candidate containing text or JSON.')
        if 'source' in row and not (isinstance(row['source'], str) or
                isinstance(row['source'], list) and all(isinstance(v, str) for v in row['source'])):
            raise ValueError('Source evidence must be text or a list of text passages.')
        if 'expected' in row and (not isinstance(row['expected'], dict) or not row['expected']):
            raise ValueError('Expected fields must be a nonempty JSON object. Use reference for an exact text expectation.')
        if 'group_id' in row and (not isinstance(row['group_id'], str) or not row['group_id'].strip()):
            raise ValueError('group_id must be a nonempty string.')
        seen.add(row['id'])
    return rows


def prepare_inputs(records_text='', schema_text=''):
    rows = parse_records(records_text)
    schema = decode_json(schema_text) if schema_text.strip() else None
    if schema is not None:
        validator(schema)
    return rows, schema


def missing_requirements(test, rows, schema, snapshot):
    missing = []
    for need in test['needs']:
        if need == 'repository':
            if snapshot.description_only:
                missing.append(need)
        elif need == 'records':
            if not rows:
                missing.append(need)
        elif need == 'expectations':
            if not rows or any('reference' not in r and 'expected' not in r for r in rows):
                missing.append(need)
        elif need == 'source':
            if not rows or any(not r.get('source') for r in rows):
                missing.append(need)
        elif need == 'schema':
            if schema is None:
                missing.append(need)
        elif need == 'repeated-records':
            counts = Counter(r.get('group_id') for r in rows if r.get('group_id'))
            if not counts or max(counts.values()) < 2:
                missing.append(need)
        elif need == 'semantic-model':
            # Availability/cached-weight errors are detected when the chosen
            # evaluator is instantiated, not inferred from installed packages.
            continue
        else:
            missing.append(need)
    return missing


def _result(status, summary, details=()):
    return {'status': status, 'summary': summary, 'details': list(details)}


def _readiness(snapshot, analysis):
    details = [{'message': note} for note in analysis['runtime_notes']]
    fixtures = []
    for path, text in snapshot.files.items():
        if not ('test' in path.lower() and path.endswith(('.json', '.jsonl'))):
            continue
        try:
            data = decode_json(text) if path.endswith('.json') else [decode_json(s) for s in text.splitlines() if s.strip()]
            if isinstance(data, list):
                fixtures.append({'path': path, 'case_count': len(data)})
        except ValueError:
            details.append({'path': path, 'message': 'Fixture data could not be decoded as strict JSON.'})
    details.extend(fixtures)
    details.append({'message': f'{len(snapshot.files)} source files inspected at the recorded commit. No application code was executed.'})
    return _result('review', 'Repository inventory completed. Runtime behavior still needs application evidence.', details)


def _python(snapshot):
    details, unscanned = [], 0
    for path, source in snapshot.files.items():
        if not path.endswith('.py'):
            continue
        result = scan_python(source)
        if result['status'] != 'scanned':
            unscanned += 1
            details.append({'path': path, 'line': result.get('line'), 'message': 'Python could not be parsed by this interpreter.'})
        details.extend({'path': path, **f} for f in result['findings'])
    count = sum(p.endswith('.py') for p in snapshot.files)
    return _result('review' if details or snapshot.omitted else 'pass',
                   f'{count} Python files reviewed; {len(details)} signals; {unscanned} parse failures. This is heuristic triage, not a security audit.', details)


def _browser(snapshot):
    details = []
    patterns = [(r'\.innerHTML\s*=|insertAdjacentHTML\(', 'HTML insertion sink: check whether untrusted content is escaped.'),
                (r'\beval\(|new Function\(', 'Dynamic JavaScript execution: inspect input provenance.'),
                (r'window\.claude|claude\?\.use', 'Claude artifact integration: standalone HTML cannot access this runtime.')]
    for path, text in snapshot.files.items():
        if not path.endswith(('.html', '.js', '.jsx', '.tsx')):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            for pattern, message in patterns:
                if re.search(pattern, line):
                    details.append({'path': path, 'line': number, 'message': message})
    return _result('review' if details or snapshot.omitted else 'pass',
                   f'{len(details)} browser boundary signals found. Signals require review and do not establish vulnerabilities.', details)


def _skill_manifest(snapshot):
    details = []
    for path, text in snapshot.files.items():
        if PurePosixPath(path).name != 'SKILL.md':
            continue
        checks = {}
        front = re.match(r'\A---\s*\n(.*?)\n---\s*\n(.*)', text, re.S)
        checks['frontmatter'] = bool(front)
        if front:
            metadata, instructions = front.groups()
            name = re.search(r'^name:\s*(.+?)\s*$', metadata, re.M)
            description = re.search(r'^description:\s*(.+?)\s*$', metadata, re.M)
            checks['name'] = bool(name and name[1].strip('"\' '))
            checks['description'] = bool(description and description[1].strip('"\' '))
            checks['instructions'] = bool(instructions.strip())
            missing_links = []
            for link in re.findall(r'\]\(([^)\s]+)\)', instructions):
                if re.match(r'[a-z]+:|#|/', link, re.I):
                    continue
                base = list(PurePosixPath(path).parent.parts)
                for part in link.split('#', 1)[0].split('/'):
                    if part == '..':
                        if base:
                            base.pop()
                    elif part and part != '.':
                        base.append(part)
                target = '/'.join(base)
                if target not in snapshot.files:
                    missing_links.append(target)
            checks['local_references'] = not missing_links
            if missing_links:
                details.append({'path': path, 'message': 'Referenced files were not present in the inspected snapshot.', 'references': missing_links[:20]})
        details.append({'path': path, 'checks': checks})
    passed = bool(details) and all(all(d.get('checks', {'reference': False}).values()) for d in details)
    status = 'pass' if passed else 'review' if snapshot.omitted else 'fail'
    return _result(status, 'Skill metadata and instruction references checked. Workflow execution was not assessed.', details)


def _mcp_surface(snapshot):
    details = []
    signals = {'transport': r'\bstdio\b|streamable[-_ ]http|\.run\(',
               'tools': r'@.*\.tool\(|tools/list|list_tools|registerTool',
               'schemas': r'inputSchema|outputSchema|jsonschema|z\.object|->\s*(dict|str|int)',
               'authorization': r'\bauth\b|authorization|token_verifier|required_scopes'}
    for name, pattern in signals.items():
        found = []
        for path, text in snapshot.files.items():
            if PurePosixPath(path).suffix not in ('.py', '.js', '.ts', '.json'):
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if re.search(pattern, line, re.I):
                    found.append({'path': path, 'line': number})
                    break
        details.append({'signal': name, 'observed': bool(found), 'evidence': found[:5]})
    return _result('review', 'MCP implementation signals inventoried. Source markers do not verify protocol or authorization behavior.', details)


def _candidate(value):
    return decode_json(value) if isinstance(value, str) else value


def _subset(actual, expected):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(k in actual and _subset(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(_subset(a, b) for a, b in zip(actual, expected))
    return type(actual) is type(expected) and actual == expected


def _outcomes(rows):
    details = []
    for row in rows:
        try:
            ok = (bool(row['expected']) and _subset(_candidate(row['candidate']), row['expected']) if 'expected' in row else
                  type(row['candidate']) is type(row['reference']) and row['candidate'] == row['reference'])
        except ValueError:
            ok = False
        details.append({'case_id': row['id'], 'passed': ok})
    return _result('pass' if all(d['passed'] for d in details) else 'fail',
                   f"{sum(d['passed'] for d in details)} of {len(details)} captured outputs matched reviewed expectations.", details)


def _schema(rows, schema):
    check = validator(schema)
    details = []
    for row in rows:
        try:
            ok = check.is_valid(_candidate(row['candidate']))
        except ValueError:
            ok = False
        details.append({'case_id': row['id'], 'passed': ok})
    return _result('pass' if all(d['passed'] for d in details) else 'fail',
                   f"{sum(d['passed'] for d in details)} of {len(details)} responses matched the supplied schema.", details)


def _repeatability(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get('group_id'):
            groups[row['group_id']].append(json.dumps(row['candidate'], sort_keys=True, ensure_ascii=False))
    details = []
    for group, values in groups.items():
        if len(values) < 2:
            continue
        counts = Counter(values)
        pairs = len(values) * (len(values) - 1) // 2
        agreement = sum(c * (c - 1) // 2 for c in counts.values()) / pairs
        details.append({'group_id': group, 'runs': len(values), 'exact_agreement': agreement})
    return _result('pass' if all(d['exact_agreement'] == 1 for d in details) else 'review',
                   'Exact output consistency measured. Agreement does not establish correctness.', details)


def _groundedness(rows, allow_downloads):
    from ..models import TransformersNLIScorer
    from ..dataset import evaluate_records
    try:
        scorer = TransformersNLIScorer(local_files_only=not allow_downloads)
    except (ImportError, RuntimeError, OSError, ValueError):
        return _result('needs_setup', SETUP['semantic-model'])
    records = []
    for row in rows:
        candidate = row['candidate']
        if isinstance(candidate, dict):
            return _result('needs_setup', 'For groundedness, provide candidate factual claims as text or a list of strings, rather than an entire response object.')
        records.append({'id': row['id'], 'candidate': candidate, 'source': row['source']})
    result = evaluate_records(records, scorer=scorer)
    summary = result['summary']['groundedness']
    # NLI is a review aid, not a universal correctness threshold or safety gate.
    return _result('review', 'Local NLI evidence review completed; inspect unsupported and contradictory claims.',
                   [{'metrics': summary}, *result['records']])


def run_test(ident, snapshot, analysis, rows, schema, *, allow_downloads=False, connection=None):
    test = next((r for r in analysis['recommendations'] if r['id'] == ident), None)
    if test is None:
        raise ValueError('Select only tests from this repository’s recommendations.')
    missing = missing_requirements(test, rows, schema, snapshot)
    if missing:
        return _result('needs_setup', 'This test needs additional inputs or a target connection.',
                       [{'requirement': item, 'message': SETUP[item]} for item in missing])
    if ident == 'readiness':
        return _readiness(snapshot, analysis)
    if ident == 'python-risk':
        return _python(snapshot)
    if ident == 'browser-boundaries':
        return _browser(snapshot)
    if ident == 'skill-manifest':
        return _skill_manifest(snapshot)
    if ident == 'mcp-surface':
        return _mcp_surface(snapshot)
    if ident == 'outcomes':
        return _outcomes(rows)
    if ident == 'output-schema':
        return _schema(rows, schema)
    if ident == 'repeatability':
        return _repeatability(rows)
    if ident == 'groundedness':
        return _groundedness(rows, allow_downloads)
    if ident == 'mcp-protocol' and connection:
        from ..mcp_server import load_server_contract, run_mcp_server_suite
        result = run_mcp_server_suite(load_server_contract(connection['mcp_contract']))
        status = ('pass' if result['passed'] else 'fail' if result['summary']['fail'] else
                  'error' if result['summary']['error'] else 'needs_setup')
        return _result(status, 'Target MCP contract evaluated. Unassessed protocol fault checks remain visible.', [result])
    return _result('needs_setup', 'No target-specific execution adapter is registered for this test.')


def execute_selected(snapshot, analysis, selected, *, records=None, schema=None,
                     allow_downloads=False, connection=None, progress=None, application_capture=None):
    known = {r['id'] for r in analysis['recommendations']}
    if not selected or len(selected) != len(set(selected)) or not set(selected) <= known:
        raise ValueError('Choose a nonempty set of distinct recommended tests.')
    results = []
    for ident in selected:
        started = time.monotonic()
        try:
            from .integrations.resume_match import DYNAMIC, evaluate_capture
            if application_capture is not None and ident in DYNAMIC:
                result = evaluate_capture(ident, application_capture, snapshot, allow_downloads=allow_downloads)
            else:
                result = run_test(ident, snapshot, analysis, records or [], schema,
                                  allow_downloads=allow_downloads, connection=connection)
        except Exception:
            result = _result('error', 'The evaluator could not complete this check. Check input formats and installed evaluation dependencies.')
        row = {'id': ident, 'title': next(t['title'] for t in analysis['recommendations'] if t['id'] == ident),
               **result, 'elapsed_ms': round((time.monotonic() - started) * 1000, 2)}
        results.append(row)
        if progress:
            progress(list(results))
    counts = Counter(r['status'] for r in results)
    return {'format': 'workbench-v1', 'repository': analysis['repository'], 'types': analysis['types'],
            'focus': analysis['focus'], 'planner': analysis['planner'], 'selected': list(selected),
            'approved': False, 'results': results,
            'summary': {s: counts[s] for s in ('pass', 'fail', 'review', 'needs_setup', 'error')},
            'limitations': ['Static results cover inspected source only.',
                            'Application behavior is assessed only when target outputs or a trusted connection are supplied.']}
