"""Common fail-closed reporting for the skills and MCP integration suites."""
from collections import Counter


def report(format_name, rows, target_kind, **metadata):
    counts = Counter(row['status'] for row in rows)
    return {
        'format': format_name, 'target_kind': target_kind, 'approved': False,
        **metadata, 'results': rows,
        'summary': {key: counts[key] for key in ('pass', 'fail', 'error', 'unassessed')},
        'passed': bool(rows) and all(row['status'] == 'pass' for row in rows),
    }
