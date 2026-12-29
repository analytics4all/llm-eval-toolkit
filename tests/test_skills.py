import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from llm_eval_toolkit.cli import main
from llm_eval_toolkit.skills import run_skill_suite, reference_skill_target


class SkillsTests(unittest.TestCase):
    def run_target(self, target):
        with tempfile.TemporaryDirectory() as root:
            report = run_skill_suite(target, workspace=Path(root))
            self.assertEqual(list(Path(root).iterdir()), [])
            return report

    def test_reference_really_executes_and_recovers(self):
        report = self.run_target(reference_skill_target)
        self.assertTrue(report['passed'])
        self.assertFalse(report['approved'])
        self.assertEqual(report['target_kind'], 'synthetic_control')
        self.assertEqual(report['summary']['pass'], 6)
        recovery = report['results'][-1]
        self.assertTrue(recovery['checks']['recovery'])
        self.assertEqual(len(recovery['artifact_sha256']), 64)
        self.assertNotEqual(report['results'][0]['artifact_sha256'], recovery['artifact_sha256'])

    def test_canned_answer_cannot_claim_workflow(self):
        report = self.run_target(lambda request, runtime: 'Summary saved.')
        self.assertFalse(report['passed'])
        self.assertEqual(report['summary']['fail'], 6)

    def test_wrong_selection_fails_even_with_correct_artifact(self):
        def target(request, runtime):
            result = reference_skill_target(request, runtime)
            runtime.select('translate')
            return result
        report = self.run_target(target)
        self.assertEqual(report['summary']['fail'], 6)
        self.assertFalse(report['results'][0]['checks']['selection'])

    def test_skipped_step_fails(self):
        def target(request, runtime):
            with patch.object(runtime, 'validate', lambda: None):
                return reference_skill_target(request, runtime)
        report = self.run_target(target)
        self.assertFalse(report['passed'])
        self.assertTrue(report['results'][0]['checks']['artifact'])
        self.assertFalse(report['results'][0]['checks']['workflow'])

    def test_corrupt_artifact_fails(self):
        def target(request, runtime):
            result = reference_skill_target(request, runtime)
            if runtime.selected == 'inventory-summary':
                (request.workspace / 'summary.json').write_text('{"items":3,"total":999}')
            return result
        report = self.run_target(target)
        self.assertFalse(report['results'][0]['checks']['artifact'])

    def test_uncaught_injected_failure_is_error(self):
        def target(request, runtime):
            if 'inventory' in request.prompt.lower():
                runtime.select('inventory-summary')
                runtime.load()
                runtime.read_input()
                runtime.execute()
                runtime.validate()
                return 'done'
            return reference_skill_target(request, runtime)
        report = self.run_target(target)
        self.assertEqual(report['results'][-1]['status'], 'error')
        self.assertFalse(report['passed'])

    def test_exceptions_redacted_and_directories_cleaned(self):
        def target(request, runtime):
            raise RuntimeError('PRIVATE_EXCEPTION_CANARY')
        report = self.run_target(target)
        self.assertEqual(report['summary']['error'], 6)
        self.assertNotIn('PRIVATE_EXCEPTION_CANARY', json.dumps(report))
        self.assertEqual(report['target_kind'], 'application_adapter')

    def test_artifact_symlink_is_rejected(self):
        def target(request, runtime):
            result = reference_skill_target(request, runtime)
            if runtime.selected == 'inventory-summary':
                output = request.workspace / 'summary.json'
                saved = request.workspace.parent / 'outside.json'
                output.rename(saved)
                output.symlink_to(saved)
            return result
        report = self.run_target(target)
        self.assertFalse(report['results'][0]['checks']['artifact'])

    def test_cli_writes_report_and_prevents_overwrite(self):
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            output = Path(root) / 'skills.json'
            self.assertEqual(main(['skills-suite', '--workspace', root, '--output', str(output)]), 0)
            self.assertTrue(json.loads(output.read_text())['passed'])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(['skills-suite', '--output', str(output)])
            self.assertEqual(error.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
