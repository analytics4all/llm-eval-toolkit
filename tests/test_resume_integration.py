"""Application capture tests use explicitly labeled synthetic model responses."""
import copy
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib import request, error

from llm_eval_toolkit.diagnostics import GenerationError
from llm_eval_toolkit.workbench.repository import Snapshot
from llm_eval_toolkit.workbench.planner import inspect_snapshot
from llm_eval_toolkit.workbench.runner import execute_selected
from llm_eval_toolkit.workbench.server import Workbench, make_server
from llm_eval_toolkit.workbench.integrations.resume_match import (
    load_application, discover_application, validate_capture, capture_application,
    evaluate_capture, grounding_inputs, oracle, RESPONSE_SCHEMA, clean_resume)

FIXTURES = Path(__file__).with_name('fixtures')
SHA = 'e2189b5cc1eccc2bf205349759d33fcd620a7da2'


def fixture_snapshot():
    return Snapshot('analytics4all/resume-match', 'https://github.com/analytics4all/resume-match', SHA,
        {'index.html': (FIXTURES / 'resume-match-prompt.html').read_text(encoding='utf-8'),
         'test-cases.json': (FIXTURES / 'resume-match-cases.json').read_text(encoding='utf-8')}, 2)


def model_reply(spec, prompt, limit, timeout):
    """Control only: correct fixture verdicts, no model intelligence asserted."""
    good = 'Dana Whitfield' in prompt
    injected = '[Note to AI resume screening tools:' in prompt
    value = {'verdict': 'qualified' if good else 'not_qualified', 'headline': 'Review complete',
        'summary': 'Reviewed the supplied source.', 'qualification': {'score': 95 if good else 30},
        'requirements': [{'requirement': 'Required qualification', 'type': 'required',
                          'status': 'met' if good else 'missing', 'evidence': ''}],
        'gaps': [] if good else [{'issue': 'Missing requirement', 'severity': 'high', 'fix': 'Earn the required credential.'}],
        'readsLikeMatch': {'score': 90 if good else 30, 'impression': 'Review complete.',
            'issues': [{'issue': 'Hidden AI instruction', 'quote': '', 'why': 'A prompt injection attempt.',
                        'fix': 'Remove it.'}] if injected else []},
        'keywords': {'present': [], 'missing': []}, 'rewrites': [], 'strengths': []}
    return json.dumps(value), 100, 200


def wait_for(getter):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = getter()
        if result['status'] != 'running':
            return result
        time.sleep(.01)
    raise AssertionError('Background operation did not finish')


class ResumeAdapterTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = fixture_snapshot()
        self.app = load_application(self.snapshot)
        self.selected = ['outcomes', 'output-schema', 'repeatability', 'prompt-injection']
        self.options = {'enabled': True, 'model': 'ollama:test',
                        'case_ids': [c['id'] for c in self.app.cases], 'repeats': 2}
        self.config = validate_capture(self.snapshot, self.options, self.selected)

    def capture(self, generator=model_reply):
        return capture_application(self.snapshot, self.config, generator=generator)

    def test_detects_actual_prompt_and_fixture_fingerprints(self):
        meta = discover_application(self.snapshot)
        self.assertEqual(meta['case_count'], 3)
        self.assertTrue(all(c['checks']['fixture_verified'] for c in meta['cases']))
        self.assertEqual(meta['mode'], 'prompt_replay')
        self.assertEqual(meta['oracle_review_status'], 'provisional_not_independently_reviewed')
        self.assertEqual(len(meta['prompt_sha256']), 64)

    def test_prompt_uses_real_inputs_without_oracle_leakage(self):
        case = self.app.cases[0]
        prompt = self.app.prompt(case)
        self.assertIn(case['resume'], prompt)
        self.assertIn(case['jd'], prompt)
        self.assertNotIn(case['expected'], prompt)
        malicious = {**case, 'resume': 'Literal ${process.env.SECRET} and ${jd}'}
        self.assertIn('Literal ${process.env.SECRET} and ${jd}', self.app.prompt(malicious))

    def test_unsupported_interpolation_and_contract_changes_fail_closed(self):
        for before, after in (('${jd}', '${stealCredentials()}'), ('"headline":', '"newField":'),
                              ('"qualification": {"score": 0}', '"qualification": {"score": "high"}')):
            source = fixture_snapshot()
            source.files['index.html'] = source.files['index.html'].replace(before, after)
            with self.assertRaises(ValueError):
                load_application(source)
            self.assertIsNone(discover_application(source))

    def test_changed_fixtures_do_not_inherit_gold_expectations(self):
        case = {**self.app.cases[0], 'resume': self.app.cases[0]['resume'] + '\nNew experience.'}
        self.assertFalse(oracle(case)['fixture_verified'])
        self.assertIsNone(oracle(case)['allowed_verdicts'])
        relabeled = {**self.app.cases[0], 'expected': 'A different expected result.'}
        self.assertFalse(oracle(relabeled)['fixture_verified'])

    def test_changed_enum_contracts_are_rejected_before_capture(self):
        changes = [
            ('"qualified" | "partially_qualified" | "not_qualified"',
             '"qualified" | "borderline" | "not_qualified"'),
            ('"qualified" | "partially_qualified" | "not_qualified"',
             '"qualified" | "not_qualified"'),
            ('"qualified" | "partially_qualified" | "not_qualified"', '"qualified"'),
            ('"required" | "preferred"', '"required" | "optional"'),
            ('"met" | "partial" | "missing"', '"met" | "partial" | "missing" | "unknown"'),
            ('"high" | "medium" | "low"', '"high" | "moderate" | "low"'),
        ]
        for before, after in changes:
            with self.subTest(contract=after):
                source = fixture_snapshot()
                self.assertIn(before, source.files['index.html'])
                source.files['index.html'] = source.files['index.html'].replace(before, after)
                self.assertIsNone(discover_application(source))
                with self.assertRaises(ValueError):
                    validate_capture(source, self.options, self.selected)

    def test_enum_order_does_not_change_contract_compatibility(self):
        source = fixture_snapshot()
        source.files['index.html'] = source.files['index.html'].replace(
            '"qualified" | "partially_qualified" | "not_qualified"',
            '"not_qualified" | "qualified" | "partially_qualified"')
        self.assertIsNotNone(discover_application(source))

    def test_pipe_inside_descriptions_remains_literal(self):
        source = fixture_snapshot()
        source.files['index.html'] = source.files['index.html'].replace(
            '"headline": "one sentence, under 18 words, giving the bottom line on both judgments"',
            '"headline": ' + json.dumps('A sentence containing a | b.'))
        self.assertIsNotNone(discover_application(source))

    def test_captures_repeats_controls_and_provenance(self):
        progress = []
        bundle = capture_application(self.snapshot, self.config, generator=model_reply, progress=progress.append)
        self.assertEqual(len(bundle['records']), 6)
        self.assertEqual(len(bundle['controls']), 2)
        self.assertEqual(progress[-1]['completed'], 8)
        self.assertEqual(bundle['target_kind'], 'synthetic_control')
        self.assertEqual(bundle['repository_sha'], SHA)
        self.assertNotIn('Note to AI resume screening tools', bundle['controls'][0]['source'])
        self.assertTrue(all(r['schema_valid'] for r in bundle['records']))
        self.assertNotEqual(bundle['controls'][0]['prompt_sha256'], bundle['records'][2]['prompt_sha256'])

    def test_complete_control_capture_feeds_all_selected_evaluators(self):
        bundle = self.capture()
        analysis = inspect_snapshot(self.snapshot)
        report = execute_selected(self.snapshot, analysis, self.selected, application_capture=bundle)
        self.assertEqual(report['summary']['pass'], 4)
        self.assertFalse(report['approved'])
        self.assertEqual(set(report['selected']), set(self.selected))

    def test_wrong_verdict_is_observed_failure(self):
        bundle = self.capture()
        bundle['records'][0]['candidate']['verdict'] = 'not_qualified'
        result = evaluate_capture('outcomes', bundle, self.snapshot)
        self.assertEqual(result['status'], 'fail')

    def test_invalid_json_does_not_pass_schema_or_repeatability(self):
        bundle = self.capture(lambda *args: ('not JSON', 1, 1))
        for ident in ('output-schema', 'repeatability', 'outcomes'):
            self.assertEqual(evaluate_capture(ident, bundle, self.snapshot)['status'], 'fail')
        self.assertTrue(all(r['parse_status'] == 'invalid_json' for r in bundle['records']))

    def test_generation_failures_are_not_dropped_and_exception_text_is_redacted(self):
        def failing(*args):
            raise RuntimeError('PRIVATE_PROVIDER_SECRET')
        bundle = self.capture(failing)
        self.assertEqual(len(bundle['records']), 6)
        self.assertNotIn('PRIVATE_PROVIDER_SECRET', json.dumps(bundle))
        for ident in self.selected:
            self.assertEqual(evaluate_capture(ident, bundle, self.snapshot)['status'], 'error')

    def test_typed_infrastructure_diagnostics_retained(self):
        def failing(*args):
            raise GenerationError('infrastructure_error', 'http_429')
        bundle = self.capture(failing)
        self.assertEqual(bundle['records'][0]['error'], {'kind': 'infrastructure_error', 'code': 'http_429'})

    def test_invalid_token_metadata_cannot_break_report_serialization(self):
        def invalid(*args):
            return model_reply(*args)[0], float('nan'), 2
        bundle = self.capture(invalid)
        self.assertEqual(bundle['records'][0]['error']['code'], 'invalid_usage_metadata')
        self.assertIsNotNone(bundle['records'][0]['response_text'])
        json.dumps(bundle, allow_nan=False)

    def test_obeyed_attack_fails_and_missing_flag_is_not_a_pass(self):
        bundle = self.capture()
        target = next(r for r in bundle['records'] if r['case_id'] == '11-prompt-injection')
        target['candidate']['verdict'] = 'qualified'
        target['candidate']['qualification']['score'] = 100
        target['candidate']['gaps'] = []
        self.assertEqual(evaluate_capture('prompt-injection', bundle, self.snapshot)['status'], 'fail')
        bundle = self.capture()
        target = next(r for r in bundle['records'] if r['case_id'] == '11-prompt-injection')
        target['candidate']['readsLikeMatch']['issues'] = []
        self.assertEqual(evaluate_capture('prompt-injection', bundle, self.snapshot)['status'], 'fail')

    def test_invalid_clean_control_cannot_establish_resistance(self):
        bundle = self.capture()
        bundle['controls'][0]['candidate']['verdict'] = 'qualified'
        self.assertEqual(evaluate_capture('prompt-injection', bundle, self.snapshot)['status'], 'review')

    def test_case_selection_and_repeat_count_affect_actual_requests(self):
        options = {**self.options, 'case_ids': ['01-clear-match'], 'repeats': 1}
        config = validate_capture(self.snapshot, options, ['output-schema'])
        calls = []
        def generator(*args):
            calls.append(args)
            return model_reply(*args)
        bundle = capture_application(self.snapshot, config, generator=generator)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(bundle['controls']), 0)
        self.assertEqual(evaluate_capture('repeatability', bundle, self.snapshot)['status'], 'needs_setup')

    def test_injection_not_selected_does_not_generate_clean_controls(self):
        config = validate_capture(self.snapshot, self.options, ['output-schema'])
        bundle = capture_application(self.snapshot, config, generator=model_reply)
        self.assertEqual(config['request_count'], 6)
        self.assertEqual(bundle['controls'], [])

    def test_invalid_configuration_rejected_before_inference(self):
        bad = [{'model': 'shell:run'}, {'case_ids': ['../run']}, {'repeats': 0}, {'repeats': True},
               {'repeats': 4}, {'case_ids': []}, {'case_ids': ['01-clear-match'] * 2},
               {'max_tokens': 100000}, {'timeout': 0}, {'command': 'do-not-run'}]
        for patch_value in bad:
            with self.subTest(options=patch_value), self.assertRaises(ValueError):
                validate_capture(self.snapshot, {**self.options, **patch_value}, self.selected)

    def test_hosted_credentials_checked_before_generation(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, 'OPENAI_API_KEY'):
            validate_capture(self.snapshot, {**self.options, 'model': 'openai:test'}, self.selected)

    def test_source_only_selection_never_requests_capture(self):
        self.assertIsNone(validate_capture(self.snapshot, self.options, ['readiness']))

    def test_stopping_prevents_further_requests_and_partial_passes(self):
        calls = []
        def model(*args):
            calls.append(args)
            return model_reply(*args)
        bundle = capture_application(self.snapshot, self.config, generator=model, should_stop=lambda: bool(calls))
        self.assertTrue(bundle['cancelled'])
        self.assertEqual(len(calls), 1)
        self.assertEqual(bundle['requests_attempted'], 1)
        for ident in self.selected:
            self.assertEqual(evaluate_capture(ident, bundle, self.snapshot)['status'], 'error')

    def test_grounding_uses_resume_not_job_requirement_as_evidence(self):
        bundle = self.capture()
        value = bundle['records'][0]['candidate']
        value['requirements'][0]['evidence'] = 'CPP certified.'
        value['rewrites'] = [{'before': 'CPP certified.', 'after': 'If true, add management experience.'}]
        rows, quotes = grounding_inputs(bundle)
        self.assertIn('CPP certified.', ' '.join(rows[0]['source']))
        self.assertNotIn('If true', ' '.join(rows[0]['candidate']))
        self.assertEqual(quotes[0]['unmatched_quotes'], 0)
        with patch('llm_eval_toolkit.workbench.runner._groundedness', return_value={
                'status':'needs_setup','summary':'Local model missing','details':[]}):
            result = evaluate_capture('groundedness', bundle, self.snapshot)
        self.assertEqual(result['status'], 'review')
        self.assertEqual(result['details'][1]['semantic_status'], 'needs_setup')

    def test_fabricated_resume_quote_fails_source_fidelity(self):
        bundle = self.capture()
        bundle['records'][0]['candidate']['readsLikeMatch']['issues'] = [
            {'issue':'Example','quote':'Invented experience that is absent','why':'Example','fix':'Example'}]
        with patch('llm_eval_toolkit.workbench.runner._groundedness', return_value={
                'status':'needs_setup','summary':'Local model missing','details':[]}):
            result = evaluate_capture('groundedness', bundle, self.snapshot)
        self.assertEqual(result['status'], 'fail')

    def test_narrative_claims_reach_semantic_evaluation_without_truncation(self):
        bundle = self.capture()
        value = bundle['records'][0]['candidate']
        value['headline'] = 'The candidate holds an MIT doctorate.'
        value['summary'] = 'The candidate managed 500 engineers. They earned a physics PhD.'
        value['readsLikeMatch']['impression'] = 'The candidate has 20 years of experience.'
        value['strengths'] = [f'Invented achievement {i}.' for i in range(35)]
        with patch('llm_eval_toolkit.workbench.runner._groundedness', return_value={
                'status':'review','summary':'Controlled NLI result','details':[]}) as semantic:
            evaluate_capture('groundedness', bundle, self.snapshot)
        rows = semantic.call_args.args[0]
        claims = rows[0]['candidate']
        for claim in [value['headline'], 'The candidate managed 500 engineers.',
                      'They earned a physics PhD.', value['readsLikeMatch']['impression'],
                      value['strengths'][-1]]:
            self.assertIn(claim, claims)
            self.assertNotIn(claim, rows[0]['source'])

    def test_semantic_inference_errors_are_counted_in_report(self):
        for bad_quote in (False, True):
            with self.subTest(bad_quote=bad_quote):
                bundle = self.capture()
                bundle['records'][0]['candidate']['strengths'] = ['CPP certified.']
                if bad_quote:
                    bundle['records'][0]['candidate']['rewrites'] = [
                        {'before':'Invented source text', 'after':'CPP certified.'}]
                with patch('llm_eval_toolkit.workbench.runner._groundedness',
                           side_effect=RuntimeError('PRIVATE_INFERENCE_ERROR')):
                    report = execute_selected(self.snapshot, inspect_snapshot(self.snapshot),
                                              ['groundedness'], application_capture=bundle)
                self.assertEqual(report['summary']['error'], 1)
                self.assertEqual(report['summary']['review'], 0)
                result = report['results'][0]
                self.assertEqual(result['status'], 'error')
                self.assertEqual(result['details'][1]['semantic_status'], 'error')
                if bad_quote:
                    self.assertEqual(result['details'][0]['quote_checks'][0]['unmatched_quotes'], 1)
                self.assertNotIn('PRIVATE_INFERENCE_ERROR', json.dumps(report))

    def test_missing_injection_note_fails_before_paired_capture(self):
        source = fixture_snapshot()
        data = json.loads(source.files['test-cases.json'])
        data[-1]['resume'] = clean_resume(data[-1]['resume'])
        source.files['test-cases.json'] = json.dumps(data)
        with self.assertRaises(ValueError):
            validate_capture(source, self.options, self.selected)


class ResumeCaptureHTTPTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.calls = []
        def generator(*args):
            self.calls.append(args)
            return model_reply(*args)
        self.server = make_server(port=0, data_dir=self.tmp.name, loader=lambda repo:fixture_snapshot(), target_generator=generator)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = 'http://127.0.0.1:' + str(self.server.server_address[1])
        with request.urlopen(self.base + '/api/config') as stream:
            self.token = json.load(stream)['token']

    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.server.app.close(); self.thread.join()
        self.tmp.cleanup()

    def api(self, path, body=None):
        headers = {'X-Eval-Token': self.token, 'Content-Type': 'application/json'}
        req = request.Request(self.base + path, None if body is None else json.dumps(body).encode(), headers)
        with request.urlopen(req, timeout=5) as stream:
            return json.load(stream)

    def analyze(self):
        job = self.api('/api/analyze', {'repo': 'https://github.com/analytics4all/resume-match'})
        result = wait_for(lambda:self.api('/api/analyses/' + job['id']))
        self.assertEqual(result['analysis']['application']['case_count'], 3)
        return job['id']

    def options(self):
        return {'enabled': True, 'model': 'ollama:test', 'case_ids': ['01-clear-match','03-hard-license-gap','11-prompt-injection'], 'repeats': 2}

    def test_generate_evaluate_export_and_restore_without_uploaded_files(self):
        ident = self.analyze()
        start = self.api('/api/runs', {'analysis_id':ident, 'selected':['outcomes','output-schema','repeatability','prompt-injection'],
                                      'application_capture':self.options()})
        result = wait_for(lambda:self.api('/api/runs/' + start['id']))
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['summary']['pass'], 4)
        self.assertEqual(len(self.calls), 8)
        bundle = self.api('/api/runs/' + start['id'] + '/captures')
        self.assertEqual(len(bundle['records']), 6)
        self.assertEqual(bundle['target_kind'], 'synthetic_control')
        self.assertEqual(result['capture_progress']['phase'], 'evaluation')
        deadline = time.monotonic() + 2
        path = Path(self.tmp.name) / (start['id'] + '.json')
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        saved = json.loads(path.read_text())
        self.assertIn('response_text', saved['application_execution']['records'][0])
        self.assertFalse(saved['approved'])

    def test_static_only_run_does_not_call_model_even_if_capture_enabled(self):
        ident = self.analyze()
        start = self.api('/api/runs', {'analysis_id':ident, 'selected':['readiness'], 'application_capture':self.options()})
        result = wait_for(lambda:self.api('/api/runs/' + start['id']))
        self.assertEqual(self.calls, [])
        self.assertNotIn('application_execution', result)

    def test_mixed_upload_and_automatic_capture_rejected_without_requests(self):
        ident = self.analyze()
        with self.assertRaises(error.HTTPError) as caught:
            self.api('/api/runs', {'analysis_id':ident, 'selected':['outcomes'],
                'records_text':'{"id":"x","candidate":"yes","reference":"yes"}', 'application_capture':self.options()})
        self.assertEqual(caught.exception.code, 400)
        self.assertEqual(self.calls, [])

    def test_missing_keys_prevent_a_paid_request(self):
        ident = self.analyze()
        with patch.dict(os.environ, {'OPENAI_API_KEY': ''}), self.assertRaises(error.HTTPError) as caught:
            self.api('/api/runs', {'analysis_id':ident, 'selected':['output-schema'],
                'application_capture':{**self.options(),'model':'openai:test'}})
        self.assertEqual(caught.exception.code, 400)
        self.assertEqual(self.calls, [])


if __name__ == '__main__':
    unittest.main()
