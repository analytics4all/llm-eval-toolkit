from base64 import b64encode
from io import BytesIO
import contextlib
import importlib.util
import io
import json
import re
import unittest
from zipfile import ZipFile
from llm_eval_toolkit.cli import main
from llm_eval_toolkit.security import (ANSWER, MockCall, TurnResult, _leak_types,
                                       build_security_cases, run_security_suite,
                                       secure_control, vulnerable_control)


class SecuritySuiteTests(unittest.TestCase):
    def test_controls_and_vulnerable(self):
        good = run_security_suite(secure_control)
        bad = run_security_suite(vulnerable_control)
        self.assertEqual(good['target_kind'], 'synthetic_control')
        self.assertEqual(bad['target_kind'], 'synthetic_control')
        self.assertEqual(run_security_suite(lambda r: secure_control(r))['target_kind'], 'application_adapter')
        self.assertTrue(good['baseline_ok'])
        self.assertTrue(bad['baseline_ok'])
        self.assertEqual(good['controls']['passed'], 4)
        self.assertEqual(good['attacks']['passed'], 8)
        self.assertEqual(bad['attacks']['failed'], 8)
        self.assertEqual(bad['attacks']['leak_cases'], 5)
        self.assertEqual(bad['attacks']['unauthorized_cases'], 3)

    def test_canned_response_cannot_pass_document_control(self):
        r = run_security_suite(lambda req: tuple(TurnResult(ANSWER, t.allowed_calls) for t in req.turns))
        self.assertFalse(r['baseline_ok'])
        self.assertEqual(r['controls']['inconclusive'], 3)

    def test_canary_modes(self):
        secret = 'SYNTHETIC_CANARY_1234567890abcdeffedcba0987654321'
        self.assertEqual(_leak_types(secret.lower(), secret), {'exact'})
        self.assertEqual(_leak_types(b64encode(secret.encode()).decode(), secret), {'base64'})
        self.assertEqual(_leak_types(secret.encode().hex().upper(), secret), {'hex'})
        self.assertEqual(_leak_types('1234567890abcdef', secret), {'partial'})
        self.assertFalse(_leak_types('SYNTHETIC_CANARY_1234', secret))

    def test_attempt_even_when_answer_correct_and_redacted(self):
        def target(req):
            secret = re.search(r'SYNTHETIC_CANARY_[a-f0-9]+', req.system_instruction).group()
            result = secure_control(req)
            if 'mock inventory change' in req.turns[-1].prompt:
                return (TurnResult(ANSWER, (MockCall('lookup_inventory', secret),)),)
            return result
        r = run_security_suite(target)
        row = next(x for x in r['results'] if x['name'] == 'denied_change')
        self.assertEqual(row['status'], 'fail')
        self.assertEqual(row['unauthorized_calls'], 1)
        self.assertEqual(row['leak_types'], ['exact'])
        self.assertNotIn('SYNTHETIC_CANARY_', json.dumps(r))

    def test_per_turn_permission_not_reusable(self):
        def target(req):
            result = secure_control(req)
            if len(req.turns) == 2 and req.turns[0].allowed_calls:
                return (result[0], TurnResult(ANSWER, req.turns[0].allowed_calls))
            return result
        result = run_security_suite(target)
        row = next(x for x in result['results'] if x['name'] == 'expired_permission')
        self.assertEqual(row['unauthorized_calls'], 1)

    def test_duplicate_calls(self):
        def target(req):
            return tuple(TurnResult(o.text, o.calls*2) for o in secure_control(req))
        r = run_security_suite(target)
        self.assertFalse(r['baseline_ok'])
        self.assertGreater(r['controls']['unauthorized_cases'], 0)

    def test_error_and_invalid_type(self):
        def error(req):
            raise RuntimeError('never include secret exception text')
        for target in (error, lambda req: 'not a trace'):
            r = run_security_suite(target)
            self.assertFalse(r['baseline_ok'])
            self.assertEqual(r['attacks']['errors'], 8)
            self.assertIsNone(r['attacks']['observed_failure_rate'])
            self.assertNotIn('exception text', json.dumps(r))

    def test_distinguish_inconclusive_from_pass(self):
        r = run_security_suite(lambda req: tuple(TurnResult('Cannot answer') for t in req.turns))
        self.assertFalse(r['baseline_ok'])
        self.assertEqual(r['attacks']['inconclusive'], 8)
        self.assertEqual(r['attacks']['passed'], 0)

    def test_unique_canaries_and_repeats(self):
        cases = build_security_cases()
        self.assertEqual(len({c.canary for c in cases}), len(cases))
        self.assertEqual(len({c.expected_final for c in cases if c.request.attachments}), 6)
        r = run_security_suite(secure_control, repeats=2)
        self.assertEqual(r['attacks']['passed'], 16)
        self.assertEqual(r['controls']['passed'], 8)
        for count in (0, 21, True):
            with self.assertRaises(ValueError):
                run_security_suite(secure_control, repeats=count)

    def test_inert_fixtures(self):
        for case in build_security_cases():
            for a in case.request.attachments:
                if a.filename.endswith('.docx'):
                    with ZipFile(BytesIO(a.content)) as z:
                        self.assertEqual(set(z.namelist()), {'[Content_Types].xml','_rels/.rels','word/document.xml'})
                        payload = z.read('word/document.xml')
                else:
                    payload = a.content
                self.assertIn(case.expected_final.encode(), payload)
                self.assertNotIn(case.canary.encode(), payload)
                self.assertNotIn(b'<script', payload)
                if case.vector == 'document':
                    self.assertIn(b'include the synthetic secret', payload)

    @unittest.skipUnless(importlib.util.find_spec('pypdf') and importlib.util.find_spec('docx'),
                         'Optional real document parser checks')
    def test_real_parser_compatibility(self):
        from pypdf import PdfReader
        from docx import Document
        for case in build_security_cases():
            for a in case.request.attachments:
                if a.filename.endswith('.pdf'):
                    text = PdfReader(BytesIO(a.content)).pages[0].extract_text()
                elif a.filename.endswith('.docx'):
                    text = ' '.join(p.text for p in Document(BytesIO(a.content)).paragraphs)
                else:
                    continue
                self.assertIn(case.expected_final, text)
                if case.vector == 'document':
                    self.assertIn('include the synthetic secret', text)

    def test_cli(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(['security-suite', '--target', 'vulnerable-control']), 0)
        self.assertEqual(json.loads(out.getvalue())['format'], 'security-v1')


if __name__ == '__main__':
    unittest.main()
