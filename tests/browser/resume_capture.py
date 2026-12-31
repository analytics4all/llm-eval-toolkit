"""UI-to-provider-capture-to-evaluator round trip with a labeled test generator."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from unittest.mock import patch

from playwright.sync_api import sync_playwright
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tests'))
from test_resume_integration import fixture_snapshot, model_reply, wait_for
from llm_eval_toolkit.workbench.server import make_server

calls = []
def generator(*args):
    calls.append(args)
    return model_reply(*args)

with tempfile.TemporaryDirectory() as temporary, patch('llm_eval_toolkit.workbench.runner._groundedness', return_value={
        'status':'needs_setup','summary':'No local NLI model in this browser test','details':[]}):
    server = make_server(port=0, data_dir=temporary, loader=lambda repo:fixture_snapshot(), target_generator=generator)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=os.getenv('LLM_EVAL_CHROMIUM_PATH'))
            page = browser.new_page(viewport={'width':1440,'height':1100})
            page.set_default_timeout(10000)
            errors = []
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto('http://127.0.0.1:' + str(server.server_address[1]))
            page.wait_for_function('() => !document.getElementById("inspect-button").disabled')
            page.click('#try-resume'); page.click('#inspect-button')
            page.wait_for_selector('#analysis-section:visible')
            assert page.locator('#capture-panel').is_visible()
            assert 'Claude artifact sampling' in page.inner_text('#capture-scope')
            page.check('#capture-enabled')
            page.fill('#capture-model', 'ollama:test')
            # This flow intentionally supplies no output or schema upload.
            page.click('#select-application-checks')
            assert page.locator('.test-top .status-needs_setup').count() == 0
            assert '8 planned model requests' in page.inner_text('#capture-budget')
            assert len(calls) == 0
            page.click('#run-button')
            page.wait_for_selector('#run-section:visible')
            page.wait_for_function('() => document.getElementById("run-title").textContent.includes("ready")')
            assert len(calls) == 8
            assert page.locator('.result-row').count() == 7
            assert page.locator('.result-row .status-needs_setup').count() == 0
            assert page.locator('#captured-responses').is_visible()
            assert 'synthetic_control' in page.inner_text('#capture-provenance')
            assert 'Replay' not in page.inner_text('#captured-response-text')
            assert 'Reviewed the supplied source' in page.inner_text('#captured-response-text')
            with page.expect_download() as event:
                page.click('#download-captures')
            path = Path(temporary) / 'captures-test.json'
            event.value.save_as(path)
            bundle = json.loads(path.read_text())
            assert len(bundle['records']) == 6
            assert len(bundle['controls']) == 2
            assert bundle['execution_mode'] == 'prompt_replay'
            page.select_option('#captured-response-select', '6')
            assert 'not_qualified' in page.inner_text('#captured-response-text')
            page.click('#back-plan')
            page.click('.capture-case-picker summary')
            page.click('#capture-select-none')
            page.locator('#capture-cases input[data-case-id="01-clear-match"]').check()
            page.select_option('#capture-repeats', '1')
            for checkbox in page.locator('.test-top input').all():
                checkbox.uncheck()
            page.check('#test-output-schema')
            assert '1 planned model requests' in page.inner_text('#capture-budget')
            page.click('#run-button')
            page.wait_for_selector('#run-section:visible')
            page.wait_for_function('() => document.getElementById("run-title").textContent.includes("ready")')
            assert len(calls) == 9
            assert page.locator('.result-row').count() == 1
            page.click('#back-plan')
            page.set_viewport_size({'width':390,'height':844})
            assert page.evaluate('() => document.documentElement.scrollWidth <= innerWidth')

            # A shutdown can cancel a queued run before it captures any response.
            normal_id = list(server.app.runs)[-1]
            analysis_id = server.app.get_run(normal_id)['analysis_id']
            with patch.object(server.app, 'closed', True):
                cancelled = server.app.run(analysis_id, ['output-schema'], capture_options={
                    'enabled':True, 'model':'ollama:test', 'case_ids':['01-clear-match'], 'repeats':1})
                stopped = wait_for(lambda:server.app.get_run(cancelled['id']))
            assert stopped['application_execution']['cancelled']
            assert stopped['application_execution']['records'] == []
            assert len(calls) == 9

            def open_history_run(ident):
                page.click('#nav-history')
                index = next(i for i, run in enumerate(server.app.history()) if run['id'] == ident)
                page.locator('.history-card button').nth(index).click()
                page.wait_for_selector('#run-section:visible')

            def check_cancelled_view():
                page.wait_for_selector('.result-row .status-error')
                assert page.locator('.result-metric').count() == 5
                assert page.locator('#captured-response-select').is_disabled()
                assert page.locator('#captured-response-select option').count() == 0
                assert 'No responses were captured' in page.inner_text('#captured-response-text')
                assert page.locator('#error').is_hidden()
                assert page.locator('#download-report').is_enabled()

            open_history_run(cancelled['id'])
            check_cancelled_view()
            # Switching back to a populated capture must restore its controls.
            open_history_run(normal_id)
            page.wait_for_selector('#captured-response-select option', state='attached')
            assert page.locator('#captured-response-select').is_enabled()
            assert 'Reviewed the supplied source' in page.inner_text('#captured-response-text')

            # Restore the saved cancelled report through a fresh server instance.
            server.shutdown(); server.server_close(); server.app.close(); thread.join()
            server = make_server(port=0, data_dir=temporary)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            page.goto('http://127.0.0.1:' + str(server.server_address[1]))
            page.wait_for_function('() => !document.getElementById("inspect-button").disabled')
            open_history_run(cancelled['id'])
            check_cancelled_view()
            with page.expect_download() as event:
                page.click('#download-report')
            saved_report = Path(temporary) / 'cancelled-report-test.json'
            event.value.save_as(saved_report)
            assert json.loads(saved_report.read_text())['summary']['error'] == 1
            assert not errors, errors
            browser.close()
            print('Resume capture browser flow passed')
    finally:
        server.shutdown(); server.server_close(); server.app.close(); thread.join()
