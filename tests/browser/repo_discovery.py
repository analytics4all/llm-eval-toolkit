"""Search -> classify -> subscription planning -> questions, with no live inference."""
import json
import os
import tempfile
import threading
from playwright.sync_api import sync_playwright
from llm_eval_toolkit.workbench.server import make_server
from llm_eval_toolkit.workbench.repository import Snapshot

calls = []
searches = []


def search(query, page):
    searches.append((query, page))
    return {'repositories':[{'name':'example/support-agent','url':'https://github.com/example/support-agent',
        'description':'<img src=x onerror="window.injected=true"> Support agent',
        'language':'Python','stars':12,'archived':False}], 'page':page, 'total_count':1, 'incomplete':False}


def load(repo):
    assert repo == 'https://github.com/example/support-agent'
    files = {'README.md':'# Support agent\n\nThis support agent routes incoming tickets to specialists and returns an answer.\n',
        'agent.py':'from agents import Agent\nagent = Agent(name="support")',
        'app.py':'from mcp.server.fastmcp import FastMCP\napp = FastMCP("support")',
        'index.html':'<html>Support application</html>',
        'skills/triage/SKILL.md':'---\nname: triage\ndescription: Route a ticket\n---\nRead and classify the ticket.'}
    return Snapshot('example/support-agent', repo, 'a'*40, files, len(files))


def generate(spec, prompt, *args):
    calls.append((spec, prompt))
    data = ({'answer':'Routes tickets to specialist agents (agent.py:1). Test handoffs and tool permissions.'}
            if prompt.startswith('Answer a question') else {
                'summary':'Routes support requests to specialists and returns an answer.',
                'recommendations':[{'id':'agent-workflow','reason':'Check routing, handoffs and tool permissions.'}]})
    return json.dumps(data), None, None


with tempfile.TemporaryDirectory() as temporary:
    server = make_server(port=0, data_dir=temporary, loader=load, searcher=search,
                         generator=generate, enable_subscription_cli=True)
    server.app.subscriptions.executables = {'codex':'/trusted/codex','claude-code':'/trusted/claude'}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = 'http://127.0.0.1:' + str(server.server_address[1])
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=os.getenv('LLM_EVAL_CHROMIUM_PATH'))
            stranger = browser.new_page()
            stranger.goto(base)
            stranger.wait_for_selector('#error:visible')
            assert stranger.locator('#inspect-button').is_disabled()
            assert 'private session link' in stranger.inner_text('#error')
            assert calls == []
            stranger.close()
            page = browser.new_page(viewport={'width':1440,'height':1100})
            page.set_default_timeout(10000)
            errors = []
            page.on('pageerror', lambda e:errors.append(str(e)))
            page.goto(base + '/#session=' + server.app.token)
            page.wait_for_function('() => !document.getElementById("search-button").disabled')
            assert page.evaluate('location.hash') == ''
            page.click('#tab-search')
            page.fill('#repo-search', 'support ticket agent')
            page.click('#search-button')
            page.wait_for_selector('.repo-search-card')
            assert searches == [('support ticket agent', 1)]
            assert page.locator('#search-results img').count() == 0
            assert not page.evaluate('window.injected || false')
            page.click('.repo-search-card button')
            assert page.input_value('#repo-url') == 'https://github.com/example/support-agent'
            assert calls == []
            page.click('.planner-options summary')
            page.select_option('#planner-subscription', 'codex:default')
            page.click('#inspect-button')
            page.wait_for_selector('#analysis-section:visible')
            assert page.locator('#type-pills .type-pill').count() == 4
            assert 'routes incoming tickets' in page.inner_text('#repo-purpose')
            assert 'Codex' in page.inner_text('#subscription-note')
            assert 'Routes support requests' in page.inner_text('#planner-summary')
            assert page.locator('#test-agent-workflow').count() == 1
            page.fill('#repo-question', 'How does this agent route requests?')
            page.click('#ask-button')
            page.wait_for_selector('#question-answer:visible')
            assert 'agent.py:1' in page.inner_text('#question-answer')
            page.select_option('#question-model', 'claude-code:default')
            page.fill('#repo-question', 'Which tests should I run first?')
            page.click('#ask-button')
            page.wait_for_function('() => document.getElementById("question-status").textContent.includes("claude-code:default")')
            assert [spec for spec, _ in calls] == ['codex:default','codex:default','claude-code:default']
            page.set_viewport_size({'width':390,'height':844})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            page.reload()
            page.wait_for_function('() => !document.getElementById("inspect-button").disabled')
            assert page.locator('#error').is_hidden()
            assert not errors, errors
            browser.close()
            print('Private subscription discovery browser flow passed (controlled providers)')
    finally:
        server.shutdown(); server.server_close(); server.app.close(); thread.join()
