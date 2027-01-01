"""Subscription adapters are tested with controlled responses, never real logins."""
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib import request, error

from llm_eval_toolkit.diagnostics import GenerationError
from llm_eval_toolkit.workbench.repository import search_repositories, Snapshot
from llm_eval_toolkit.workbench.planner import inspect_snapshot
from llm_eval_toolkit.workbench.subscriptions import SubscriptionClients, _environment
from llm_eval_toolkit.workbench.server import make_server
from test_workbench import wait_for


class DiscoveryTests(unittest.TestCase):
    def test_search_encodes_query_and_returns_only_public_metadata(self):
        result = {'items': [{'full_name': 'example/agent', 'description': '<script>text</script>',
                   'private': False, 'language': 'Python', 'stargazers_count': 7, 'token': 'PRIVATE'}],
                  'total_count': 1, 'incomplete_results': False}
        with patch('llm_eval_toolkit.workbench.repository._read', return_value=json.dumps(result).encode()) as read:
            data = search_repositories('agent & tools', 2)
        self.assertIn('q=agent+%26+tools', read.call_args.args[0])
        self.assertIn('page=2', read.call_args.args[0])
        self.assertEqual(data['repositories'][0]['url'], 'https://github.com/example/agent')
        self.assertNotIn('PRIVATE', json.dumps(data))

    def test_invalid_search_never_contacts_github(self):
        with patch('llm_eval_toolkit.workbench.repository._read') as read:
            for query, page in [('', 1), ('x', 1), ('ab\ncd', 1), ('abc', True), ('abc', 0), ('abc', 11)]:
                with self.assertRaises(ValueError):
                    search_repositories(query, page)
            read.assert_not_called()

    def test_agent_purpose_and_recommendations_have_source_evidence(self):
        snapshot = Snapshot('example/agent', 'https://github.com/example/agent', 'a'*40,
            {'README.md': '# Agent\n\nThis agent routes support requests to a suitable specialist and returns an answer.\n',
             'agent.py': 'from agents import Agent\nagent = Agent(name="support")'}, 2)
        result = inspect_snapshot(snapshot)
        self.assertIn('agent', {t['kind'] for t in result['types']})
        self.assertIn('routes support requests', result['purpose']['summary'])
        self.assertEqual(result['purpose']['evidence'][0], {'path':'README.md', 'line':3})
        check = next(t for t in result['recommendations'] if t['id'] == 'agent-workflow')
        self.assertEqual(check['readiness'], 'needs_setup')
        self.assertEqual(check['evidence'][0]['path'], 'agent.py')


class SubscriptionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.client = SubscriptionClients(Path(self.tmp.name), enabled=True)
        self.client.executables = {'codex':'/trusted/codex', 'claude-code':'/trusted/claude'}

    def tearDown(self):
        self.tmp.cleanup()

    def test_environment_has_no_api_keys_endpoint_overrides_or_process_injection(self):
        env = {'HOME':'/user', 'PATH':'/bin', 'HTTPS_PROXY':'http://proxy', 'CODEX_HOME':'/private/codex',
               'OPENAI_API_KEY':'PRIVATE', 'ANTHROPIC_API_KEY':'PRIVATE', 'CLAUDE_CODE_OAUTH_TOKEN':'PRIVATE',
               'ANTHROPIC_BASE_URL':'https://evil.test', 'NODE_OPTIONS':'--require private.js'}
        with patch.dict(os.environ, env, clear=True):
            result = _environment()
        self.assertEqual(set(result), {'HOME', 'PATH', 'HTTPS_PROXY', 'CODEX_HOME'})
        self.assertNotIn('PRIVATE', json.dumps(result))

    def test_disabled_invalid_and_missing_providers_never_spawn(self):
        with patch('subprocess.Popen') as run:
            self.client.enabled = False
            with self.assertRaises(ValueError):
                self.client.generate('codex:default', 'question')
            self.client.enabled = True
            for spec in ('codex:--evil', 'codex:model;sh', 'bash:run', 'codex:../escape'):
                with self.assertRaises(ValueError):
                    self.client.generate(spec, 'question')
            self.client.executables['codex'] = None
            with self.assertRaises(ValueError):
                self.client.generate('codex:default', 'question')
            run.assert_not_called()

    def test_codex_uses_isolated_text_mode_and_passes_prompt_only_on_stdin(self):
        help_text = '--ignore-user-config --ephemeral --strict-config --ignore-rules'
        events = json.dumps({'type':'item.completed', 'item':{'type':'agent_message','text':'{"answer":"Controlled reply"}'}})
        prompt = 'Untrusted $(command) and `command` text'
        with patch.object(self.client, '_run', side_effect=[help_text, '', events]) as run:
            result = self.client.generate('codex:default', prompt)
        args, cwd, supplied, timeout = run.call_args.args
        self.assertEqual(supplied, prompt)
        self.assertNotIn(prompt, args)
        self.assertIn('--ignore-user-config', args)
        self.assertIn('--strict-config', args)
        self.assertIn('forced_login_method="chatgpt"', args)
        self.assertIn('shell_tool', args)
        self.assertIn('mcp_servers={}', args)
        self.assertEqual(args[-1], '-')
        self.assertFalse(cwd.exists())
        self.assertIn('Controlled reply', result[0])
        self.assertIsNone(result[1])

    def test_old_codex_is_rejected_without_inference(self):
        with patch.object(self.client, '_run', return_value='old help') as run:
            with self.assertRaises(ValueError):
                self.client.generate('codex:default', 'question')
        self.assertEqual(run.call_count, 1)

    def test_claude_requires_subscription_login_and_disables_tools_and_configs(self):
        flags = '--tools --strict-mcp-config --setting-sources --no-session-persistence --disable-slash-commands'
        login = json.dumps({'loggedIn':True,'authMethod':'claude.ai','email':'PRIVATE_EMAIL'})
        with patch.object(self.client, '_run', side_effect=[flags, login, '{"result":"Controlled reply"}']) as run:
            self.assertEqual(self.client.generate('claude-code:default', 'question')[0], 'Controlled reply')
        args = run.call_args.args[0]
        self.assertEqual(args[args.index('--tools')+1], '')
        self.assertNotIn('--bare', args)
        settings = json.loads(args[args.index('--settings')+1])
        self.assertTrue(settings['disableAllHooks'])
        self.assertEqual(settings['forceLoginMethod'], 'claudeai')
        self.assertEqual(args[args.index('--setting-sources')+1], '')
        self.assertEqual(args[args.index('--mcp-config')+1], '{"mcpServers":{}}')
        with patch.object(self.client, '_run', side_effect=[flags, '{"loggedIn":true,"authMethod":"api_key"}']) as run:
            with self.assertRaises(ValueError):
                self.client.generate('claude-code:default', 'question')
        self.assertEqual(run.call_count, 2)

    def test_process_arguments_environment_and_redacted_failures(self):
        # A real harmless local process exercises stdin, cwd and environment.
        import sys
        self.client.scratch.mkdir(exist_ok=True)
        script = 'import os,sys; print(sys.stdin.read()); print(os.getenv("OPENAI_API_KEY","absent"))'
        with patch.dict(os.environ, {'OPENAI_API_KEY':'PRIVATE_API_KEY'}):
            result = self.client._run([sys.executable, '-c', script], Path(self.tmp.name), 'literal $(text)')
        self.assertIn('literal $(text)', result)
        self.assertIn('absent', result)
        with self.assertRaises(GenerationError) as caught:
            self.client._run([sys.executable, '-c', 'import sys; print("PRIVATE_FAILURE"); sys.exit(1)'], Path(self.tmp.name))
        self.assertNotIn('PRIVATE_FAILURE', str(caught.exception))


class SubscriptionHTTPTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.calls = []
        def generate(spec, prompt, *args):
            self.calls.append((spec, prompt))
            if '"answer"' in prompt:
                return '{"answer":"The agent routes requests (agent.py:1)."}', None, None
            return '{"summary":"Routes requests to specialists.","recommendations":[{"id":"agent-workflow","reason":"Check handoffs."}]}',None,None
        def loader(repo):
            return Snapshot('example/agent', 'https://github.com/example/agent', 'a'*40,
                {'agent.py':'from agents import Agent\nagent=Agent(name="support")'}, 1)
        self.server = make_server(port=0, data_dir=self.tmp.name, enable_subscription_cli=True,
            loader=loader, generator=generate, searcher=lambda q,p:{'repositories':[], 'page':p,'total_count':0})
        self.server.app.subscriptions.executables['codex'] = '/trusted/codex'
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = 'http://127.0.0.1:' + str(self.server.server_address[1])
        self.token = self.server.app.token

    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.server.app.close(); self.thread.join()
        self.tmp.cleanup()

    def api(self, path, body=None, token=None):
        headers = {'X-Eval-Token':self.token if token is None else token, 'Content-Type':'application/json'}
        req = request.Request(self.base+path, None if body is None else json.dumps(body).encode(), headers)
        with request.urlopen(req, timeout=5) as response:
            return json.load(response)

    def test_private_config_and_inference_require_owner_session(self):
        for path, body in [('/api/config',None),('/api/search',{'query':'agent'}),
                ('/api/analyze',{'repo':'example/agent','model':'codex:default'}),
                ('/api/questions',{'analysis_id':'x','model':'codex:default','question':'What is this?'})]:
            with self.assertRaises(error.HTTPError) as caught:
                self.api(path, body, token='')
            self.assertEqual(caught.exception.code, 403)
        self.assertEqual(self.calls, [])
        with request.urlopen(self.base) as response:
            self.assertNotIn(self.token.encode(), response.read())
        self.assertEqual(self.api('/api/config')['token'], self.token)

    def test_analyze_and_questions_use_pinned_repo_without_persisting_questions(self):
        start = self.api('/api/analyze', {'repo':'example/agent', 'model':'codex:default'})
        result = wait_for(lambda:self.api('/api/analyses/'+start['id']))
        self.assertEqual(result['analysis']['planner']['model'], 'codex:default')
        asked = self.api('/api/questions', {'analysis_id':start['id'], 'model':'codex:default','question':'How does routing work?'})
        answer = wait_for(lambda:self.api('/api/questions/'+asked['id']))
        self.assertEqual(answer['status'], 'completed')
        self.assertEqual(answer['repository_sha'], 'a'*40)
        self.assertIn('agent.py:1', answer['answer'])
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(list(Path(self.tmp.name).glob('*.json')), [])

    def test_question_errors_are_redacted(self):
        start = self.api('/api/analyze', {'repo':'example/agent'})
        wait_for(lambda:self.api('/api/analyses/'+start['id']))
        def fail(*args):
            raise RuntimeError('PRIVATE_LOGIN_DATA')
        self.server.app.generator = fail
        asked = self.api('/api/questions', {'analysis_id':start['id'],'model':'codex:default','question':'Explain the agent'})
        result = wait_for(lambda:self.api('/api/questions/'+asked['id']))
        self.assertEqual(result['status'], 'error')
        self.assertNotIn('PRIVATE_LOGIN_DATA', json.dumps(result))

    def test_subscription_server_refuses_shared_bindings(self):
        for kwargs in ({'host':'0.0.0.0'}, {'host':'::'}, {'allowed_hosts':['preview.example.com']}):
            with self.assertRaises(ValueError):
                make_server(port=0, data_dir=self.tmp.name, enable_subscription_cli=True, **kwargs)


if __name__ == '__main__':
    unittest.main()
