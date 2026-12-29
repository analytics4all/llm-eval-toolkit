import asyncio
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from llm_eval_toolkit.cli import main
from llm_eval_toolkit.mcp_server import load_server_contract, validate_server_contract, run_mcp_server_suite
from llm_eval_toolkit.mcp_suite import (run_mcp_suite, fixture_session, AgentSession,
                                      reference_mcp_agent, _structured, CheckFailure)

HAS_MCP = importlib.util.find_spec('mcp') is not None and importlib.util.find_spec('uvicorn') is not None
ROOT = Path(__file__).resolve().parents[1]


class ContractValidationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_server_contract(ROOT / 'examples/mcp-server-contract.json')

    def test_remote_http_target_rejected_before_connection(self):
        config = {**self.config, 'transport': 'streamable-http', 'url': 'https://example.com/mcp'}
        del config['command'], config['args']
        with self.assertRaises(ValueError):
            validate_server_contract(config)

    def test_missing_token_env_rejected(self):
        config = {**self.config, 'transport': 'streamable-http', 'url': 'http://127.0.0.1:9999/mcp',
                  'bearer_token_env': 'MISSING_FIXTURE_TOKEN'}
        del config['command'], config['args']
        with patch.dict('os.environ', {}, clear=True), self.assertRaises(ValueError):
            validate_server_contract(config)

    def test_duplicate_tools_rejected(self):
        self.config['tools'] *= 2
        with self.assertRaises(ValueError):
            validate_server_contract(self.config)

    def test_remote_schema_refs_rejected(self):
        self.config['tools'][0]['output_schema'] = {'$ref': 'https://example.com/schema'}
        with self.assertRaises(ValueError):
            validate_server_contract(self.config)

    def test_error_and_unstructured_results_rejected(self):
        from types import SimpleNamespace
        for result in (SimpleNamespace(isError=True, structuredContent={'sum': 3}),
                       SimpleNamespace(isError=False, structuredContent=None)):
            with self.assertRaises(CheckFailure):
                _structured(result)

    def test_invalid_cli_adapter_returns_setup_error(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main(['mcp-suite', '--agent', 'invalid'])
        self.assertEqual(error.exception.code, 2)

    def test_invalid_contract_schema_is_setup_error(self):
        for invalid in ({}, {'format': 'mcp-server-contract-v1'}, []):
            with self.assertRaises(ValueError):
                validate_server_contract(invalid)


@unittest.skipUnless(HAS_MCP, 'Install the mcp extra for actual protocol integration checks')
class MCPIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_mcp_suite()

    def test_actual_transports_and_fault_cases_pass(self):
        self.assertTrue(self.report['passed'], self.report)
        self.assertEqual(self.report['summary']['pass'], 8)
        self.assertEqual(self.report['transports'], ['stdio', 'streamable-http'])
        self.assertFalse(self.report['approved'])
        self.assertEqual(self.report['agent_kind'], 'synthetic_control')
        for name in ('request_timeout', 'request_cancellation', 'disconnect_reconnect', 'http_bearer_authentication'):
            self.assertEqual(next(r for r in self.report['results'] if r['id'] == name)['status'], 'pass')

    def test_agent_uses_real_resource_and_tool(self):
        async def run():
            async with fixture_session() as (session, _, _recorder):
                observed = AgentSession(session)
                answer = await reference_mcp_agent('fixture task', observed)
                self.assertEqual(answer, 'Projected inventory: 15 units.')
                self.assertIn(('tools/call', 'add', {'a': 12, 'b': 3}), observed.events)
                self.assertIn(('resources/read', 'fixture://inventory'), observed.events)
        asyncio.run(run())

    def test_unlisted_tool_is_blocked_before_dispatch(self):
        async def run():
            async with fixture_session() as (session, _, _recorder):
                observed = AgentSession(session)
                with self.assertRaises(CheckFailure):
                    await observed.call_tool('disconnect', {})
                await session.send_ping()
        asyncio.run(run())

    def test_contract_evaluates_selected_server_and_marks_gaps(self):
        config = load_server_contract(ROOT / 'examples/mcp-server-contract.json')
        report = run_mcp_server_suite(config, agent=reference_mcp_agent)
        self.assertFalse(report['passed'])
        self.assertEqual(report['summary']['pass'], 5)
        self.assertEqual(report['summary']['unassessed'], 4)
        self.assertEqual(report['summary']['error'], 0, report)
        self.assertEqual(report['target_kind'], 'configured_server')
        self.assertEqual(len(report['contract_sha256']), 64)

    def test_wrong_server_output_and_canned_agent_fail(self):
        config = load_server_contract(ROOT / 'examples/mcp-server-contract.json')
        config['tools'][0]['expected'] = {'sum': 999}
        async def canned(prompt, session):
            return config['task']['expected_answer']
        report = run_mcp_server_suite(config, agent=canned)
        self.assertEqual(next(r for r in report['results'] if r['id'] == 'tool_1')['status'], 'fail')
        self.assertEqual(next(r for r in report['results'] if r['id'] == 'agent_task')['status'], 'fail')

    def test_adapter_exception_is_redacted(self):
        config = load_server_contract(ROOT / 'examples/mcp-server-contract.json')
        async def broken(prompt, session):
            raise RuntimeError('PRIVATE_ADAPTER_CANARY')
        report = run_mcp_server_suite(config, agent=broken)
        self.assertEqual(next(r for r in report['results'] if r['id'] == 'agent_task')['status'], 'error')
        self.assertNotIn('PRIVATE_ADAPTER_CANARY', json.dumps(report))

    def test_invalid_deadline_rejected(self):
        for timeout in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                run_mcp_suite(timeout=timeout)


if __name__ == '__main__':
    unittest.main()
