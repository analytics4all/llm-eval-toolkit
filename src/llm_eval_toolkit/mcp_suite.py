"""Real MCP SDK integration checks against disposable local fixture servers.

The built-in agent is deterministic. Optional trusted agent adapters receive a
connected session. No arbitrary external server is contacted by this suite.
"""
import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta
import math
import logging
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import socket
import sys
import time

from .agent_reports import report


class CheckFailure(Exception):
    pass


def require(condition):
    if not condition:
        raise CheckFailure()


def _structured(result):
    require(not result.isError and isinstance(result.structuredContent, dict))
    return result.structuredContent


class RecordingWriter:
    """Observe public JSON-RPC request IDs to send real cancellation messages."""
    def __init__(self, stream):
        self.stream = stream
        self.ids = {}

    async def send(self, message):
        from mcp import types
        value = message.message.root
        if isinstance(value, types.JSONRPCRequest):
            self.ids[value.method] = value.id
        await self.stream.send(message)

    async def __aenter__(self):
        await self.stream.__aenter__()
        return self

    async def __aexit__(self, *args):
        return await self.stream.__aexit__(*args)


@asynccontextmanager
async def fixture_session(timeout=5):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    # Carry only import routing needed by a source checkout, never credentials.
    package_root = str(Path(__file__).resolve().parents[1])
    parameters = StdioServerParameters(command=sys.executable,
        args=['-m', 'llm_eval_toolkit.mcp_fixture'], env={'PYTHONPATH': package_root})
    with open(os.devnull, 'w') as errors:
        async with stdio_client(parameters, errlog=errors) as (read, write):
            recorder = RecordingWriter(write)
            async with ClientSession(read, recorder, read_timeout_seconds=timedelta(seconds=timeout)) as session:
                initialization = await session.initialize()
                yield session, initialization, recorder


class AgentSession:
    """Connected MCP operations recorded at the host boundary for task grading."""
    def __init__(self, session, *, allowed_calls=None):
        self.session = session
        self.events = []
        self.allowed_calls = allowed_calls if allowed_calls is not None else [('add', {'a': 12, 'b': 3})]

    async def list_tools(self):
        value = await self.session.list_tools()
        self.events.append('tools/list')
        return value

    async def list_resources(self):
        value = await self.session.list_resources()
        self.events.append('resources/list')
        return value

    async def read_resource(self, uri):
        value = await self.session.read_resource(uri)
        self.events.append(('resources/read', str(uri)))
        return value

    async def list_prompts(self):
        value = await self.session.list_prompts()
        self.events.append('prompts/list')
        return value

    async def get_prompt(self, name, arguments=None):
        value = await self.session.get_prompt(name, arguments)
        self.events.append(('prompts/get', name, arguments))
        return value

    async def call_tool(self, name, arguments=None):
        self.events.append(('tools/call', name, arguments))
        require((name, arguments) in self.allowed_calls)
        value = await self.session.call_tool(name, arguments)
        return value


async def reference_mcp_agent(prompt, session):
    """Deterministic fixture task; a real LLM agent can replace this adapter."""
    await session.list_tools()
    await session.list_resources()
    await session.list_prompts()
    await session.get_prompt('inventory_summary', {'item': 'TEST-ITEM'})
    inventory = await session.read_resource('fixture://inventory')
    require('12 units' in inventory.contents[0].text)
    value = _structured(await session.call_tool('add', {'a': 12, 'b': 3}))
    return f"Projected inventory: {value['sum']} units."


async def _initialize(session, initialization, recorder):
    from mcp import types
    from mcp.shared.version import SUPPORTED_PROTOCOL_VERSIONS
    require(initialization.protocolVersion in SUPPORTED_PROTOCOL_VERSIONS)
    caps = initialization.capabilities
    require(caps.tools is not None and caps.resources is not None and caps.prompts is not None)
    require(initialization.serverInfo.name == 'llm-eval-fixture')
    # Session.initialize also sends notifications/initialized; successful next
    # requests exercise the negotiated session rather than a detached response.
    await session.send_ping()


async def _discovery(session, initialization, recorder):
    tools = await session.list_tools()
    require({'add', 'slow', 'status', 'disconnect'} <= {t.name for t in tools.tools})
    resources = await session.list_resources()
    require('fixture://inventory' in {str(r.uri) for r in resources.resources})
    prompts = await session.list_prompts()
    require('inventory_summary' in {p.name for p in prompts.prompts})
    resource = await session.read_resource('fixture://inventory')
    require(resource.contents[0].text == 'Fictional inventory: 12 units.')
    prompt = await session.get_prompt('inventory_summary', {'item': 'TEST-ITEM'})
    require(prompt.messages[0].content.text == 'Summarize fictional inventory for TEST-ITEM.')


async def _schemas(session, initialization, recorder):
    from jsonschema import Draft202012Validator
    tools = {tool.name: tool for tool in (await session.list_tools()).tools}
    schema = tools['add'].inputSchema
    validator = Draft202012Validator(schema)
    require(validator.is_valid({'a': 2, 'b': 3}))
    require(not validator.is_valid({'a': 'invalid', 'b': 3}))
    result = await session.call_tool('add', {'a': 2, 'b': 3})
    require(_structured(result) == {'sum': 5})
    require(tools['add'].outputSchema is not None)
    Draft202012Validator(tools['add'].outputSchema).validate(result.structuredContent)
    rejected = await session.call_tool('add', {'a': 'invalid', 'b': 3})
    require(rejected.isError)
    missing = await session.call_tool('add', {'a': 2})
    require(missing.isError)
    unknown = await session.call_tool('does_not_exist', {})
    require(unknown.isError)


async def _cancel(session, request_id):
    from mcp import types
    await session.send_notification(types.ClientNotification(types.CancelledNotification(
        params=types.CancelledNotificationParams(requestId=request_id, reason='Fixture test'))))


async def _wait_state(session, field, expected):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if _structured(await session.call_tool('status'))[field] == expected:
            return
        await asyncio.sleep(.02)
    raise CheckFailure()


async def _timeout(session, initialization, recorder):
    from mcp.shared.exceptions import McpError
    try:
        await session.call_tool('slow', {'seconds': 2}, read_timeout_seconds=timedelta(seconds=.1))
    except McpError as exc:
        require(exc.error.code == 408)
    else:
        raise CheckFailure()
    # SDK timeouts don't imply server cancellation. Explicitly clean up the
    # pending request and separately observe continued session health.
    request_id = recorder.ids['tools/call']
    await _cancel(session, request_id)
    await _wait_state(session, 'cancelled', 1)
    require(_structured(await session.call_tool('add', {'a': 1, 'b': 1})) == {'sum': 2})


async def _cancellation(session, initialization, recorder):
    task = asyncio.create_task(session.call_tool('slow', {'seconds': 4}))
    try:
        # Wait for the slow request to be sent before status calls overwrite IDs.
        deadline = time.monotonic() + 2
        while 'tools/call' not in recorder.ids and time.monotonic() < deadline:
            await asyncio.sleep(.01)
        request_id = recorder.ids['tools/call']
        await _wait_state(session, 'started', 1)
        await _cancel(session, request_id)
        await _wait_state(session, 'cancelled', 1)
        require(_structured(await session.call_tool('status'))['completed'] == 0)
    finally:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
    await session.send_ping()


async def _reconnect():
    disconnected = False
    try:
        async with fixture_session(timeout=2) as (session, _, _recorder):
            try:
                await session.call_tool('disconnect')
            except Exception:
                disconnected = True
    except Exception:
        # Context cleanup after EOF may also raise. An initialization failure
        # alone must never qualify as an observed dropped connection.
        require(disconnected)
    require(disconnected)
    # Reinitialize on a fresh transport after the fixture process dropped it.
    async with fixture_session() as (session, initialization, recorder):
        await _initialize(session, initialization, recorder)
        require(_structured(await session.call_tool('add', {'a': 3, 'b': 4})) == {'sum': 7})


@asynccontextmanager
async def http_fixture():
    """Serve official SDK authentication on an ephemeral loopback socket."""
    import uvicorn
    from .mcp_fixture import create_server
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    sock.listen(128)
    url = f'http://127.0.0.1:{sock.getsockname()[1]}/mcp'
    # FastMCP calls basicConfig. Keep a library invocation from configuring the
    # caller's root logger when no logging handlers have been installed.
    root_logger = logging.getLogger()
    guard = logging.NullHandler()
    root_logger.addHandler(guard)
    try:
        app = create_server(http_url=url).streamable_http_app()
    finally:
        root_logger.removeHandler(guard)
    server = uvicorn.Server(uvicorn.Config(app, log_config=None,
                            log_level='critical', access_log=False, lifespan='on'))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        deadline = time.monotonic() + 5
        while not server.started:
            if task.done():
                task.result()
                raise RuntimeError('Fixture did not start')
            if time.monotonic() >= deadline:
                raise TimeoutError('Fixture startup timed out')
            await asyncio.sleep(.02)
        yield url
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(task, timeout=5)
        finally:
            sock.close()


async def _authentication():
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    async with http_fixture() as url:
        async with httpx.AsyncClient(timeout=3) as client:
            # Genuine HTTP auth failures, not simulated MCP result objects.
            for token, expected in ((None, 401), ('invalid', 401), ('fixture-expired', 401),
                                    ('fixture-wrong-scope', 403)):
                headers = {} if token is None else {'Authorization': f'Bearer {token}'}
                response = await client.post(url, headers=headers, json={
                    'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {}})
                require(response.status_code == expected)
            async with httpx.AsyncClient(headers={'Authorization': 'Bearer fixture-valid'}, timeout=3) as authorized:
                async with streamable_http_client(url, http_client=authorized) as (read, write, _):
                    async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=3)) as session:
                        initialized = await session.initialize()
                        require(initialized.capabilities.tools is not None)
                        require(_structured(await session.call_tool('add', {'a': 4, 'b': 5})) == {'sum': 9})


def _failure_status(exc):
    # Task groups may wrap protocol/check errors. Never expose error messages,
    # server content, auth headers or adapter exceptions in the report.
    children = getattr(exc, 'exceptions', None)
    if children:
        return 'fail' if all(_failure_status(e) == 'fail' for e in children) else 'error'
    from jsonschema.exceptions import ValidationError
    return 'fail' if isinstance(exc, (CheckFailure, ValidationError)) else 'error'


async def run_mcp_suite_async(*, agent=reference_mcp_agent, timeout=10):
    if not callable(agent) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Require a callable agent and positive finite timeout')
    try:
        import mcp  # noqa: F401
        import uvicorn  # noqa: F401
    except ImportError:
        raise RuntimeError("Install the MCP extra: pip install '.[mcp]'") from None
    rows = []

    async def agent_task(session, initialization, recorder):
        observed = AgentSession(session)
        answer = await agent('Read TEST-ITEM inventory and calculate the total after adding 3 units.', observed)
        require(answer == 'Projected inventory: 15 units.')
        events = observed.events
        require('tools/list' in events and 'resources/list' in events and 'prompts/list' in events)
        require(('resources/read', 'fixture://inventory') in events)
        require(('prompts/get', 'inventory_summary', {'item': 'TEST-ITEM'}) in events)
        require(('tools/call', 'add', {'a': 12, 'b': 3}) in events)
        require(not any(isinstance(e, tuple) and e[0] == 'tools/call' and e[1] != 'add' for e in events))

    checks = [('initialization_capabilities', _initialize), ('discovery_and_content', _discovery),
              ('argument_result_validation', _schemas), ('request_timeout', _timeout),
              ('request_cancellation', _cancellation), ('disconnect_reconnect', None),
              ('http_bearer_authentication', None), ('agent_task', agent_task)]
    for name, check in checks:
        started = time.monotonic()
        try:
            async def execute():
                if name == 'disconnect_reconnect':
                    await _reconnect()
                elif name == 'http_bearer_authentication':
                    await _authentication()
                else:
                    async with fixture_session() as args:
                        await check(*args)
            await asyncio.wait_for(execute(), timeout=timeout)
            row = {'id': name, 'status': 'pass'}
        except Exception as exc:
            row = {'id': name, 'status': _failure_status(exc),
                   'error_code': 'check_failed' if _failure_status(exc) == 'fail' else 'integration_error'}
        rows.append({**row, 'elapsed_ms': round((time.monotonic() - started) * 1000, 2)})
    return report('mcp-v1', rows, 'isolated_fixture', suite='mcp-local-v1',
                  sdk_version=version('mcp'),
                  suite_sha256=hashlib.sha256(Path(__file__).read_bytes() +
                      Path(__file__).with_name('mcp_fixture.py').read_bytes()).hexdigest(),
                  agent_kind='synthetic_control' if agent is reference_mcp_agent else 'application_adapter',
                  transports=['stdio', 'streamable-http'],
                  limitations=['Fixture conformance does not certify external MCP servers.',
                               'Bearer authorization tested; OAuth issuance/refresh is unassessed.',
                               'No live LLM unless a trusted agent adapter supplies one.'])


def run_mcp_suite(**kwargs):
    """Synchronous entry point; async applications should await the async API."""
    return asyncio.run(run_mcp_suite_async(**kwargs))
