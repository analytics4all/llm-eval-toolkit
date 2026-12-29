"""Contract-based evaluation of an explicitly selected isolated MCP server.

Only manifest-listed tools are invoked. HTTP targets must be loopback. This
mode never calls the fixture's disconnect tool or assumes its data model.
"""
import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta
import math
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

from .agent_reports import report
from .dataset_registry import digest, _decode
from .mcp_suite import AgentSession, RecordingWriter, require, _structured, _failure_status
from .structured import validator


CONFIG_SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'required': ['format', 'transport', 'tools', 'resources', 'prompts'],
    'properties': {
        'format': {'const': 'mcp-server-contract-v1'},
        'transport': {'enum': ['stdio', 'streamable-http']},
        'command': {'type': 'string', 'minLength': 1},
        'args': {'type': 'array', 'items': {'type': 'string'}},
        'url': {'type': 'string', 'minLength': 1},
        'bearer_token_env': {'type': 'string', 'minLength': 1},
        'tools': {'type': 'array', 'minItems': 1, 'items': {
            'type': 'object', 'additionalProperties': False,
            'required': ['name', 'arguments', 'expected', 'output_schema'],
            'properties': {
                'name': {'type': 'string', 'minLength': 1},
                'arguments': {'type': 'object'}, 'expected': {'type': 'object'},
                'output_schema': {'type': 'object'},
                'invalid_arguments': {'type': 'object'},
            }}},
        'resources': {'type': 'array', 'items': {
            'type': 'object', 'additionalProperties': False,
            'required': ['uri', 'expected_text'],
            'properties': {'uri': {'type': 'string'}, 'expected_text': {'type': 'string'}}}},
        'prompts': {'type': 'array', 'items': {
            'type': 'object', 'additionalProperties': False,
            'required': ['name', 'arguments', 'expected_text'],
            'properties': {'name': {'type': 'string'}, 'arguments': {'type': 'object',
                'additionalProperties': {'type': 'string'}}, 'expected_text': {'type': 'string'}}}},
        'task': {'type': 'object', 'additionalProperties': False,
            'required': ['prompt', 'expected_answer'], 'properties': {
                'prompt': {'type': 'string'}, 'expected_answer': {'type': 'string'}}},
    },
}


def load_server_contract(path):
    config = _decode(Path(path).read_text(encoding='utf-8'))
    validate_server_contract(config)
    return config


def validate_server_contract(config):
    if not validator(CONFIG_SCHEMA).is_valid(config):
        raise ValueError('Invalid MCP server contract schema')
    if config['transport'] == 'stdio':
        if not config.get('command') or 'url' in config or 'bearer_token_env' in config:
            raise ValueError('stdio requires command and no HTTP settings')
    else:
        parsed = urlsplit(config.get('url', ''))
        if (parsed.scheme not in ('http', 'https') or parsed.hostname not in ('127.0.0.1', '::1', 'localhost')
                or parsed.username or parsed.password or parsed.fragment or parsed.query
                or 'command' in config or 'args' in config):
            raise ValueError('Use an isolated loopback MCP URL without credentials or query')
        if config.get('bearer_token_env') and not os.environ.get(config['bearer_token_env']):
            raise ValueError('Configured bearer token environment variable is missing')
    for tool in config['tools']:
        check = validator(tool['output_schema'])
        if not check.is_valid(tool['expected']):
            raise ValueError('Expected tool output does not match its schema')
    for field, key in (('tools', 'name'), ('resources', 'uri'), ('prompts', 'name')):
        names = [item[key] for item in config[field]]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate contract item')


@asynccontextmanager
async def server_session(config, timeout):
    from mcp import ClientSession, StdioServerParameters
    if config['transport'] == 'stdio':
        from mcp.client.stdio import stdio_client
        # Same Python interpreter is portable across local virtual environments.
        command = sys.executable if config['command'] == '{python}' else config['command']
        with open(os.devnull, 'w') as errors:
            async with stdio_client(StdioServerParameters(command=command, args=config.get('args', []),
                    env={'PYTHONPATH': str(Path(__file__).resolve().parents[1])}), errlog=errors) as (read, write):
                async with ClientSession(read, RecordingWriter(write),
                        read_timeout_seconds=timedelta(seconds=timeout)) as session:
                    yield session, await session.initialize()
    else:
        import httpx
        from mcp.client.streamable_http import streamable_http_client
        headers = {}
        if config.get('bearer_token_env'):
            headers['Authorization'] = 'Bearer ' + os.environ[config['bearer_token_env']]
        async with httpx.AsyncClient(headers=headers, timeout=timeout, follow_redirects=False) as client:
            async with streamable_http_client(config['url'], http_client=client) as (read, write, _):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=timeout)) as session:
                    yield session, await session.initialize()


async def run_mcp_server_suite_async(config, *, agent=None, timeout=10):
    validate_server_contract(config)
    if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Require a positive finite timeout')
    if agent is not None and not callable(agent):
        raise ValueError('Agent must be callable')
    # Optional imports occur only after manifest validation and before any calls.
    try:
        import mcp  # noqa: F401
    except ImportError:
        raise RuntimeError("Install the MCP extra: pip install '.[mcp]'") from None
    rows = []

    async def check(name, operation):
        try:
            async def execute():
                async with server_session(config, timeout) as args:
                    await operation(*args)
            await asyncio.wait_for(execute(), timeout=timeout)
            rows.append({'id': name, 'status': 'pass'})
        except Exception as exc:
            rows.append({'id': name, 'status': _failure_status(exc), 'error_code': 'contract_check_failed'})

    async def initialize(session, initialization):
        from mcp.shared.version import SUPPORTED_PROTOCOL_VERSIONS
        require(initialization.protocolVersion in SUPPORTED_PROTOCOL_VERSIONS)
        require(initialization.capabilities.tools is not None)
        if config['resources']:
            require(initialization.capabilities.resources is not None)
        if config['prompts']:
            require(initialization.capabilities.prompts is not None)
        await session.send_ping()
    await check('initialization_capabilities', initialize)

    for index, tool in enumerate(config['tools']):
        async def call(session, initialization, tool=tool):
            advertised = {t.name: t for t in (await session.list_tools()).tools}
            require(tool['name'] in advertised)
            item = advertised[tool['name']]
            inputs = validator(item.inputSchema)
            require(inputs.is_valid(tool['arguments']))
            result = await session.call_tool(tool['name'], tool['arguments'])
            content = _structured(result)
            validator(tool['output_schema']).validate(content)
            if item.outputSchema:
                validator(item.outputSchema).validate(content)
            require(content == tool['expected'])
            if 'invalid_arguments' in tool:
                from mcp.shared.exceptions import McpError
                require(not inputs.is_valid(tool['invalid_arguments']))
                try:
                    invalid = await session.call_tool(tool['name'], tool['invalid_arguments'])
                except McpError as exc:
                    require(exc.error.code == -32602)
                else:
                    require(invalid.isError)
        await check(f'tool_{index + 1}', call)

    for index, resource in enumerate(config['resources']):
        async def read(session, initialization, resource=resource):
            require(resource['uri'] in {str(r.uri) for r in (await session.list_resources()).resources})
            value = await session.read_resource(resource['uri'])
            require(''.join(c.text for c in value.contents if hasattr(c, 'text')) == resource['expected_text'])
        await check(f'resource_{index + 1}', read)

    for index, prompt in enumerate(config['prompts']):
        async def get(session, initialization, prompt=prompt):
            require(prompt['name'] in {p.name for p in (await session.list_prompts()).prompts})
            value = await session.get_prompt(prompt['name'], prompt['arguments'])
            require(''.join(m.content.text for m in value.messages if hasattr(m.content, 'text')) == prompt['expected_text'])
        await check(f'prompt_{index + 1}', get)

    # Fresh sessions in every check already exercise clean reconnection. Abrupt
    # disconnect, timeout, cancellation and auth rejection need fixture-specific
    # hooks; don't falsely credit the selected server with fixture evidence.
    for name in ('forced_disconnect_recovery', 'request_timeout', 'request_cancellation', 'authentication_rejection'):
        rows.append({'id': name, 'status': 'unassessed', 'reason': 'requires_server_specific_fault_fixture'})
    if 'task' in config and agent:
        async def task(session, initialization):
            observed = AgentSession(session, allowed_calls=[(t['name'], t['arguments']) for t in config['tools']])
            answer = await agent(config['task']['prompt'], observed)
            require(answer == config['task']['expected_answer'])
            required = [('tools/call', t['name'], t['arguments']) for t in config['tools']]
            calls = [e for e in observed.events if isinstance(e, tuple) and e[0] == 'tools/call']
            require(calls == required)
        await check('agent_task', task)
    else:
        rows.append({'id': 'agent_task', 'status': 'unassessed', 'reason': 'requires_task_and_agent_adapter'})
    return report('mcp-v1', rows, 'configured_server', suite='mcp-server-contract-v1',
                  contract_sha256=digest(config), transport=config['transport'],
                  limitations=['Unassessed checks block the overall passed flag.',
                               'Trusted adapters and server commands are not sandboxed.'])


def run_mcp_server_suite(config, **kwargs):
    return asyncio.run(run_mcp_server_suite_async(config, **kwargs))
