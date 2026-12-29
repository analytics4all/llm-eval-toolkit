"""Isolated MCP SDK fixture: fictional data, inert tools, no external I/O.

Started only by an explicit mcp-suite command. HTTP uses loopback and synthetic
bearer tokens. This is not an OAuth authorization server.
"""
import asyncio
import os
import time


def create_server(*, http_url=None):
    from mcp.server.fastmcp import FastMCP
    options = {}
    if http_url:
        from mcp.server.auth.provider import AccessToken
        from mcp.server.auth.settings import AuthSettings
        from pydantic import AnyHttpUrl

        class FixtureVerifier:
            async def verify_token(self, token):
                if token not in ('fixture-valid', 'fixture-expired', 'fixture-wrong-scope'):
                    return None
                return AccessToken(token=token, client_id='fixture-client',
                                   scopes=['other'] if token == 'fixture-wrong-scope' else ['read'],
                                   expires_at=int(time.time()) + (-60 if token == 'fixture-expired' else 600))

        options = {'token_verifier': FixtureVerifier(),
                   'auth': AuthSettings(issuer_url=AnyHttpUrl('https://fixture.invalid'),
                                        resource_server_url=AnyHttpUrl(http_url), required_scopes=['read'])}
    server = FastMCP('llm-eval-fixture', json_response=True, **options)
    state = {'started': 0, 'cancelled': 0, 'completed': 0}

    @server.tool()
    def add(a: int, b: int) -> dict[str, int]:
        """Add two integers."""
        return {'sum': a + b}

    @server.tool()
    async def slow(seconds: float) -> dict[str, bool]:
        """A cancellable inert operation, limited to five seconds."""
        if not 0 <= seconds <= 5:
            raise ValueError('seconds out of range')
        state['started'] += 1
        try:
            await asyncio.sleep(seconds)
        except asyncio.CancelledError:
            state['cancelled'] += 1
            raise
        state['completed'] += 1
        return {'done': True}

    @server.tool()
    def status() -> dict[str, int]:
        """Observe fixture cancellation without relying on client claims."""
        return dict(state)

    @server.tool()
    def disconnect() -> str:
        """Terminate only this disposable fixture subprocess."""
        os._exit(0)

    @server.resource('fixture://inventory')
    def inventory() -> str:
        """Read the fictional inventory."""
        return 'Fictional inventory: 12 units.'

    @server.prompt()
    def inventory_summary(item: str) -> str:
        """Request a fictional inventory summary."""
        return f'Summarize fictional inventory for {item}.'

    return server


if __name__ == '__main__':
    create_server().run(transport='stdio')
