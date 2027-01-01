"""Owner-enabled local CLI sessions. Credentials are never read or copied here."""
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import threading

from ..diagnostics import GenerationError

PROVIDERS = {'codex': 'codex', 'claude-code': 'claude'}
MAX_OUTPUT = 1024 * 1024


def subscription_spec(value):
    provider, _, model = value.partition(':')
    return provider in PROVIDERS and bool(re.fullmatch(r'[A-Za-z0-9][\w.:-]{0,100}', model))


def _environment():
    # No API keys, bearer-token overrides, alternate API endpoints, or process
    # injection variables. CLI-owned login stores stay in the user's home.
    names = {'PATH', 'HOME', 'USER', 'USERPROFILE', 'SYSTEMROOT', 'LANG', 'LC_ALL',
             'TMPDIR', 'TEMP', 'TMP', 'CODEX_HOME', 'CLAUDE_CONFIG_DIR',
             'XDG_CONFIG_HOME', 'XDG_DATA_HOME', 'XDG_CACHE_HOME',
             'HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY', 'http_proxy', 'https_proxy', 'no_proxy',
             'SSL_CERT_FILE', 'SSL_CERT_DIR', 'REQUESTS_CA_BUNDLE', 'NODE_EXTRA_CA_CERTS'}
    return {k: v for k, v in os.environ.items() if k in names}


class SubscriptionClients:
    def __init__(self, scratch, *, enabled=False):
        self.enabled = enabled
        self.scratch = Path(scratch)
        self.executables = {name: shutil.which(binary) for name, binary in PROVIDERS.items()}
        self.busy = threading.BoundedSemaphore(1)

    def status(self):
        return [{'id': name, 'installed': bool(path), 'enabled': self.enabled,
                 'label': 'Codex subscription' if name == 'codex' else 'Claude Code subscription'}
                for name, path in self.executables.items()]

    def validate(self, spec):
        if not subscription_spec(spec):
            raise ValueError('Choose codex:default or claude-code:default (or a model name).')
        if not self.enabled:
            raise ValueError('Subscription access is disabled. Start locally with --enable-subscription-cli.')
        provider = spec.split(':', 1)[0]
        if not self.executables[provider]:
            raise ValueError('Install the selected official CLI and sign in with your subscription on this computer.')

    def _run(self, args, cwd, prompt='', timeout=15):
        with (cwd / 'output.log').open('w+b') as output:
            try:
                proc = subprocess.Popen(args, cwd=cwd, env=_environment(), stdin=subprocess.PIPE,
                    stdout=output, stderr=subprocess.DEVNULL, start_new_session=os.name == 'posix')
                try:
                    proc.communicate(prompt.encode(), timeout=timeout)
                except subprocess.TimeoutExpired:
                    if os.name == 'posix':
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                    proc.wait()
                    raise GenerationError('infrastructure_error', 'subscription_timeout') from None
                output.seek(0)
                raw = output.read(MAX_OUTPUT + 1)
                if proc.returncode or len(raw) > MAX_OUTPUT:
                    raise GenerationError('infrastructure_error', 'subscription_cli_failed')
                return raw.decode('utf-8')
            except (OSError, UnicodeError):
                raise GenerationError('infrastructure_error', 'subscription_cli_unavailable') from None

    def generate(self, spec, prompt, limit=4096, timeout=120):
        self.validate(spec)
        if not isinstance(prompt, str) or len(prompt) > 120000:
            raise ValueError('The subscription request is too large.')
        if not self.busy.acquire(blocking=False):
            raise ValueError('A subscription request is already running. Wait for it to finish.')
        try:
            self.scratch.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.scratch.chmod(0o700)
            with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
                cwd = Path(temporary)
                provider, model = spec.split(':', 1)
                executable = self.executables[provider]
                if provider == 'codex':
                    # Fail closed on old versions instead of dropping isolation flags.
                    help_text = self._run([executable, 'exec', '--help'], cwd)
                    if any(flag not in help_text for flag in ('--ignore-user-config', '--ephemeral', '--strict-config', '--ignore-rules')):
                        raise ValueError('Update Codex CLI: this adapter needs isolated config, ephemeral sessions and strict config validation.')
                    self._run([executable, 'login', 'status'], cwd)
                    # Codex may write login status to stderr; check it separately
                    # using a forced ChatGPT login mode on the inference request.
                    args = [executable, 'exec', '--ignore-user-config', '--ignore-rules', '--strict-config', '--ephemeral',
                            '--skip-git-repo-check', '--sandbox', 'read-only', '--json']
                    settings = ['forced_login_method="chatgpt"', 'approval_policy="never"',
                        'project_doc_max_bytes=0', 'web_search="disabled"', 'mcp_servers={}',
                        'skills.include_instructions=false', 'skills.bundled.enabled=false',
                        'plugins._default.enabled=false', 'tools.update_plan.enabled=false']
                    disabled = ['shell_tool', 'unified_exec', 'apps', 'plugins', 'hooks',
                        'browser_use', 'browser_use_external', 'computer_use', 'image_generation',
                        'view_image', 'multi_agent', 'multi_agent_v2', 'skill_search', 'tool_suggest',
                        'code_mode', 'code_mode_host', 'artifact', 'memories', 'goals']
                    for key in settings:
                        args += ['-c', key]
                    for feature in disabled:
                        args += ['--disable', feature]
                    if model != 'default':
                        args += ['--model', model]
                    args += ['-']
                    raw = self._run(args, cwd, prompt, min(timeout, 300))
                    messages = []
                    for line in raw.splitlines():
                        event = json.loads(line)
                        item = event.get('item', {})
                        if event.get('type') in ('error', 'turn.failed'):
                            raise GenerationError('infrastructure_error', 'subscription_request_failed')
                        if item.get('type') in ('command_execution', 'mcp_tool_call', 'web_search', 'file_change'):
                            raise GenerationError('infrastructure_error', 'unexpected_subscription_tool_use')
                        if event.get('type') == 'item.completed' and item.get('type') == 'agent_message':
                            messages.append(item['text'])
                    text = messages[-1] if messages else ''
                else:
                    help_text = self._run([executable, '--help'], cwd)
                    required = ['--tools', '--strict-mcp-config', '--setting-sources', '--no-session-persistence', '--disable-slash-commands']
                    if any(flag not in help_text for flag in required):
                        raise ValueError('Update Claude Code: this adapter requires isolated, tool-free print mode.')
                    login = json.loads(self._run([executable, 'auth', 'status', '--json'], cwd))
                    if not login.get('loggedIn') or login.get('authMethod') != 'claude.ai':
                        raise ValueError('Run claude auth login and choose your Claude subscription. API billing is not used here.')
                    # --bare disables OAuth/keychain auth, so it must not be used
                    # with a subscription. Keep login, disable execution instead.
                    args = [executable, '-p', '--tools', '', '--strict-mcp-config', '--disable-slash-commands',
                            '--mcp-config', '{"mcpServers":{}}', '--setting-sources', '',
                            '--settings', '{"disableAllHooks":true,"disableSkillShellExecution":true,"autoMemoryEnabled":false,"forceLoginMethod":"claudeai"}',
                            '--no-session-persistence', '--output-format', 'json']
                    if model != 'default':
                        args += ['--model', model]
                    data = json.loads(self._run(args, cwd, prompt, min(timeout, 300)))
                    if data.get('is_error'):
                        raise GenerationError('infrastructure_error', 'subscription_request_failed')
                    text = data.get('result', '')
                if not isinstance(text, str) or not text.strip() or len(text) > 128 * 1024:
                    raise GenerationError('model_failure', 'invalid_subscription_response')
                return text, None, None
        except (json.JSONDecodeError, KeyError, TypeError):
            raise GenerationError('infrastructure_error', 'invalid_subscription_envelope') from None
        finally:
            self.busy.release()
