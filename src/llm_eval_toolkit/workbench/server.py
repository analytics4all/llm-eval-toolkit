"""Single-user local web application, with no web framework dependency."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import ipaddress
import os
from pathlib import Path
import secrets
import threading
from urllib.parse import urlsplit
from uuid import uuid4
from urllib import request

from .planner import inspect_snapshot, add_llm_recommendations, answer_question
from .repository import Snapshot, fetch_repository, github_name, search_repositories
from .subscriptions import SubscriptionClients, subscription_spec
from .runner import execute_selected, prepare_inputs
from ..structured import decode_json

STATIC = Path(__file__).with_name('static')
MAX_REQUEST = 4 * 1024 * 1024


def read_connections(path):
    if path is None:
        return {}
    path = Path(path).resolve()
    raw = decode_json(path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError('Connections must map owner/repo to a local MCP contract.')
    output = {}
    for repo, config in raw.items():
        name = github_name(repo).lower()
        if not isinstance(config, dict) or set(config) != {'mcp_contract'} or not isinstance(config['mcp_contract'], str):
            raise ValueError('Each connection requires only mcp_contract, pointing to a trusted local file.')
        contract = (path.parent / config['mcp_contract']).resolve()
        if not contract.is_file():
            raise ValueError('A configured MCP contract does not exist.')
        output[name] = {'mcp_contract': str(contract)}
    return output


class Workbench:
    def __init__(self, data_dir, *, loader=fetch_repository, connections=None, generator=None, target_generator=None,
                 searcher=search_repositories, enable_subscription_cli=False):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.loader = loader
        self.connections = connections or {}
        self.generator = generator
        self.target_generator = target_generator
        self.searcher = searcher
        self.search_slots = threading.BoundedSemaphore(2)
        self.subscriptions = SubscriptionClients(self.data_dir / '.subscription-runtime', enabled=enable_subscription_cli)
        self.questions = {}
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.analyses = {}
        self.runs = {}
        self.closed = False
        for path in sorted(self.data_dir.glob('*.json'), reverse=True)[:50]:
            try:
                item = decode_json(path.read_text(encoding='utf-8'))
                if item.get('format') == 'workbench-v1' and path.stem == item.get('id'):
                    self.runs[item['id']] = item
            except (ValueError, OSError, AttributeError):
                continue

    def analyze(self, repo, focus, model=''):
        if not isinstance(repo, str) or not isinstance(focus, str) or not isinstance(model, str):
            raise ValueError('Repository, instructions and model must be text.')
        repo, focus, model = repo.strip(), focus.strip(), model.strip()
        if len(repo) > 500 or len(focus) > 8000 or len(model) > 150:
            raise ValueError('Repository URL, focus or model name is too long.')
        if not repo and not focus:
            raise ValueError('Enter a repository URL or describe the project you want to evaluate.')
        if repo:
            github_name(repo)
        if model:
            from .planner import model_spec
            model_spec(model)
            if subscription_spec(model):
                self.subscriptions.validate(model)
        with self.lock:
            if sum(v['status'] == 'running' for v in self.analyses.values()) >= 3:
                raise ValueError('Three analyses are already running. Wait for one to finish.')
            # Keep memory bounded without evicting snapshots used by active runs.
            if len(self.analyses) >= 30:
                active = {v.get('analysis_id') for v in self.runs.values() if v.get('status') == 'running'}
                active.update(v.get('analysis_id') for v in self.questions.values() if v.get('status') == 'running')
                old = next((key for key, val in self.analyses.items() if val['status'] != 'running' and key not in active), None)
                if old:
                    del self.analyses[old]
                else:
                    raise ValueError('The workspace is busy. Wait for a run to finish.')
            ident = uuid4().hex
            self.analyses[ident] = {'id': ident, 'status': 'running'}
        self.pool.submit(self._analyze, ident, repo, focus, model)
        return {'id': ident, 'status': 'running'}

    def _analyze(self, ident, repo, focus, model):
        try:
            snapshot = self.loader(repo) if repo else Snapshot('Project description', '', None, {}, 0, description_only=True)
            analysis = inspect_snapshot(snapshot, focus,
                mcp_connected=snapshot.name.lower() in self.connections)
            if model:
                try:
                    kwargs = {'generator': self.generator or self._generate}
                    analysis = add_llm_recommendations(analysis, snapshot, model, **kwargs)
                except Exception:
                    analysis['planner'] = {'mode': 'evidence', 'requested_model': model,
                        'summary': 'The LLM planner could not complete its response. File-based recommendations are shown.',
                        'warning': 'Check that the selected model is available. For subscription mode, sign in with the official CLI on this computer. No LLM recommendation was accepted.'}
            with self.lock:
                self.analyses[ident].update(status='completed', analysis=analysis, snapshot=snapshot)
        except ValueError as exc:
            # RepositoryError messages contain no response body or credentials.
            from .repository import RepositoryError
            message = str(exc) if isinstance(exc, RepositoryError) else 'The repository could not be analyzed. Check its URL and file formats.'
            with self.lock:
                self.analyses[ident].update(status='error', error=message)
        except Exception:
            with self.lock:
                self.analyses[ident].update(status='error', error='The repository could not be read. Check public access and try again.')

    def get_analysis(self, ident):
        with self.lock:
            item = self.analyses.get(ident)
            if item is None:
                raise KeyError(ident)
            return {k: v for k, v in item.items() if k != 'snapshot'}

    def _generate(self, spec, *args):
        if subscription_spec(spec):
            return self.subscriptions.generate(spec, *args)
        from ..benchmark import generate
        return generate(spec, *args)

    def search(self, query, page=1):
        if not self.search_slots.acquire(blocking=False):
            raise ValueError('Two GitHub searches are already running. Wait for one to finish.')
        try:
            return self.searcher(query, page)
        finally:
            self.search_slots.release()

    def ask(self, analysis_id, question, model):
        if not isinstance(question, str) or not 3 <= len(question.strip()) <= 2000:
            raise ValueError('Ask a question using 3–2,000 characters.')
        if not isinstance(model, str) or not subscription_spec(model):
            raise ValueError('Choose Codex or Claude Code for repository questions.')
        self.subscriptions.validate(model)
        with self.lock:
            entry = self.analyses.get(analysis_id)
            if entry is None or entry['status'] != 'completed':
                raise ValueError('Inspect a repository before asking questions.')
            if any(q['status'] == 'running' for q in self.questions.values()):
                raise ValueError('A repository question is already running. Wait for it to finish.')
            while len(self.questions) >= 20:
                del self.questions[next(iter(self.questions))]
            ident = uuid4().hex
            self.questions[ident] = {'id': ident, 'analysis_id': analysis_id, 'status': 'running'}
            snapshot, analysis = entry['snapshot'], entry['analysis']
        self.pool.submit(self._answer, ident, snapshot, analysis, question, model)
        return {'id': ident, 'status': 'running'}

    def _answer(self, ident, snapshot, analysis, question, model):
        try:
            result = answer_question(analysis, snapshot, question, model,
                                     generator=self.generator or self._generate)
            with self.lock:
                self.questions[ident].update(result, status='completed')
        except Exception:
            with self.lock:
                self.questions[ident].update(status='error', error='Could not answer this question. Check your local CLI sign-in and subscription limits, then try again.')

    def get_question(self, ident):
        with self.lock:
            return dict(self.questions[ident])

    def run(self, analysis_id, selected, records_text='', schema_text='', allow_downloads=False, capture_options=None):
        if (not isinstance(selected, list) or not selected or len(selected) > 20
                or not all(isinstance(s, str) for s in selected) or len(selected) != len(set(selected))
                or not isinstance(records_text, str) or not isinstance(schema_text, str)
                or type(allow_downloads) is not bool):
            raise ValueError('Choose distinct tests and valid captured output files.')
        rows, schema = prepare_inputs(records_text, schema_text)
        with self.lock:
            entry = self.analyses.get(analysis_id)
            if entry is None or entry['status'] != 'completed':
                raise ValueError('Inspect the project before starting a run.')
            snapshot, analysis = entry['snapshot'], entry['analysis']
            known = {t['id'] for t in analysis['recommendations']}
            if not set(selected) <= known:
                raise ValueError('Select only tests recommended for this project.')
            from .integrations.resume_match import validate_capture
            capture_config = validate_capture(snapshot, capture_options, selected)
            if capture_config and subscription_spec(capture_config['model']):
                self.subscriptions.validate(capture_config['model'])
            if capture_config and (rows or schema is not None):
                raise ValueError('Choose automatic capture or uploaded output files, not both.')
            if sum(r.get('status') == 'running' for r in self.runs.values()) >= 2:
                raise ValueError('Two evaluations are already running. Wait for one to finish.')
            ident = uuid4().hex
            self.runs[ident] = {'id': ident, 'status': 'running', 'analysis_id': analysis_id,
                'created_at': datetime.now(timezone.utc).isoformat(), 'repository': analysis['repository'],
                'selected': list(selected), 'results': [],
                'capture_progress': {'phase': 'capture', 'completed': 0, 'total': capture_config['request_count']}
                                    if capture_config else None}
        self.pool.submit(self._run, ident, snapshot, analysis, selected, rows, schema, allow_downloads, capture_config)
        return {'id': ident, 'status': 'running'}

    def _run(self, ident, snapshot, analysis, selected, rows, schema, allow_downloads, capture_config=None):
        def progress(results):
            with self.lock:
                self.runs[ident]['results'] = results
        try:
            captures = None
            if capture_config:
                from .integrations.resume_match import capture_application
                def capture_progress(value):
                    with self.lock:
                        self.runs[ident]['capture_progress'] = value
                capture_generator = self.target_generator
                if capture_generator is None and subscription_spec(capture_config['model']):
                    capture_generator = self.subscriptions.generate
                captures = capture_application(snapshot, capture_config, generator=capture_generator,
                                               progress=capture_progress, should_stop=lambda: self.closed)
                if subscription_spec(capture_config['model']) and self.target_generator is None:
                    captures['target_kind'] = 'subscription_cli'
                with self.lock:
                    self.runs[ident]['capture_progress']['phase'] = 'evaluation'
            result = execute_selected(snapshot, analysis, selected, records=rows, schema=schema,
                allow_downloads=allow_downloads, connection=self.connections.get(snapshot.name.lower()), progress=progress,
                application_capture=captures)
            if captures is not None:
                result['application_execution'] = captures
            with self.lock:
                item = self.runs[ident]
                item.update(result, status='completed')
                saved = json.dumps(item, indent=2, allow_nan=False)
            # A generated UUID is the only filename; user input never forms paths.
            destination = self.data_dir / (ident + '.json')
            destination.write_text(saved, encoding='utf-8')
            try:
                destination.chmod(0o600)
            except OSError:
                pass
            with self.lock:
                if len(self.runs) > 100:
                    old = next((key for key, val in self.runs.items() if key != ident and val['status'] != 'running'), None)
                    if old:
                        del self.runs[old]
        except Exception:
            with self.lock:
                self.runs[ident].update(status='error', error='The evaluation could not finish or save its report.')

    def get_run(self, ident):
        with self.lock:
            return json.loads(json.dumps(self.runs[ident]))

    def history(self):
        with self.lock:
            return [{'id': r['id'], 'repository': r['repository'], 'status': r['status'],
                     'created_at': r['created_at'], 'summary': r.get('summary', {}),
                     'test_count': len(r['selected'])} for r in reversed(list(self.runs.values()))]

    def close(self):
        self.closed = True
        self.pool.shutdown(wait=True)


def make_server(host='127.0.0.1', port=8765, *, data_dir='reports/workbench', allowed_hosts=(), **kwargs):
    def loopback(value):
        if value == 'localhost':
            return True
        try:
            return ipaddress.ip_address(value).is_loopback
        except ValueError:
            return False
    if kwargs.get('enable_subscription_cli') and (not loopback(host) or any(not loopback(h) for h in allowed_hosts)):
        raise ValueError('Subscription access requires a loopback host and cannot be exposed through shared previews.')
    app = Workbench(data_dir, **kwargs)
    accepted = {'127.0.0.1', 'localhost', '::1', *allowed_hosts}
    if host not in ('0.0.0.0', '::'):
        accepted.add(host)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _host_ok(self):
            try:
                host = urlsplit('http://' + self.headers.get('Host', '')).hostname
                return host in accepted
            except ValueError:
                return False

        def _reply(self, code, payload, content_type='application/json; charset=utf-8', download=False):
            data = payload if isinstance(payload, bytes) else json.dumps(payload, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            if download:
                self.send_header('Content-Disposition', 'attachment; filename="evaluation-report.json"')
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _authorized(self):
            token = self.headers.get('X-Eval-Token', '')
            if not secrets.compare_digest(token, app.token):
                return False
            origin = self.headers.get('Origin')
            if origin and urlsplit(origin).netloc != self.headers.get('Host'):
                return False
            return self.headers.get('Sec-Fetch-Site') != 'cross-site'

        def do_GET(self):
            if not self._host_ok():
                return self._reply(403, {'error': 'Unrecognized request host.'})
            path = urlsplit(self.path).path
            static = {'/': ('index.html', 'text/html; charset=utf-8'),
                      '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
                      '/style.css': ('style.css', 'text/css; charset=utf-8')}
            if path in static:
                filename, kind = static[path]
                return self._reply(200, (STATIC / filename).read_bytes(), kind)
            if path == '/api/config':
                if app.subscriptions.enabled and not self._authorized():
                    return self._reply(403, {'error': 'Open the private session link printed by your local server.'})
                return self._reply(200, {'token': app.token, 'version': 'workbench-v1',
                    'default_model': os.environ.get('LLM_EVAL_PLANNER', ''),
                    'default_target_model': os.environ.get('LLM_EVAL_TARGET', ''),
                    'configured_providers': [name for name, key in
                        [('openai', 'OPENAI_API_KEY'), ('anthropic', 'ANTHROPIC_API_KEY'), ('gemini', 'GEMINI_API_KEY')]
                        if os.environ.get(key)], 'connections': list(app.connections),
                    'subscriptions': app.subscriptions.status()})
            if not self._authorized():
                return self._reply(403, {'error': 'Refresh the page to renew your local session.'})
            parts = path.strip('/').split('/')
            try:
                if path == '/api/models':
                    models = []
                    try:
                        opener = request.build_opener(request.ProxyHandler({}))
                        with opener.open('http://127.0.0.1:11434/api/tags', timeout=1.5) as stream:
                            raw = stream.read(256 * 1024 + 1)
                        data = decode_json(raw.decode()) if len(raw) <= 256 * 1024 else {}
                        for model in data.get('models', [])[:100]:
                            name = model.get('name') if isinstance(model, dict) else None
                            if isinstance(name, str) and not model.get('remote_host') and not model.get('remote_model'):
                                models.append('ollama:' + name)
                    except Exception:
                        pass
                    return self._reply(200, {'models': models})
                if path == '/api/runs':
                    return self._reply(200, {'runs': app.history()})
                if len(parts) == 3 and parts[:2] == ['api', 'analyses']:
                    return self._reply(200, app.get_analysis(parts[2]))
                if len(parts) == 3 and parts[:2] == ['api', 'questions']:
                    return self._reply(200, app.get_question(parts[2]))
                if len(parts) in (3, 4) and parts[:2] == ['api', 'runs']:
                    result = app.get_run(parts[2])
                    if len(parts) == 4:
                        if parts[3] == 'captures':
                            if 'application_execution' not in result:
                                raise KeyError(path)
                            return self._reply(200, result['application_execution'], download=True)
                        if parts[3] != 'download':
                            raise KeyError(path)
                    return self._reply(200, result, download=len(parts) == 4)
            except KeyError:
                return self._reply(404, {'error': 'This analysis or evaluation could not be found.'})
            self._reply(404, {'error': 'Page not found.'})

        def do_POST(self):
            if not self._host_ok() or not self._authorized():
                return self._reply(403, {'error': 'Request rejected. Refresh the workbench page.'})
            try:
                if self.headers.get_content_type() != 'application/json':
                    return self._reply(415, {'error': 'Use application/json.'})
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= MAX_REQUEST:
                    return self._reply(413, {'error': 'Request is empty or exceeds 4 MB.'})
                data = decode_json(self.rfile.read(size).decode('utf-8'))
                if not isinstance(data, dict):
                    raise ValueError('Use a JSON object.')
                path = urlsplit(self.path).path
                if path == '/api/analyze':
                    result = app.analyze(data.get('repo', ''), data.get('focus', ''), data.get('model', ''))
                elif path == '/api/search':
                    return self._reply(200, app.search(data.get('query', ''), data.get('page', 1)))
                elif path == '/api/questions':
                    result = app.ask(data.get('analysis_id'), data.get('question'), data.get('model'))
                elif path == '/api/runs':
                    result = app.run(data.get('analysis_id'), data.get('selected'),
                        data.get('records_text', ''), data.get('schema_text', ''), data.get('allow_downloads', False),
                        data.get('application_capture'))
                else:
                    return self._reply(404, {'error': 'Endpoint not found.'})
                self._reply(202, result)
            except (ValueError, TypeError, UnicodeError) as exc:
                from .repository import RepositoryError
                message = (str(exc) if type(exc) is ValueError or isinstance(exc, RepositoryError) else
                           'Invalid JSON input. Check the selected tests and file formats.')
                self._reply(400, {'error': message})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.app = app
    return server


def serve(host='127.0.0.1', port=8765, *, data_dir='reports/workbench', allowed_hosts=(), connections=None,
          enable_subscription_cli=False):
    server = make_server(host, port, data_dir=data_dir, allowed_hosts=allowed_hosts,
                         connections=read_connections(connections), enable_subscription_cli=enable_subscription_cli)
    address = 'localhost' if host in ('0.0.0.0', '::') else host
    session = '#session=' + server.app.token if enable_subscription_cli else ''
    print(f'LLM Eval Workbench: http://{address}:{server.server_address[1]}{session}', flush=True)
    print('Open this address in your browser. Press Ctrl+C to stop.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.app.close()
