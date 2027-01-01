"""Bounded, commit-pinned GitHub reading. Repository code is never executed."""
from dataclasses import dataclass
import io
import json
from pathlib import PurePosixPath
import re
from urllib import error, parse, request
import zipfile

MAX_ARCHIVE = 25 * 1024 * 1024
MAX_TEXT = 2 * 1024 * 1024
MAX_FILE = 256 * 1024
MAX_FILES = 160
EXCLUDE = {'.git', 'node_modules', 'vendor', '.venv', 'venv', 'dist', 'build', '__pycache__'}
EXTENSIONS = {'.py', '.js', '.ts', '.tsx', '.jsx', '.html', '.md', '.json', '.jsonl', '.toml', '.yaml', '.yml', '.txt'}


class RepositoryError(ValueError):
    pass


@dataclass
class Snapshot:
    name: str
    url: str
    sha: str | None
    files: dict[str, str]
    total_files: int
    omitted: int = 0
    description_only: bool = False


def github_name(value):
    value = value.strip().rstrip('/').removesuffix('.git')
    if re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', value):
        name = value
    else:
        url = parse.urlsplit(value)
        if (url.scheme != 'https' or url.hostname != 'github.com' or url.username or url.password
                or url.port not in (None, 443) or url.query or url.fragment):
            raise RepositoryError('Enter a GitHub repository URL, for example https://github.com/owner/repo.')
        name = url.path.strip('/')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*', name):
        raise RepositoryError('Use the repository root URL, without a file or branch path.')
    return name


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _read(url, limit, timeout=25):
    req = request.Request(url, headers={'User-Agent': 'llm-eval-toolkit-workbench', 'Accept': 'application/vnd.github+json'})
    try:
        with request.build_opener(NoRedirect()).open(req, timeout=timeout) as stream:
            data = stream.read(limit + 1)
    except error.HTTPError as exc:
        message = {404: 'Repository not found or not publicly accessible.',
                   403: 'GitHub rejected the request. Its API rate limit may have been reached.',
                   429: 'GitHub rate limit reached. Try again later.'}.get(exc.code, 'GitHub could not read this repository.')
        raise RepositoryError(message) from None
    except (OSError, ValueError):
        raise RepositoryError('Could not reach GitHub. Check your connection and repository URL.') from None
    if len(data) > limit:
        raise RepositoryError('Repository exceeds the download limit. Try a smaller repository.')
    return data


def _priority(path):
    name = PurePosixPath(path).name.lower()
    if name in ('readme.md', 'skill.md', 'pyproject.toml', 'package.json', 'index.html'):
        return 0, path.count('/'), path
    if any(s in path.lower() for s in ('test', 'prompt', 'mcp', 'server', 'app', 'agent', 'schema')):
        return 1, path.count('/'), path
    return 2, path.count('/'), path


def read_archive(data, name, sha):
    files, omitted, total, budget = {}, 0, 0, MAX_TEXT
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
            if len(members) > 20000 or sum(m.file_size for m in members) > 250 * 1024 * 1024:
                raise RepositoryError('Repository archive is too large to inspect safely.')
            candidates, seen_paths = [], set()
            for member in members:
                if member.is_dir():
                    continue
                parts = PurePosixPath(member.filename).parts
                if len(parts) < 2 or any(p in ('..', '') for p in parts) or member.filename.startswith('/'):
                    raise RepositoryError('Invalid repository archive paths.')
                path = '/'.join(parts[1:])
                if path in seen_paths:
                    raise RepositoryError('Duplicate repository archive paths.')
                seen_paths.add(path)
                total += 1
                # Symlinks are never followed or materialized. No archive entries
                # are extracted to disk; selected regular text is read in memory.
                mode = member.external_attr >> 16
                if ((mode & 0o170000) == 0o120000 or any(p in EXCLUDE for p in parts)
                        or PurePosixPath(path).suffix.lower() not in EXTENSIONS
                        or PurePosixPath(path).name.startswith('.env')
                        or member.file_size > MAX_FILE):
                    omitted += 1
                    continue
                candidates.append((path, member))
            for path, member in sorted(candidates, key=lambda pair: _priority(pair[0])):
                if len(files) >= MAX_FILES or member.file_size > budget:
                    omitted += 1
                    continue
                raw = archive.read(member)
                if b'\0' in raw:
                    omitted += 1
                    continue
                try:
                    text = raw.decode('utf-8')
                except UnicodeError:
                    omitted += 1
                    continue
                files[path] = text
                budget -= len(raw)
    except (zipfile.BadZipFile, RuntimeError, OSError):
        raise RepositoryError('GitHub returned an unreadable archive.') from None
    if not files:
        raise RepositoryError('No supported text files were found in this repository.')
    return Snapshot(name, 'https://github.com/' + name, sha, files, total, omitted)


def fetch_repository(value):
    name = github_name(value)
    metadata = json.loads(_read('https://api.github.com/repos/' + name, 1024 * 1024))
    branch = metadata.get('default_branch')
    if not isinstance(branch, str):
        raise RepositoryError('This repository has no readable default branch.')
    commit = json.loads(_read('https://api.github.com/repos/' + name + '/commits/' + parse.quote(branch, safe=''), 2 * 1024 * 1024))
    sha = commit.get('sha')
    if not isinstance(sha, str) or not re.fullmatch(r'[a-f0-9]{40}', sha):
        raise RepositoryError('Could not pin the repository to a commit.')
    archive = _read('https://codeload.github.com/' + name + '/zip/' + sha, MAX_ARCHIVE)
    return read_archive(archive, name, sha)


def search_repositories(query, page=1):
    """Search public GitHub metadata; never turn a query into a command or URL."""
    if (not isinstance(query, str) or not 2 <= len(query.strip()) <= 200
            or any(ord(c) < 32 for c in query) or type(page) is not int or not 1 <= page <= 10):
        raise ValueError('Enter 2–200 characters to search GitHub (pages 1–10).')
    params = parse.urlencode({'q': query.strip(), 'page': page, 'per_page': 8})
    try:
        data = json.loads(_read('https://api.github.com/search/repositories?' + params, 1024 * 1024))
        results = []
        for item in data['items'][:8]:
            if item.get('private'):
                continue
            name = github_name(item['full_name'])
            results.append({'name': name, 'url': 'https://github.com/' + name,
                'description': str(item.get('description') or '')[:1000],
                'language': str(item.get('language') or ''),
                'stars': item.get('stargazers_count', 0), 'archived': bool(item.get('archived'))})
        return {'repositories': results, 'page': page, 'total_count': data['total_count'],
                'incomplete': bool(data.get('incomplete_results'))}
    except (KeyError, TypeError, json.JSONDecodeError):
        raise RepositoryError('GitHub returned unreadable search results.') from None
