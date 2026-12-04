from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Iterator
from urllib.parse import parse_qs
import json

import pytest

from gear_agent.cli import run_cli
from tests.test_rustxng_managed import config_at, events, managed_text, native
from gear_agent.rustxng_manager import build_rustxng_manager


@pytest.fixture
def endpoint(tmp_path: Path) -> Iterator[tuple[Path, dict[str, object], list[str]]]:
    calls: list[str] = []
    config: dict[str, object] = {'version': 'RustXNG 0.26.0', 'engines': [],
                                'brand': {'GIT_URL': 'https://github.com/sahenjp/RustXNG'}}
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            calls.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'OK' if self.path.endswith('healthz') else json.dumps(config).encode())

        def do_POST(self) -> None:
            calls.append(self.path)
            form = parse_qs(self.rfile.read(int(self.headers['Content-Length'])).decode())
            assert form == {'q': ['日本語'], 'format': ['json'], 'max_results': ['5'], 'include_raw_content': ['0']}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({'query': '日本語', 'results': [], 'unresponsive_engines': []}).encode())

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01})
        thread.start()
        path = tmp_path / 'gear.toml'
        path.write_text('[web_search]\nprovider="rustxng"\nmax_results=20\ntimeout_seconds=3\n'
                        '[web_search.rustxng]\nmode="external"\n'
                        f'base_url="http://127.0.0.1:{server.server_port}/secret-prefix"\n')
        try:
            yield path, config, calls
        finally:
            server.shutdown()
            thread.join()


def test_check_then_explicit_search(endpoint: tuple[Path, dict[str, object], list[str]],
                                    capsys: pytest.CaptureFixture[str]) -> None:
    path, _, calls = endpoint
    argv = ['--config', str(path), 'rustxng', 'check']
    assert run_cli(argv, {}) == 0
    assert calls == ['/secret-prefix/healthz', '/secret-prefix/config']
    out = capsys.readouterr().out
    assert 'not advertised' in out and 'secret-prefix' not in out
    assert run_cli(argv + ['--search-query', '日本語'], {}) == 0
    assert calls[2:] == ['/secret-prefix/healthz', '/secret-prefix/config', '/secret-prefix/search']
    assert '0 results' in capsys.readouterr().out


@pytest.mark.parametrize('override', [{'formats': ['html']}, {'brand': {}}, {'version': 'not-rustxng'}])
def test_failed_config_prevents_search(endpoint: tuple[Path, dict[str, object], list[str]],
                                       override: dict[str, object]) -> None:
    path, config, calls = endpoint
    config.update(override)
    assert run_cli(['--config', str(path), 'rustxng', 'check', '--search-query', '日本語'], {}) == 1
    assert len(calls) == 2


def test_managed_check_only_contacts_owned_running_service(
    tmp_path: Path, native: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    binary, settings, record = native
    env = {'XDG_STATE_HOME': str(tmp_path / 'state')}
    config = config_at(tmp_path, managed_text(binary, settings))
    argv = ['--config', str(tmp_path / 'config.toml'), 'rustxng', 'check']
    assert run_cli(argv, env) == 1
    assert not Path(env['XDG_STATE_HOME']).exists() and not record.exists()
    manager = build_rustxng_manager(config.web_search, env)
    assert manager is not None
    manager.ensure_ready()
    assert run_cli(argv + ['--search-query', 'hello'], env) == 0
    assert sum(row['event'] == 'launch' for row in events(record)) == 1
    assert sum(row['event'] == 'search:hello' for row in events(record)) == 1
    assert 'server.log' in capsys.readouterr().out
