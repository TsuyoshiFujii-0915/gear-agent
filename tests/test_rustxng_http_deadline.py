from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from typing import Iterator
import fcntl
import select
import socket
import time

import httpx
import pytest

from gear_agent import rustxng_setup
from gear_agent.cli import run_cli


@pytest.fixture
def delayed_endpoint() -> Iterator[tuple[str, Event, Event]]:
    requested = Event()
    disconnected = Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requested.set()
            try:
                self.wfile.write(b'HTTP/1.1 200 OK\r\n')
                for field in range(8):
                    readable, _, _ = select.select([self.connection], [], [], 0.4)
                    if readable and not self.connection.recv(1, socket.MSG_PEEK):
                        disconnected.set()
                        return
                    self.wfile.write(f'X-Fixture-{field}: ok\r\n'.encode('ascii'))
                self.wfile.write(b'Content-Length: 2\r\n\r\nOK')
            except (BrokenPipeError, ConnectionResetError):
                disconnected.set()

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01})
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}', requested, disconnected
        finally:
            server.shutdown()
            thread.join()


def local_release_client(endpoint: str) -> httpx.Client:
    def route(request: httpx.Request) -> None:
        request.url = httpx.URL(endpoint + request.url.path)
    return httpx.Client(trust_env=False, event_hooks={'request': [route]})


def test_check_closes_connection_at_header_deadline(
    tmp_path: Path, delayed_endpoint: tuple[str, Event, Event], capsys: pytest.CaptureFixture[str],
) -> None:
    endpoint, requested, disconnected = delayed_endpoint
    config = tmp_path / 'gear.toml'
    config.write_text('[web_search]\nprovider="rustxng"\nmax_results=5\ntimeout_seconds=1\n'
                      f'[web_search.rustxng]\nmode="external"\nbase_url="{endpoint}"\n')
    start = time.monotonic()
    assert run_cli(['--config', str(config), 'rustxng', 'check'], {}) == 1
    assert time.monotonic() - start < 2.5
    assert requested.is_set() and disconnected.wait(0.5)
    assert '/healthz' in capsys.readouterr().err


def test_setup_releases_connection_and_install_lock_at_header_deadline(
    tmp_path: Path, delayed_endpoint: tuple[str, Event, Event],
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    endpoint, requested, disconnected = delayed_endpoint
    monkeypatch.setattr(rustxng_setup, 'release_client', partial(local_release_client, endpoint))
    monkeypatch.setattr(rustxng_setup, 'DOWNLOAD_DEADLINE_SECONDS', 1)
    start = time.monotonic()
    assert run_cli(['rustxng', 'setup', '--version', 'v0.26.0'], {'HOME': str(tmp_path)}) == 1
    assert time.monotonic() - start < 2.5
    assert requested.is_set() and disconnected.wait(0.5)
    assert 'deadline' in capsys.readouterr().err
    assert not list(tmp_path.rglob('manifest.json'))
    lock, = tmp_path.rglob('setup.lock')
    with lock.open('rb') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
