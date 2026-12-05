"""Time the strict-tool holdback over a real socket with a bounded CLI run."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from threading import Thread
from time import sleep

import pytest

from gear_agent.config import DEFAULT_CONFIG_TEXT
from tests.test_maya_responses import FIXTURES


@pytest.mark.parametrize(('ending', 'expected'), [
    ('completed', 'success'), ('silent', 'timeout'), ('disconnect', 'transport_error'),
])
def test_heartbeat_before_first_content(tmp_path: Path, ending: str, expected: str) -> None:
    body = (FIXTURES / 'single.sse').read_bytes()
    prefix, burst = body.split(b': keep-alive\n\n', 1)
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers['Content-Length']))
            requests.append(self.path)
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            if ending == 'disconnect':
                self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            if len(requests) > 1:
                self.wfile.write((FIXTURES / 'answer.sse').read_bytes())
                return
            self.wfile.write(prefix)
            self.wfile.flush()
            if ending == 'disconnect':
                return
            if ending == 'silent':
                sleep(1.6)
                return
            for _ in range(7):
                self.wfile.write(b': keep-alive\n\n')
                self.wfile.flush()
                sleep(.2)
            # Split a multibyte code point between writes inside an arguments delta.
            split = burst.index('先'.encode()) + 1
            self.wfile.write(burst[:split])
            self.wfile.flush()
            self.wfile.write(burst[split:])

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={'poll_interval': .02})
        thread.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}/v1/responses'
            path = tmp_path / 'config.toml'
            path.write_text(DEFAULT_CONFIG_TEXT.replace('http://localhost:1234/v1/responses', url)
                            .replace('stream = false', 'stream = true')
                            .replace('model_stream_idle_timeout_seconds = 60', 'model_stream_idle_timeout_seconds = 1'))
            process = subprocess.run([sys.executable, '-m', 'gear_agent.cli', '--config', str(path),
                                      'run', '--prompt', '実行'], cwd=tmp_path, capture_output=True,
                                     text=True, timeout=12)
        finally:
            server.shutdown()
            thread.join(2)
    log, = (tmp_path / '.gear/sessions').glob('*.requests.ndjson')
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert rows[0]['status'] == expected
    assert len(requests) == len(rows)
    if ending == 'completed':
        assert process.returncode == 0, process.stderr
        assert len(rows) == 2 and (tmp_path / 'result.txt').read_text() == '先行'
        assert rows[0]['client']['first_content']['basis'] == 'response.function_call_arguments.delta'
        assert rows[0]['client']['first_content']['value'] > 1
        assert rows[0]['client']['first_answer']['value'] is None
        session, = (tmp_path / '.gear/sessions').glob('*.jsonl')
        assert sum(json.loads(line)['kind'] == 'tool_call' for line in session.read_text().splitlines()) == 1
    else:
        assert process.returncode != 0 and len(rows) == 1
        assert rows[0]['client']['first_content']['value'] is None
        assert not (tmp_path / 'result.txt').exists()

