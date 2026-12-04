"""Deterministic native-process stand-in; never calls an upstream search engine."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from threading import Thread
from urllib.parse import parse_qs
import json
import os
import sys
import time
import tomllib


class LoopbackHTTPServer(ThreadingHTTPServer):
    """Serves the numeric loopback address without consulting external DNS."""

    def server_bind(self) -> None:
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address


def main() -> None:
    args = sys.argv[1:]
    settings = tomllib.loads(Path(args[args.index('--config') + 1]).read_text())
    record = Path(settings['fixture_record'])
    def record_event(event: str) -> None:
        with record.open('a') as output:
            output.write(json.dumps({'event': event, 'pid': os.getpid(), 'cwd': os.getcwd(),
                                     'bind': os.environ['SEARXNG_BIND_ADDRESS'],
                                     'port': os.environ['SEARXNG_PORT'],
                                     'idle': os.environ['RUSTXNG_IDLE_TIMEOUT'],
                                     'secret': os.environ.get('SEARXNG_SECRET'),
                                     'unexpected': os.environ.get('UNRELATED_SECRET')}) + '\n')
    record_event('launch')
    if settings.get('fixture_fail'):
        print('error: invalid settings: PRIVATE SECRET', file=sys.stderr, flush=True)
        sys.exit(1)
    if settings.get('fixture_delay'):
        time.sleep(settings['fixture_delay'])
    last = [time.monotonic()]
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            last[0] = time.monotonic()
            record_event(self.path)
            self.send_response(200)
            self.end_headers()
            if self.path == '/healthz':
                self.wfile.write(b'OK')
            else:
                self.wfile.write(json.dumps({'version': 'RustXNG 0.26.0', 'engines': [],
                    'brand': {'GIT_URL': 'https://github.com/sahenjp/RustXNG'}}).encode())
        def do_POST(self) -> None:
            last[0] = time.monotonic()
            query = parse_qs(self.rfile.read(int(self.headers['Content-Length'])).decode())['q'][0]
            record_event('search:' + query)
            self.send_response(429 if query == 'rate-limit' else 200)
            self.end_headers()
            self.wfile.write(json.dumps({'query': query, 'results': [], 'unresponsive_engines': []}).encode())
        def log_message(self, format: str, *args: object) -> None:
            pass
    port = int(args[args.index('--port') + 1])
    assert str(port) == os.environ['SEARXNG_PORT']
    assert args[args.index('--bind') + 1] == '127.0.0.1'
    server = LoopbackHTTPServer(('127.0.0.1', port), Handler)
    server.daemon_threads = True
    def idle() -> None:
        seconds = int(os.environ['RUSTXNG_IDLE_TIMEOUT']) * settings.get('fixture_idle_scale', 1)
        while True:
            time.sleep(0.05)
            if seconds and time.monotonic() - last[0] > seconds:
                server.shutdown()
                return
    Thread(target=idle, daemon=True).start()
    if settings.get('fixture_log_bytes'):
        os.write(1, b'x' * settings['fixture_log_bytes'])
    try:
        server.serve_forever(poll_interval=0.05)
    finally:
        server.server_close()
        record_event('exit')


if __name__ == '__main__':
    main()
