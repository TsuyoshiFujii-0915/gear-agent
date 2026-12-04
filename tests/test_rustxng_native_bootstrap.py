from __future__ import annotations

from pathlib import Path
import os
import signal
import socket
import subprocess
import time

from tests.test_rustxng_managed import native


def test_native_http_fixture_bootstraps_without_manager(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    source = binary.read_text().replace('def main() -> None:',
        'import faulthandler, signal\nfaulthandler.register(signal.SIGUSR1)\n\ndef main() -> None:')
    binary.write_text(source)
    with socket.socket() as reserve:
        reserve.bind(('127.0.0.1', 0))
        port = reserve.getsockname()[1]
    process = subprocess.Popen([str(binary), '--config', str(settings), '--bind', '127.0.0.1', '--port', str(port)],
        env={'PATH': os.defpath, 'HOME': str(tmp_path), 'SEARXNG_PORT': str(port),
             'SEARXNG_BIND_ADDRESS': '127.0.0.1', 'RUSTXNG_IDLE_TIMEOUT': '10'},
        cwd=tmp_path, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    ready = False
    try:
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline and process.poll() is None:
            try:
                with socket.create_connection(('127.0.0.1', port), timeout=0.05):
                    ready = True
                    break
            except OSError:
                time.sleep(0.025)
        if not ready and process.poll() is None:
            os.kill(process.pid, signal.SIGUSR1)
            time.sleep(0.1)
    finally:
        if process.poll() is None:
            process.terminate()
        output, error = process.communicate(timeout=3)
    assert ready, (output.decode(), error.decode())
