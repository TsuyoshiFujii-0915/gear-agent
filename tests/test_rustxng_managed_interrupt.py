from __future__ import annotations

from pathlib import Path
import os
import signal
import subprocess
import sys
import time

from tests.test_rustxng_managed import native, managed_text, events
from tests.test_rustxng_managed_cli import cli_environment


def test_cli_interrupt_during_prepare_exits_cleanly_without_traceback(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    settings.write_text(settings.read_text() + 'fixture_delay = 1\n')
    (tmp_path / 'config.toml').write_text(managed_text(binary, settings))
    process = subprocess.Popen([sys.executable, '-m', 'gear_agent.cli', '--config', str(tmp_path / 'config.toml'),
                                '--workdir', str(tmp_path), '--session-dir', str(tmp_path / 'sessions')],
                               cwd=tmp_path, env=cli_environment(tmp_path), stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        deadline = time.monotonic() + 5
        while not events(record) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert events(record)
        os.killpg(process.pid, signal.SIGINT)
        output, error = process.communicate(timeout=3)
        assert process.returncode == 130
        assert 'Traceback' not in output + error
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
