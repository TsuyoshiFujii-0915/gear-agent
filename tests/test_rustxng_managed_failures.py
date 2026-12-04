from __future__ import annotations

from pathlib import Path
from typing import Iterator
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

import httpx
import pytest

from gear_agent.errors import GearError
from gear_agent.rustxng_manager import RustXNGManager
from gear_agent.tools.providers.rustxng import RustXNGSearchProvider
from tests.test_rustxng_managed import native, managed_text, config_at, manager_for, events


def test_live_service_lock_wait_has_deadline(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    settings.write_text(settings.read_text().replace('0.1', '1'))
    config = config_at(tmp_path, managed_text(binary, settings).replace('startup_timeout_seconds = 5', 'startup_timeout_seconds = 1'))
    manager = manager_for(config, tmp_path, {})
    manager.ensure_ready()
    lock = next((tmp_path / 'state').glob('*/prepare.lock'))
    with lock.open('r+b') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        started = time.monotonic()
        with pytest.raises(GearError) as caught:
            manager.ensure_ready()
        assert caught.value.error_type == 'rustxng_lock_timeout'
        assert time.monotonic() - started < 3
    assert sum(row['event'] == 'launch' for row in events(record)) == 1


def test_corrupt_state_fails_closed_without_duplicate(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    settings.write_text(settings.read_text().replace('0.1', '1'))
    manager = manager_for(config_at(tmp_path, managed_text(binary, settings)), tmp_path, {})
    manager.ensure_ready()
    state = next((tmp_path / 'state').glob('*/state.json'))
    state.write_text('{broken')
    with pytest.raises(GearError) as caught:
        manager.ensure_ready()
    assert caught.value.error_type == 'rustxng_state_invalid'
    assert sum(row['event'] == 'launch' for row in events(record)) == 1


def test_stale_pid_is_never_used_for_kill_or_adoption(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    manager = manager_for(config_at(tmp_path, managed_text(binary, settings)), tmp_path, {})
    manager.ensure_ready()
    deadline = time.monotonic() + 5
    while not any(row['event'] == 'exit' for row in events(record)) and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.2)
    state = next((tmp_path / 'state').glob('*/state.json'))
    data = json.loads(state.read_text())
    data['pid'] = os.getpid()
    data['supervisor_pid'] = os.getpid()
    state.write_text(json.dumps(data))
    manager.ensure_ready()
    assert sum(row['event'] == 'launch' for row in events(record)) == 2


def test_killed_launcher_does_not_interrupt_startup(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    settings.write_text(settings.read_text().replace('0.1', '1') + 'fixture_delay = 1\n')
    config_at(tmp_path, managed_text(binary, settings))
    script = '''from pathlib import Path
import sys
from gear_agent.config import load_config
from gear_agent.rustxng_manager import RustXNGManager
c = load_config(Path(sys.argv[1]), {})
print(RustXNGManager(c.web_search.options, Path(sys.argv[2]), {}).ensure_ready(), flush=True)
'''
    launcher = subprocess.Popen([sys.executable, '-c', script, str(tmp_path / 'config.toml'), str(tmp_path / 'state')],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        deadline = time.monotonic() + 4
        while not events(record) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert events(record)
        os.killpg(launcher.pid, signal.SIGINT)
        launcher.wait(timeout=3)
        manager = manager_for(config_at(tmp_path, managed_text(binary, settings)), tmp_path, {})
        RustXNGSearchProvider(config_at(tmp_path, managed_text(binary, settings)).web_search, manager).search('after-interrupt')
        assert sum(row['event'] == 'launch' for row in events(record)) == 1
        assert any(row['event'] == 'search:after-interrupt' for row in events(record))
    finally:
        if launcher.poll() is None:
            launcher.kill()
            launcher.wait()


def test_start_deadline_and_bounded_private_log(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    settings.write_text(settings.read_text() + 'fixture_delay = 10\n')
    config = config_at(tmp_path, managed_text(binary, settings).replace('startup_timeout_seconds = 5', 'startup_timeout_seconds = 1'))
    started = time.monotonic()
    with pytest.raises(GearError):
        manager_for(config, tmp_path, {}).ensure_ready()
    assert time.monotonic() - started < 4
    settings.write_text(settings.read_text().replace('fixture_delay = 10', 'fixture_log_bytes = 3000000'))
    manager_for(config, tmp_path, {}).ensure_ready()
    logs = list((tmp_path / 'state').rglob('server.log*'))
    assert logs and sum(path.stat().st_size for path in logs) <= 2 * 1024 * 1024


@pytest.mark.parametrize('failure,expected_calls', [
    (httpx.ConnectError, 2), (httpx.ConnectTimeout, 2),
    (httpx.ReadTimeout, 1), (httpx.WriteError, 1), (httpx.ReadError, 1),
])
def test_only_unsent_connect_failure_retries_once(tmp_path: Path, native: tuple[Path, Path, Path],
                                                monkeypatch: pytest.MonkeyPatch,
                                                failure: type[httpx.HTTPError], expected_calls: int) -> None:
    binary, settings, record = native
    config = config_at(tmp_path, managed_text(binary, settings))
    manager = manager_for(config, tmp_path, {})
    manager.ensure_ready()
    calls: list[str] = []
    def send(client: httpx.Client, request: httpx.Request, **kwargs: object) -> httpx.Response:
        calls.append(request.method)
        raise failure('PRIVATE QUERY AND TOKEN')
    monkeypatch.setattr(httpx.Client, 'send', send)
    with pytest.raises(GearError) as caught:
        RustXNGSearchProvider(config.web_search, manager).search('query')
    assert len(calls) == expected_calls
    assert 'PRIVATE' not in str(caught.value)
    assert sum(row['event'] == 'launch' for row in events(record)) == 1
