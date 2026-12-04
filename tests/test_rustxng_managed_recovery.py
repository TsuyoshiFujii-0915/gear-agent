from __future__ import annotations

from pathlib import Path
import json
import os
import signal
import socket
import time

import pytest

from gear_agent.errors import GearError
from tests.test_rustxng_managed import native, managed_text, events, config_at, manager_for


def test_crash_immediately_before_prepare_recovers_after_owner_reaps(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    manager = manager_for(config_at(tmp_path, managed_text(binary, settings)), tmp_path, {})
    manager.ensure_ready()
    os.kill(events(record)[0]['pid'], signal.SIGKILL)
    manager.ensure_ready()
    assert sum(row['event'] == 'launch' for row in events(record)) == 2


def test_dead_service_port_reuse_never_adopts_unmanaged_listener(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    manager = manager_for(config_at(tmp_path, managed_text(binary, settings)), tmp_path, {})
    endpoint = manager.ensure_ready()
    port = int(endpoint.rsplit(':', 1)[1])
    deadline = time.monotonic() + 5
    while not any(row['event'] == 'exit' for row in events(record)) and time.monotonic() < deadline:
        time.sleep(0.05)
    with socket.socket() as foreign:
        foreign.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        foreign.bind(('127.0.0.1', port))
        foreign.listen()
        assert manager.ensure_ready() != endpoint
        assert foreign.getsockname()[1] == port
    assert sum(row['event'] == 'launch' for row in events(record)) == 2


def test_dead_supervisor_cannot_duplicate_live_native_child(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    settings.write_text(settings.read_text().replace('0.1', '1'))
    manager = manager_for(config_at(tmp_path, managed_text(binary, settings)), tmp_path, {})
    manager.ensure_ready()
    state = json.loads(next((tmp_path / 'state').glob('*/state.json')).read_text())
    os.kill(state['supervisor_pid'], signal.SIGKILL)
    time.sleep(0.05)
    with pytest.raises(GearError) as caught:
        manager.ensure_ready()
    assert caught.value.error_type == 'rustxng_ownership_unverified'
    assert sum(row['event'] == 'launch' for row in events(record)) == 1


def test_log_storage_stays_bounded_across_native_restarts(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    settings.write_text(settings.read_text() + 'fixture_log_bytes = 3000000\n')
    manager = manager_for(config_at(tmp_path, managed_text(binary, settings)), tmp_path, {})
    for expected in range(1, 4):
        manager.ensure_ready()
        deadline = time.monotonic() + 5
        while sum(row['event'] == 'exit' for row in events(record)) < expected and time.monotonic() < deadline:
            time.sleep(0.05)
    logs = list((tmp_path / 'state').rglob('server.log*'))
    assert sum(path.stat().st_size for path in logs) <= 2 * 1024 * 1024


def test_auto_port_collision_has_three_attempt_limit(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    binary.write_text(binary.read_text().replace("record_event('launch')", "record_event('launch')\n    print('error: could not listen: Address already in use', file=sys.stderr, flush=True)\n    sys.exit(1)"))
    manager = manager_for(config_at(tmp_path, managed_text(binary, settings)), tmp_path, {})
    with pytest.raises(GearError) as caught:
        manager.ensure_ready()
    assert caught.value.error_type == 'rustxng_port_in_use'
    assert sum(row['event'] == 'launch' for row in events(record)) == 3
