from __future__ import annotations

from pathlib import Path
import json
import time

import pytest

from gear_agent.errors import GearError
from gear_agent.tools.providers.rustxng import RustXNGSearchProvider
from tests.test_rustxng_managed import native, managed_text, config_at, manager_for, events


def test_slow_valid_health_responses_use_configured_startup_deadline(
    tmp_path: Path, native: tuple[Path, Path, Path],
) -> None:
    binary, settings, record = native
    settings.write_text(settings.read_text().replace('0.1', '1'))
    binary.write_text(binary.read_text().replace(
        "record_event(self.path)", "record_event(self.path)\n            time.sleep(0.6)"))
    config = config_at(tmp_path, managed_text(binary, settings))
    manager = manager_for(config, tmp_path, {})
    started = time.monotonic()
    endpoint = manager.ensure_ready()
    assert time.monotonic() - started < 5
    assert endpoint.startswith('http://127.0.0.1:')
    assert RustXNGSearchProvider(config.web_search, manager).search('slow-ready').data['results'] == []
    assert sum(row['event'] == 'launch' for row in events(record)) == 1
    assert sum(row['event'] == 'search:slow-ready' for row in events(record)) == 1


@pytest.mark.parametrize('response,expected_reason', [
    ("time.sleep(10)\n                self.wfile.write(b'OK')", 'deadline'),
    ("self.wfile.write(b'NOT RUSTXNG')", 'identity'),
])
def test_health_deadline_and_invalid_identity_remain_distinct(
    tmp_path: Path, native: tuple[Path, Path, Path], response: str, expected_reason: str,
) -> None:
    binary, settings, record = native
    settings.write_text(settings.read_text().replace('0.1', '1'))
    binary.write_text(binary.read_text().replace("self.wfile.write(b'OK')", response))
    config = config_at(tmp_path, managed_text(binary, settings).replace(
        'startup_timeout_seconds = 5', 'startup_timeout_seconds = 1'))
    started = time.monotonic()
    with pytest.raises(GearError):
        manager_for(config, tmp_path, {}).ensure_ready()
    assert time.monotonic() - started < 3
    state_path = next((tmp_path / 'state').glob('*/state.json'))
    deadline = time.monotonic() + 3
    state = json.loads(state_path.read_text())
    while state['status'] != 'failed' and time.monotonic() < deadline:
        time.sleep(0.025)
        state = json.loads(state_path.read_text())
    assert state['status'] == 'failed'
    assert state['error'] == expected_reason
    assert sum(row['event'] == 'launch' for row in events(record)) == 1
