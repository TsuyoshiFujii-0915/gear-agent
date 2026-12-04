from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Iterator
import json
import os
import signal
import socket
import subprocess
import sys
import time

import pytest

from gear_agent.agent.events import SilentAgentLoopEventSink
from gear_agent.config import AppConfig, load_config
from gear_agent.errors import GearError
from gear_agent.headless import TaskPrompt, describe_run
from gear_agent.runtime import build_agent_runtime, prepare_agent_runtime
from gear_agent.rustxng_manager import RustXNGManager
from gear_agent.tools.providers.rustxng import RustXNGSearchProvider
from tests.test_rustxng import config_text


@pytest.fixture
def native(tmp_path: Path) -> Iterator[tuple[Path, Path, Path]]:
    binary = tmp_path / 'rustxng'
    binary.write_text('#!' + sys.executable + '\n' +
                      (Path(__file__).parent / 'fixtures/rustxng_server.py').read_text())
    binary.chmod(0o700)
    record = tmp_path / 'events.jsonl'
    settings = tmp_path / 'settings.toml'
    settings.write_text('fixture_record = ' + json.dumps(str(record)) + '\nfixture_idle_scale = 0.1\n')
    yield binary, settings, record
    # Fixture PIDs are our children, identified by their unique fixture argv.
    if record.exists():
        for pid in {row['pid'] for row in events(record)}:
            result = subprocess.run(['/bin/ps', '-p', str(pid), '-o', 'args='], capture_output=True, text=True)
            if str(binary) in result.stdout:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass


def events(record: Path) -> list[dict[str, object]]:
    if not record.exists():
        return []
    return [json.loads(line) for line in record.read_text().splitlines()]


def managed_text(binary: Path, settings: Path) -> str:
    return config_text('http://unused', '').replace(
        'mode = "external"\nbase_url = "http://unused"',
        'mode = "managed"\nbinary_path = ' + json.dumps(str(binary)) +
        '\nsettings_path = ' + json.dumps(str(settings)) +
        '\nstartup_timeout_seconds = 5\nidle_timeout_seconds = 10')


def config_at(root: Path, text: str) -> AppConfig:
    path = root / 'config.toml'
    path.write_text(text)
    return load_config(path, {})


def manager_for(config: AppConfig, root: Path, environment: dict[str, str]) -> RustXNGManager:
    return RustXNGManager(config.web_search.options, root / 'state', environment)


def test_construction_is_inert_and_runtime_and_search_share_service(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    settings.write_text(settings.read_text().replace('0.1', '1'))
    config = config_at(tmp_path, managed_text(binary, settings))
    runtime = replace(config.runtime, workdir=tmp_path, session_dir=tmp_path / 'sessions')
    manager = manager_for(config, tmp_path, {})
    agent = build_agent_runtime(config, runtime, SilentAgentLoopEventSink(), rustxng_manager=manager)
    assert not events(record) and not (tmp_path / 'state').exists()
    prepare_agent_runtime(agent)
    assert [event['event'] for event in events(record)].count('launch') == 1
    assert not any(str(event['event']).startswith('search:') for event in events(record))
    provider = RustXNGSearchProvider(config.web_search, manager)
    assert provider.search('hello').data['results'] == []
    assert sum(row['event'] == 'launch' for row in events(record)) == 1
    assert sum(row['event'] == 'search:hello' for row in events(record)) == 1
    assert 'base_url' not in describe_run(agent, 'session', TaskPrompt('test', 'inline')).web_search['options']
    assert str(binary) not in repr(config)
    assert str(settings) not in repr(config)
    launch = events(record)[0]
    assert launch['bind'] == '127.0.0.1' and launch['idle'] == '10'
    assert launch['cwd'] != str(tmp_path)


def test_missing_binary_is_checked_at_prepare_only(tmp_path: Path) -> None:
    config = config_at(tmp_path, managed_text(tmp_path / 'missing', tmp_path / 'missing-settings'))
    manager = manager_for(config, tmp_path, {})
    with pytest.raises(GearError) as caught:
        manager.ensure_ready()
    assert caught.value.error_type == 'rustxng_binary_unavailable'


@pytest.mark.parametrize('extra', [
    'idle_timeout_seconds = -1', 'idle_timeout_seconds = 1.5', 'idle_timeout_seconds = true',
    'idle_timeout_seconds = 2', 'idle_timeout_seconds = inf',
    'startup_timeout_seconds = 0', 'startup_timeout_seconds = true',
    'port = 0', 'port = 65536', 'port = true', 'base_url = "http://remote"',
    'binary_path = "relative"', 'settings_path = "relative"',
])
def test_managed_config_rejects_invalid_values(tmp_path: Path, extra: str) -> None:
    key = extra.split(' = ')[0]
    text = managed_text(tmp_path / 'missing', tmp_path / 'settings')
    text = '\n'.join(line for line in text.splitlines() if not line.startswith(key + ' = '))
    text = text.replace('[web_fetch]', extra + '\n[web_fetch]')
    with pytest.raises(GearError):
        config_at(tmp_path, text)


def test_managed_defaults_and_explicit_zero(tmp_path: Path) -> None:
    text = managed_text(tmp_path / 'missing', tmp_path / 'settings')
    text = text.replace('startup_timeout_seconds = 5\nidle_timeout_seconds = 10', '')
    options = config_at(tmp_path, text).web_search.options
    assert options.startup_timeout_seconds == 30 and options.idle_timeout_seconds == 600
    assert config_at(tmp_path, text.replace('[web_fetch]', 'idle_timeout_seconds = 0\n[web_fetch]')).web_search.options.idle_timeout_seconds == 0


def test_idle_exit_and_concurrent_os_process_revival(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    config = config_at(tmp_path, managed_text(binary, settings))
    script = '''from pathlib import Path
import sys
from gear_agent.config import AppConfig, load_config
from gear_agent.rustxng_manager import RustXNGManager
c = load_config(Path(sys.argv[1]), {})
m = RustXNGManager(c.web_search.options, Path(sys.argv[2]), {})
print(m.ensure_ready(), flush=True)
'''
    def simultaneous() -> list[str]:
        workers = [subprocess.Popen([sys.executable, '-c', script, str(tmp_path / 'config.toml'), str(tmp_path / 'state')],
                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(4)]
        results = []
        for worker in workers:
            output, error = worker.communicate(timeout=12)
            assert worker.returncode == 0, error
            results.append(output.strip())
        return results
    first = simultaneous()
    assert len(set(first)) == 1
    assert sum(row['event'] == 'launch' for row in events(record)) == 1
    deadline = time.monotonic() + 5
    while not any(row['event'] == 'exit' for row in events(record)) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert any(row['event'] == 'exit' for row in events(record))
    second = simultaneous()
    assert len(set(second)) == 1
    assert sum(row['event'] == 'launch' for row in events(record)) == 2
    assert not any(str(row['event']).startswith('search:') for row in events(record))


def test_different_settings_binary_and_environment_are_isolated(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    settings.write_text(settings.read_text().replace('0.1', '1'))
    config = config_at(tmp_path, managed_text(binary, settings))
    a = manager_for(config, tmp_path, {'SEARXNG_SECRET': 'first', 'UNRELATED_SECRET': 'private'})
    first = a.ensure_ready()
    assert a.ensure_ready() == first
    assert manager_for(config, tmp_path, {'SEARXNG_SECRET': 'second'}).ensure_ready() != first
    settings.write_text(settings.read_text() + '\n# Changed settings\n')
    assert a.ensure_ready() != first
    binary.write_text(binary.read_text() + '\n# New version\n')
    assert a.ensure_ready() != first
    assert sum(row['event'] == 'launch' for row in events(record)) == 4
    assert all(row['unexpected'] is None for row in events(record))
    for path in (tmp_path / 'state').rglob('*'):
        assert path.stat().st_mode & 0o077 == 0


def test_explicit_port_conflict_does_not_touch_foreign_server(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    with socket.socket() as occupied:
        occupied.bind(('127.0.0.1', 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        config = config_at(tmp_path, managed_text(binary, settings).replace('[web_fetch]', f'port = {port}\n[web_fetch]'))
        with pytest.raises(GearError) as caught:
            manager_for(config, tmp_path, {}).ensure_ready()
        assert caught.value.error_type == 'rustxng_port_in_use'
        assert occupied.getsockname()[1] == port
    assert not events(record)


def test_start_failure_is_safe_and_does_not_poison_locks(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    settings.write_text(settings.read_text() + 'fixture_fail = true\n')
    config = config_at(tmp_path, managed_text(binary, settings))
    manager = manager_for(config, tmp_path, {})
    for _ in range(2):
        with pytest.raises(GearError) as caught:
            manager.ensure_ready()
        assert caught.value.error_type == 'rustxng_start_failed'
        assert 'PRIVATE' not in str(caught.value)
    assert sum(row['event'] == 'launch' for row in events(record)) == 2


def test_rate_limit_never_restarts_or_repeats_search(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    config = config_at(tmp_path, managed_text(binary, settings))
    provider = RustXNGSearchProvider(config.web_search, manager_for(config, tmp_path, {}))
    with pytest.raises(GearError) as caught:
        provider.search('rate-limit')
    assert caught.value.error_type == 'rustxng_http_status_error'
    assert sum(row['event'] == 'search:rate-limit' for row in events(record)) == 1
    assert sum(row['event'] == 'launch' for row in events(record)) == 1
