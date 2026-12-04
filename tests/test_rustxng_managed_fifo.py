from __future__ import annotations

from pathlib import Path
import json
import os
import subprocess
import sys

import pytest

from tests.test_rustxng_managed import native, managed_text, config_at, manager_for, events


def prepare_in_process(root: Path, environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    script = '''from pathlib import Path
import json, sys
from gear_agent.config import load_config
from gear_agent.errors import GearError
from gear_agent.rustxng_manager import RustXNGManager
root = Path(sys.argv[1])
config = load_config(root / 'config.toml', {})
try:
    RustXNGManager(config.web_search.options, root / 'state', json.loads(sys.argv[2])).ensure_ready()
except GearError as error:
    print(json.dumps({'type': error.error_type, 'origin': error.origin, 'message': str(error)}))
    sys.exit(1)
'''
    return subprocess.run([sys.executable, '-c', script, str(root), json.dumps(environment)],
                          capture_output=True, text=True, timeout=3)


def test_fifo_state_is_rejected_without_holding_preparation_lock(
    tmp_path: Path, native: tuple[Path, Path, Path],
) -> None:
    binary, settings, record = native
    settings.write_text(settings.read_text().replace('0.1', '1'))
    text = managed_text(binary, settings)
    manager = manager_for(config_at(tmp_path, text), tmp_path, {})
    endpoint = manager.ensure_ready()
    state_path = next((tmp_path / 'state').glob('*/state.json'))
    state_bytes = state_path.read_bytes()
    state_path.unlink()
    os.mkfifo(state_path, 0o600)
    config_at(tmp_path, text.replace('startup_timeout_seconds = 5', 'startup_timeout_seconds = 1'))
    try:
        result = prepare_in_process(tmp_path, {})
        assert result.returncode == 1, result.stderr
        error = json.loads(result.stdout)
        assert error['type'] == 'rustxng_state_permissions'
        assert error['origin'] == 'rustxng_managed'
    finally:
        state_path.unlink()
        state_path.write_bytes(state_bytes)
        state_path.chmod(0o600)
    assert manager.ensure_ready() == endpoint
    assert sum(row['event'] == 'launch' for row in events(record)) == 1


@pytest.mark.parametrize('input_kind', ['fifo', 'symlink-to-fifo'])
def test_fifo_ca_input_is_rejected_before_native_start(
    tmp_path: Path, native: tuple[Path, Path, Path], input_kind: str,
) -> None:
    binary, settings, record = native
    config_at(tmp_path, managed_text(binary, settings).replace(
        'startup_timeout_seconds = 5', 'startup_timeout_seconds = 1'))
    fifo = tmp_path / 'ca-fifo'
    os.mkfifo(fifo, 0o600)
    ca_path = fifo
    if input_kind == 'symlink-to-fifo':
        ca_path = tmp_path / 'ca-link'
        ca_path.symlink_to(fifo)
    result = prepare_in_process(tmp_path, {'SSL_CERT_FILE': str(ca_path)})
    assert result.returncode == 1, result.stderr
    error = json.loads(result.stdout)
    assert error['type'] == 'rustxng_environment_invalid'
    assert error['origin'] == 'rustxng_managed'
    assert 'SSL_CERT_FILE' in error['message']
    assert not events(record)


def test_regular_ca_symlink_preserves_content_based_sharing(
    tmp_path: Path, native: tuple[Path, Path, Path],
) -> None:
    binary, settings, record = native
    settings.write_text(settings.read_text().replace('0.1', '1'))
    ca = tmp_path / 'ca.pem'
    ca.write_text('first CA contents')
    link = tmp_path / 'ca-link'
    link.symlink_to(ca)
    config = config_at(tmp_path, managed_text(binary, settings))
    manager = manager_for(config, tmp_path, {'SSL_CERT_FILE': str(link)})
    endpoint = manager.ensure_ready()
    assert manager.ensure_ready() == endpoint
    ca.write_text('updated CA contents')
    assert manager.ensure_ready() != endpoint
    assert sum(row['event'] == 'launch' for row in events(record)) == 2
