from pathlib import Path

import pytest

from gear_agent.cli import run_cli
from tests.test_rustxng_managed import managed_text


def test_reports_bad_native_target_before_looking_for_managed_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    binary = tmp_path / 'rustxng'
    binary.write_bytes(b'not a compatible executable')
    binary.chmod(0o700)
    settings = tmp_path / 'settings.toml'
    settings.write_text('')
    path = tmp_path / 'gear.toml'
    path.write_text(managed_text(binary, settings))
    assert run_cli(['--config', str(path), 'rustxng', 'check'], {'HOME': str(tmp_path)}) == 1
    assert 'architecture' in capsys.readouterr().err
    assert not (tmp_path / '.local').exists()


def test_invalid_utf8_is_a_diagnostic_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / 'gear.toml'
    path.write_bytes(b'\xff')
    assert run_cli(['--config', str(path), 'rustxng', 'check'], {}) == 1
    assert 'UTF-8' in capsys.readouterr().err
