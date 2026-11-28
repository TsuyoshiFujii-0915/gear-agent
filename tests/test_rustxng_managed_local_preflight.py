from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_rustxng_managed import native, managed_text, events
from tests.test_rustxng_managed_cli import invoke


@pytest.mark.parametrize('arguments', [[], ['run', '--prompt', 'task']])
def test_invalid_session_storage_prevents_native_start(tmp_path: Path, native: tuple[Path, Path, Path],
                                                      arguments: list[str]) -> None:
    binary, settings, record = native
    (tmp_path / 'sessions').write_text('not a directory')
    (tmp_path / 'config.toml').write_text(managed_text(binary, settings))
    result = invoke(tmp_path, arguments)
    assert result.returncode == 1
    assert not events(record)
