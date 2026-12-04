from dataclasses import replace
from pathlib import Path
import json
import sys

from gear_agent.rustxng_manager import RustXNGManager
from tests.test_rustxng_managed import config_at, events, managed_text, native


def test_omitted_settings_use_embedded_defaults_and_do_not_share_explicit_empty_file(
    tmp_path: Path, native: tuple[Path, Path, Path],
) -> None:
    binary, fixture_settings, record = native
    fixture_settings.write_text(fixture_settings.read_text().replace('0.1', '1'))
    server = Path(__file__).parent / 'fixtures/rustxng_server.py'
    binary.write_text('#!' + sys.executable + '\nimport sys, runpy\nfrom pathlib import Path\n'
                      + 'with open(' + repr(str(tmp_path / 'args')) + ', "a") as out:\n'
                      + '    print("--config" in sys.argv, file=out)\n'
                      + 'sys.argv = [sys.argv[0], "--config", ' + repr(str(fixture_settings))
                      + '] + sys.argv[1:]\nrunpy.run_path(' + repr(str(server)) + ', run_name="__main__")\n')
    empty = tmp_path / 'empty.toml'
    empty.write_bytes(b'')
    options = config_at(tmp_path, managed_text(binary, empty)).web_search.options
    root = tmp_path / 'state'
    first = RustXNGManager(replace(options, settings_path=None), root, {}).ensure_ready()
    second = RustXNGManager(options, root, {}).ensure_ready()
    assert first != second
    assert (tmp_path / 'args').read_text().splitlines() == ['False', 'True']
    assert sum(row['event'] == 'launch' for row in events(record)) == 2
