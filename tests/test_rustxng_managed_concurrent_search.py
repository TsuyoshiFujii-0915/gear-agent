from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time

from tests.test_rustxng_managed import native, managed_text, config_at, events


def test_multiple_process_searches_share_and_revive_one_server(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    config_at(tmp_path, managed_text(binary, settings))
    script = '''from pathlib import Path
import sys
from gear_agent.config import load_config
from gear_agent.rustxng_manager import RustXNGManager
from gear_agent.tools.providers.rustxng import RustXNGSearchProvider
config = load_config(Path(sys.argv[1]), {})
manager = RustXNGManager(config.web_search.options, Path(sys.argv[2]), {})
print(RustXNGSearchProvider(config.web_search, manager).search(sys.argv[3]).data['query'])
'''
    for generation in range(2):
        workers = [subprocess.Popen([sys.executable, '-c', script, str(tmp_path / 'config.toml'),
                                     str(tmp_path / 'state'), f'{generation}-{index}'],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for index in range(4)]
        for index, process in enumerate(workers):
            output, error = process.communicate(timeout=12)
            assert process.returncode == 0, error
            assert output.strip() == f'{generation}-{index}'
        assert sum(row['event'] == 'launch' for row in events(record)) == generation + 1
        assert sum(str(row['event']).startswith('search:') for row in events(record)) == 4 * (generation + 1)
        deadline = time.monotonic() + 5
        while sum(row['event'] == 'exit' for row in events(record)) < generation + 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert sum(row['event'] == 'exit' for row in events(record)) == generation + 1
