from __future__ import annotations

from pathlib import Path

import pytest

from gear_agent.errors import GearError
from tests.test_rustxng_managed import native, managed_text, config_at, manager_for


def test_http_branding_from_another_process_is_not_owned_readiness(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    # Keep the launched child alive, but serve valid RustXNG HTTP from a
    # different OS process. Branding plus a live child must not prove ownership.
    source = binary.read_text().replace("if __name__ == '__main__':\n    main()", "if __name__ == '__main__':\n    if os.fork() == 0:\n        main()\n    else:\n        time.sleep(10)")
    binary.write_text(source)
    config = config_at(tmp_path, managed_text(binary, settings).replace('startup_timeout_seconds = 5', 'startup_timeout_seconds = 2'))
    with pytest.raises(GearError):
        manager_for(config, tmp_path, {}).ensure_ready()
