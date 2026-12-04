from functools import partial
from pathlib import Path
import json
import subprocess

import httpx
import pytest

from gear_agent.errors import GearError
from gear_agent.rustxng_setup import install_release, read_release_asset
from tests.test_rustxng_setup import ReleaseAPI


def test_incomplete_release_does_not_run_even_a_valid_binary(tmp_path: Path) -> None:
    marker = tmp_path / 'version-was-run'
    binary = tmp_path / 'rustxng'
    source = tmp_path / 'probe.c'
    source.write_text('#include <stdio.h>\nint main(void) { fclose(fopen(' + json.dumps(str(marker))
                      + ', "w")); puts("RustXNG 0.26.0"); return 0; }')
    subprocess.run(['cc', str(source), '-o', str(binary)], check=True)
    api = ReleaseAPI(binary, '')
    root = tmp_path / 'installs'

    def download(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith('/NOTICE'):
            return httpx.Response(404)
        if request.url.host == 'github.com':
            return httpx.Response(302, headers={'location': 'https://release-assets.githubusercontent.com/'
                                                + request.url.path.rsplit('/', 1)[1]})
        return api.respond(request)

    with httpx.Client(transport=httpx.MockTransport(download)) as client, pytest.raises(GearError, match='404'):
        install_release(root, api.target, api.release, partial(read_release_asset, client))
    assert not marker.exists() and not list(root.rglob('manifest.json'))
    assert api.asset in api.paths
