from functools import partial
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess

import httpx
import pytest

from gear_agent.cli import run_cli
from gear_agent.errors import GearError
from gear_agent.rustxng_setup import (
    PINNED, Release, read_release_asset, host_target, install_release, native_target,
)


@pytest.mark.parametrize(('system', 'machine', 'translated', 'target'), [
    ('Darwin', 'arm64', False, 'aarch64-apple-darwin'),
    ('Darwin', 'x86_64', True, 'aarch64-apple-darwin'),
    ('Darwin', 'x86_64', False, 'x86_64-apple-darwin'),
    ('Linux', 'x86_64', False, 'x86_64-unknown-linux-musl'),
    ('Linux', 'aarch64', False, 'aarch64-unknown-linux-musl'),
])
def test_native_selection(system: str, machine: str, translated: bool, target: str) -> None:
    assert host_target(system, machine, translated) == target


@pytest.fixture
def executable(tmp_path: Path) -> Path:
    path = tmp_path / 'existing rustxng'
    source = tmp_path / 'fixture.c'
    source.write_text('#include <stdio.h>\nint main(void) { FILE *f = fopen("executed", "w"); '
                      'if (f) fclose(f); puts("RustXNG 0.26.0"); return 0; }')
    subprocess.run(['cc', str(source), '-o', str(path)], check=True)
    return path


def test_register_reuses_manifest_without_rewriting_binary_or_config(
    tmp_path: Path, executable: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / 'data'
    config = tmp_path / 'gear.toml'
    config.write_bytes(b'original')
    before = executable.stat()
    for _ in range(2):
        assert run_cli(['--config', str(config), 'rustxng', 'setup', '--binary', str(executable)],
                       {'XDG_DATA_HOME': str(root)}) == 0
    out = capsys.readouterr().out
    assert 'user-supplied' in out and str(executable) in out
    assert 'managed' in out and 'external' in out
    manifests = list(root.rglob('manifest.json'))
    assert len(manifests) == 1
    assert json.loads(manifests[0].read_bytes())['sha256'] == sha256(executable.read_bytes()).hexdigest()
    assert before.st_ino == executable.stat().st_ino and config.read_bytes() == b'original'


def test_wrong_architecture_refused_before_version(tmp_path: Path, executable: Path) -> None:
    data = bytearray(executable.read_bytes())
    if data[:4] == b'\x7fELF':
        data[18:20] = b'\xff\xff'
    else:
        data[4:8] = b'\xff' * 4
    executable.write_bytes(data)
    assert run_cli(['rustxng', 'setup', '--binary', str(executable)], {'HOME': str(tmp_path)}) == 1
    assert not list(tmp_path.rglob('manifest.json'))


class ReleaseAPI:
    def __init__(self, binary: Path, fault: str) -> None:
        self.target = native_target()
        self.asset = 'rustxng-v0.26.0-' + self.target
        data = binary.read_bytes()
        digest = sha256(data).hexdigest()
        self.files = {self.asset: data, self.asset + '.sha256': f'{digest}  {self.asset}\n'.encode(),
                      'LICENSE': b'license', 'NOTICE': b'notice'}
        self.release = Release('v0.26.0', PINNED.commit, {
            name: sha256(body).hexdigest() for name, body in self.files.items()
        })
        self.fault = fault
        self.paths: list[str] = []

    def respond(self, request: httpx.Request) -> httpx.Response:
        assert request.url.scheme == 'https' and 'authorization' not in request.headers
        name = request.url.path.split('/')[-1]
        self.paths.append(name)
        if request.url.host == 'api.github.com':
            assets = [{'name': n, 'browser_download_url':
                       'https://github.com/sahenjp/RustXNG/releases/download/v0.26.0/' + n}
                      for n in self.files if self.fault != 'missing' or n != 'LICENSE']
            return httpx.Response(200, json={'tag_name': 'v0.26.0', 'assets': assets})
        if name == self.asset:
            if self.fault == 'redirect':
                return httpx.Response(302, headers={'location': 'https://evil.invalid/' + name})
            if self.fault == 'short':
                raise httpx.ReadError('interrupted')
            if self.fault == 'oversize':
                return httpx.Response(200, headers={'content-length': str(2**32)}, content=b'x')
            if self.fault == 'html':
                return httpx.Response(200, headers={'content-type': 'text/html'}, content=b'<html>')
            if self.fault == 'digest':
                return httpx.Response(200, content=b'wrong')
        if self.fault == 'path' and name.endswith('.sha256'):
            return httpx.Response(200, content=self.files[name].replace(b'  rustxng', b'  ../rustxng'))
        return httpx.Response(200, content=self.files[name])


@pytest.mark.parametrize('fault', ['missing', 'short', 'oversize', 'html', 'digest', 'path', 'redirect'])
def test_failed_download_never_publishes(tmp_path: Path, executable: Path, fault: str) -> None:
    api = ReleaseAPI(executable, fault)
    root = tmp_path / 'installs'
    root.mkdir(mode=0o700)
    old = root / 'old'
    old.write_text('untouched')
    with httpx.Client(transport=httpx.MockTransport(api.respond)) as client, pytest.raises(GearError):
        install_release(root, api.target, api.release, partial(read_release_asset, client))
    assert list(root.rglob('rustxng')) == [] and list(root.rglob('manifest.json')) == []
    assert old.read_text() == 'untouched'


def test_concurrent_setup_reuse_and_conflicts(tmp_path: Path, executable: Path) -> None:
    api = ReleaseAPI(executable, '')
    root = tmp_path / 'installs'
    with httpx.Client(transport=httpx.MockTransport(api.respond)) as client:
        with ThreadPoolExecutor(2) as workers:
            futures = [workers.submit(install_release, root, api.target, api.release, partial(read_release_asset, client)) for _ in range(2)]
            paths = [f.result().binary for f in futures]
        assert paths[0] == paths[1]
        assert (paths[0].parent / 'LICENSE').read_bytes() == b'license'
        assert (paths[0].parent / 'NOTICE').read_bytes() == b'notice'
        paths[0].unlink()
        paths[0].symlink_to(executable)
        with pytest.raises(GearError):
            install_release(root, api.target, api.release, partial(read_release_asset, client))
        assert paths[0].is_symlink()
        paths[0].unlink()
        paths[0].write_bytes(b'conflict')
        with pytest.raises(GearError):
            install_release(root, api.target, api.release, partial(read_release_asset, client))
        assert paths[0].read_bytes() == b'conflict'


def test_missing_release_target_does_not_contact_network(tmp_path: Path) -> None:
    def unexpected(request: httpx.Request) -> httpx.Response:
        pytest.fail(str(request.url))
    with httpx.Client(transport=httpx.MockTransport(unexpected)) as client, pytest.raises(GearError, match='external'):
        install_release(tmp_path, 'aarch64-unknown-linux-musl', PINNED, partial(read_release_asset, client))
