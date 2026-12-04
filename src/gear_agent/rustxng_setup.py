"""Explicit native RustXNG installation and registration."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO
from urllib.parse import urljoin, urlsplit
import json
import os
import platform
import re
import select
import stat
import struct
import subprocess
import time

import httpx

from gear_agent.errors import GearError
from gear_agent.rustxng_http import read_before_deadline
from gear_agent.rustxng_manager import binary_digest, open_regular_input
from gear_agent.rustxng_state import encode, private_directory, private_open, read_json


@dataclass(frozen=True)
class Release:
    tag: str
    commit: str
    digests: dict[str, str]


# GitHub's expanded asset listing for the exact upstream release, including its notices.
PINNED = Release('v0.26.0', 'fef998b69cc1882a9258a7f2cba59bf77793d729', {
    'rustxng-v0.26.0-aarch64-apple-darwin': '80328ce8a280958a98fa13550cce49a0b3632cd99a8053de741023e8bc0b83a2',
    'rustxng-v0.26.0-x86_64-apple-darwin': '0bc72fe47ae82b91e19b2e9a290de061e487816855e984020921f72996cc9abf',
    'rustxng-v0.26.0-x86_64-unknown-linux-musl': '250c75f2bb623c99065087b06d40550cd802b48c7ada265e2d7448bbf1d7f839',
    'LICENSE': '57c8ff33c9c0cfc3ef00e650a1cc910d7ee479a8bc509f6c9209a7c2a11399d6',
    'NOTICE': '56bcb799330f38ca4f3c47541495a8b088504e379b15a22c20b7f6e886abe6ee',
})
REPOSITORIES = ('sahenjp/RustXNG', 'RustXNG/RustXNG')
DOWNLOAD_DEADLINE_SECONDS = 120
MAX_BINARY = 64 * 1024 * 1024
VERSION = re.compile(r'RustXNG ([0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.-]+)?)')


def setup_error(message: str) -> GearError:
    return GearError('rustxng_setup_failed', message, 'rustxng_setup', True, {})


def host_target(system: str, machine: str, translated: bool) -> str:
    """Selects a release target for the native host, including Rosetta hosts."""
    cpu = 'aarch64' if machine in {'arm64', 'aarch64'} or translated else machine
    if system not in {'Darwin', 'Linux'} or cpu not in {'x86_64', 'aarch64'}:
        raise setup_error(f'Unsupported native platform {system}/{machine}. Use external mode.')
    return cpu + ('-apple-darwin' if system == 'Darwin' else '-unknown-linux-musl')


def native_target() -> str:
    system, machine = platform.system(), platform.machine()
    translated = False
    if (system, machine) == ('Darwin', 'x86_64'):
        # -i ignores an unknown OID on Intel. A translated process returns 1.
        try:
            probe = subprocess.run(['/usr/sbin/sysctl', '-in', 'sysctl.proc_translated'],
                                   capture_output=True, timeout=3)
        except subprocess.TimeoutExpired:
            raise setup_error('macOS host architecture check timed out.') from None
        if probe.returncode or probe.stdout.strip() not in {b'', b'0', b'1'}:
            raise setup_error('Cannot identify the macOS host architecture (sysctl.proc_translated).')
        translated = probe.stdout.strip() == b'1'
    return host_target(system, machine, translated)


def check_architecture(binary: Path, target: str) -> None:
    if not binary.is_absolute() or not binary.is_file() or not os.access(binary, os.X_OK):
        raise setup_error('Expected an absolute path to an executable regular file.')
    with open_regular_input(binary) as stream:
        header = stream.read(4096)
    arm = target.startswith('aarch64-')
    if target.endswith('-apple-darwin'):
        cpu = 0x0100000C if arm else 0x01000007
        if header.startswith(b'\xcf\xfa\xed\xfe') and len(header) >= 32:
            if struct.unpack_from('<I', header, 4)[0] == cpu:
                return
        if header[:4] in {b'\xca\xfe\xba\xbe', b'\xca\xfe\xba\xbf'} and len(header) >= 8:
            count = struct.unpack_from('>I', header, 4)[0]
            stride = 20 if header[3] == 0xbe else 32
            if 8 + count * stride <= len(header) and any(
                struct.unpack_from('>I', header, 8 + i * stride)[0] == cpu for i in range(count)
            ):
                return
    elif len(header) >= 64 and header[:6] == b'\x7fELF\x02\x01':
        if struct.unpack_from('<H', header, 18)[0] == (183 if arm else 62):
            return
    raise setup_error(f'Executable format or architecture is incompatible with {target}.')


def _version(binary: Path, target: str, work: Path) -> str:
    check_architecture(binary, target)
    with subprocess.Popen([str(binary), '--version'], cwd=work, env={'HOME': str(work), 'PATH': os.defpath},
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        assert process.stdout is not None
        output = bytearray()
        deadline = time.monotonic() + 5
        try:
            while True:
                ready, _, _ = select.select([process.stdout], [], [], max(0, deadline - time.monotonic()))
                if not ready or time.monotonic() >= deadline:
                    raise setup_error('RustXNG --version timed out.')
                block = os.read(process.stdout.fileno(), 512)
                if not block:
                    break
                output.extend(block)
                if len(output) > 256:
                    raise setup_error('RustXNG --version output exceeded 256 bytes.')
            status = process.wait(timeout=max(0, deadline - time.monotonic()))
        finally:
            if process.poll() is None:
                process.kill()
    if status:
        raise setup_error(f'RustXNG --version exited with status {status}. Check permissions, OS protection and runtime dependencies.')
    match = VERSION.fullmatch(output.decode('ascii', errors='replace').strip())
    if match is None:
        raise setup_error('Executable did not report a supported RustXNG version.')
    return match[1]


def read_release_asset(client: httpx.Client, url: str, limit: int) -> bytes:
    for _ in range(5):
        parts = urlsplit(url)
        if (parts.scheme != 'https' or parts.netloc not in {
            'api.github.com', 'github.com', 'release-assets.githubusercontent.com', 'objects.githubusercontent.com',
        } or parts.fragment):
            raise setup_error('Rejected an untrusted GitHub download destination.')
        try:
            request = client.build_request('GET', url, headers={'Accept-Encoding': 'identity'}, timeout=15)
            response = client.send(request, stream=True, follow_redirects=False)
            try:
                if response.is_redirect and 'location' in response.headers:
                    url = urljoin(url, response.headers['location'])
                    continue
                if response.status_code != 200:
                    raise setup_error(f'Official RustXNG download returned HTTP {response.status_code}.')
                length = response.headers.get('content-length')
                if length is not None and (not re.fullmatch('[0-9]{1,12}', length) or int(length) > limit):
                    raise setup_error('GitHub download exceeds its size limit or has invalid Content-Length.')
                if (response.headers.get('content-encoding', 'identity').lower() != 'identity'
                        or 'html' in response.headers.get('content-type', '').lower()):
                    raise setup_error('GitHub returned HTML or an unsupported content encoding.')
                data = bytearray()
                for chunk in response.iter_bytes():
                    if len(data) + len(chunk) > limit:
                        raise setup_error('GitHub download exceeded its size limit.')
                    data.extend(chunk)
                if length is not None and len(data) != int(length):
                    raise setup_error('GitHub download ended before its declared length.')
                return bytes(data)
            finally:
                response.close()
        except httpx.HTTPError as error:
            raise setup_error(f'Official RustXNG download failed ({type(error).__name__}).') from None
    raise setup_error('Too many GitHub download redirects.')


def release_client() -> httpx.Client:
    return httpx.Client(trust_env=False)


def _fetch_asset(make_client: Callable[[], httpx.Client], url: str, limit: int) -> bytes:
    with make_client() as client:
        return read_release_asset(client, url, limit)


def _download(url: str, limit: int) -> bytes:
    return read_before_deadline(partial(_fetch_asset, release_client, url, limit),
                                DOWNLOAD_DEADLINE_SECONDS, 'GitHub download', setup_error)


def _asset_urls(download: Callable[[str, int], bytes], release: Release, names: tuple[str, ...]) -> dict[str, str]:
    raw = download(f'https://api.github.com/repos/{REPOSITORIES[0]}/releases/tags/{release.tag}', 1024 * 1024)
    try:
        listing = json.loads(raw)
        if listing['tag_name'] != release.tag or not isinstance(listing['assets'], list):
            raise ValueError
        urls = {}
        for asset in listing['assets']:
            name, url = asset['name'], asset['browser_download_url']
            if name not in names:
                continue
            if name in urls or url not in {
                f'https://github.com/{repo}/releases/download/{release.tag}/{name}' for repo in REPOSITORIES
            }:
                raise ValueError
            urls[name] = url
        if urls.keys() != set(names):
            raise ValueError
        return urls
    except (KeyError, TypeError, ValueError, RecursionError):
        raise setup_error('Official release listing has invalid or missing assets for this version and target.') from None


@dataclass(frozen=True)
class Installation:
    binary: Path
    directory: Path
    version: str
    target: str
    sha256: str
    source: str
    commit: str | None

    def manifest(self) -> dict[str, object]:
        return {**asdict(self), 'binary': str(self.binary), 'directory': str(self.directory)}


def _locked_root(root: Path) -> BinaryIO:
    import fcntl

    private_directory(root)
    fd = private_open(root / 'setup.lock', os.O_CREAT | os.O_RDWR)
    try:
        deadline = time.monotonic() + 120
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise setup_error('Timed out waiting for another RustXNG setup.')
                time.sleep(0.05)
        return os.fdopen(fd, 'r+b')
    except BaseException:
        os.close(fd)
        raise


def _match_file(path: Path, digest: str) -> None:
    mode = path.lstat().st_mode
    if not stat.S_ISREG(mode) or binary_digest(path) != digest:
        raise setup_error(f'Unexpected file or SHA-256 mismatch for {path.name}.')


def _reuse(install: Installation) -> None:
    private_directory(install.directory)
    if read_json(install.directory / 'manifest.json') != install.manifest():
        raise setup_error('Existing RustXNG installation has a conflicting manifest.')
    _match_file(install.binary, install.sha256)
    check_architecture(install.binary, native_target())


def _publish(stage: Path, install: Installation) -> None:
    manifest = stage / 'manifest.json'
    manifest.write_bytes(encode(install.manifest()))
    manifest.chmod(0o600)
    stage.rename(install.directory)


def install_release(root: Path, target: str, release: Release, download: Callable[[str, int], bytes]) -> Installation:
    """Verifies all release inputs before executing or publishing the binary.

    Args:
        root: Private installation directory.
        target: Native release target from platform detection.
        release: Pinned upstream tag, commit and asset digests.
        download: Bounded HTTPS read for the official listing or one asset.

    Returns:
        The installed or revalidated versioned location.

    Raises:
        GearError: If the target, downloads, version or existing install fails verification.
        OSError: If local filesystem access or execution fails.
    """
    name = f'rustxng-{release.tag}-{target}'
    if name not in release.digests:
        raise setup_error(f'No pinned {release.tag} asset for {target}. Supply a native --binary, build from source, or use external mode.')
    directory = root / release.tag / target
    install = Installation(directory / 'rustxng', directory, release.tag[1:], target,
                           release.digests[name], 'official-release', release.commit)
    with _locked_root(root):
        private_directory(directory.parent)
        if os.path.lexists(directory):
            _reuse(install)
            for notice in ('LICENSE', 'NOTICE'):
                _match_file(directory / notice, release.digests[notice])
            return install
        sidecar = name + '.sha256'
        urls = _asset_urls(download, release, (name, sidecar, 'LICENSE', 'NOTICE'))
        with TemporaryDirectory(dir=directory.parent) as temp:
            work = Path(temp)
            stage = work / 'installation'
            stage.mkdir(mode=0o700)
            checksum = download(urls[sidecar], 512)
            if not re.fullmatch(install.sha256.encode() + rb' [ *]' + re.escape(name.encode()) + rb'\n?', checksum):
                raise setup_error('Release checksum does not match the pinned digest and exact asset name.')
            for asset, filename, limit in ((name, 'rustxng', MAX_BINARY), ('LICENSE', 'LICENSE', 128 * 1024),
                                           ('NOTICE', 'NOTICE', 128 * 1024)):
                data = download(urls[asset], limit)
                if sha256(data).hexdigest() != release.digests[asset]:
                    raise setup_error(f'SHA-256 mismatch for {asset}.')
                (stage / filename).write_bytes(data)
            binary = stage / 'rustxng'
            binary.chmod(0o700)
            if _version(binary, target, work) != install.version:
                raise setup_error('RustXNG --version differs from the pinned release.')
            _publish(stage, install)
    return install


def register_binary(root: Path, path: Path, target: str) -> Installation:
    """Records the identity of a trusted executable in place after a bounded version check."""
    check_architecture(path, target)
    binary = path.resolve(strict=True)
    digest = binary_digest(binary)
    with _locked_root(root), TemporaryDirectory(dir=root) as temp:
        work = Path(temp)
        version = _version(binary, target, work)
        _match_file(binary, digest)
        parent = root / 'registered'
        private_directory(parent)
        parent = parent / ('v' + version)
        private_directory(parent)
        local_target = target.removesuffix('-unknown-linux-musl') + '-linux' if target.endswith('-linux-musl') else target
        parent = parent / local_target
        private_directory(parent)
        directory = parent / sha256(encode([str(binary), digest])).hexdigest()
        install = Installation(binary, directory, version, local_target, digest, 'user-supplied', None)
        if os.path.lexists(directory):
            _reuse(install)
        else:
            stage = work / 'registration'
            stage.mkdir(mode=0o700)
            _publish(stage, install)
        return install


def setup(source: str | Path, environment: Mapping[str, str]) -> Installation:
    """Installs an explicit release tag or registers an operator-supplied path."""
    target = native_target()
    if isinstance(source, str) and source != PINNED.tag:
        raise setup_error(f'Unsupported release tag. The pinned tag is {PINNED.tag}.')
    if 'XDG_DATA_HOME' in environment:
        base = Path(environment['XDG_DATA_HOME'])
    elif 'HOME' in environment:
        base = Path(environment['HOME']) / '.local/share'
    else:
        raise setup_error('Expected an absolute XDG_DATA_HOME or HOME.')
    if not base.is_absolute():
        raise setup_error('Expected an absolute user data directory.')
    gear = base / 'gear'
    gear.mkdir(mode=0o700, parents=True, exist_ok=True)
    if gear.is_symlink() or gear.stat().st_uid != os.getuid() or gear.stat().st_mode & 0o022:
        raise setup_error('Expected a user-owned Gear data directory without symlinks or other writers.')
    root = gear / 'rustxng'
    try:
        if isinstance(source, Path):
            return register_binary(root, source, target)
        return install_release(root, target, PINNED, _download)
    except subprocess.TimeoutExpired:
        raise setup_error('Native platform or version check timed out.') from None
