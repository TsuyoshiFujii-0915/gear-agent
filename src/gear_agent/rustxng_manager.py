"""Explicit native RustXNG preparation, shared across Gear OS processes."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Mapping, Protocol, Any, BinaryIO, TYPE_CHECKING
import errno
import json
import os
import secrets
import socket
import stat
import subprocess
import sys
import time
import tomllib

from gear_agent.errors import GearError
from gear_agent.rustxng_config import RustXNGManagedOptions, RustXNGSearchConfig

if TYPE_CHECKING:
    from gear_agent.config import WebSearchConfig
from gear_agent.rustxng_state import (
    SCHEMA, atomic_bytes, atomic_json, encode, failure, private_directory, private_open,
    read_json, receive_packet, remaining, send_packet,
)


class RustXNGReadiness(Protocol):
    """One injected lifecycle dependency shared by execution and search."""

    def ensure_ready(self) -> str:
        """Returns the verified loopback endpoint or raises a safe GearError."""
        ...


# Only these documented process inputs reach the native binary. Engine secrets
# belong in the explicit settings snapshot, not the Gear/model environment.
SERVER_ENVIRONMENT = frozenset({
    'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY',
    'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy',
    'SSL_CERT_FILE', 'SSL_CERT_DIR', 'RUST_LOG',
    'SEARXNG_SECRET', 'SEARXNG_BASE_URL', 'SEARXNG_DEBUG', 'SEARXNG_ENABLE_METRICS',
    'RUSTXNG_PROFILE',
})


class RustXNGManager:
    """Inert constructor; all disk, executable and process work is explicit."""

    def __init__(self, options: RustXNGManagedOptions, state_directory: Path,
                 environment: Mapping[str, str]) -> None:
        self._options = options
        self._root = state_directory
        self._environment = {key: value for key, value in environment.items() if key in SERVER_ENVIRONMENT}

    def ensure_ready(self) -> str:
        """Prepares or reuses one verified service under a finite process lock.

        Returns:
            Runtime-only loopback URL; user configuration is never rewritten.

        Raises:
            GearError: For invalid local inputs, locks, ownership or startup.
        """
        if sys.platform not in {'darwin', 'linux'}:
            raise failure('platform_unsupported', 'Native managed RustXNG requires macOS or Linux; use external mode here.')
        deadline = time.monotonic() + self._options.startup_timeout_seconds
        try:
            return self._ensure(deadline)
        except OSError as error:
            raise failure('local_io_failed', f'RustXNG managed local I/O failed (errno {error.errno}).') from None

    def running_service(self) -> tuple[str, Path]:
        """Authenticates existing state for these inputs without preparing a service."""
        spec, _ = self._inputs()
        identity = sha256(encode(spec)).hexdigest()
        directory = self._root / identity
        log = directory / 'run/server.log'
        try:
            state = read_json(directory / 'state.json')
        except FileNotFoundError:
            raise failure('not_running', f'No managed state for these inputs. Log location: {log}') from None
        _validate_state(state, identity)
        if state['status'] != 'ready':
            raise failure('not_running', f'Managed RustXNG is not ready. Inspect {log}')
        try:
            endpoint = _request_ready(state, time.monotonic() + self._options.startup_timeout_seconds)
        except GearError as error:
            raise failure('not_running', f'{error.message} Log location: {log}') from None
        return endpoint, log

    def _ensure(self, deadline: float) -> str:
        import fcntl

        spec, settings = self._inputs()
        identity = sha256(encode(spec)).hexdigest()
        private_directory(self._root)
        directory = self._root / identity
        private_directory(directory)
        coordination = private_open(directory / 'prepare.lock', os.O_CREAT | os.O_RDWR)
        transferred = False
        try:
            _lock(coordination, deadline)
            state_path = directory / 'state.json'
            state = read_json(state_path) if state_path.exists() else None
            if state is not None:
                _validate_state(state, identity)
            lease = private_open(directory / 'owner.lock', os.O_CREAT | os.O_RDWR)
            try:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if state is None:
                        raise failure('ownership_unverified', 'RustXNG ownership is active but its private state is missing.')
                    try:
                        return _request_ready(state, deadline)
                    except GearError as ownership_error:
                        # Native idle/crash exit can overlap this control call.
                        # Restart only after the kernel proves both owners gone.
                        release_deadline = min(deadline, time.monotonic() + 0.3)
                        while True:
                            try:
                                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                break
                            except BlockingIOError:
                                if time.monotonic() >= release_deadline:
                                    raise ownership_error from None
                                time.sleep(0.01)
                # A released kernel lease, not PID or HTTP branding, proves the
                # previous supervisor AND native child have exited.
                generation = secrets.token_hex(16)
                work = directory / 'run'
                private_directory(work)
                if self._options.settings_path is not None:
                    atomic_bytes(work / 'settings.toml', settings)
                atomic_json(work / 'launch.json', {**spec, 'identity': identity,
                            'generation': generation, 'deadline': deadline, 'startup_timeout_seconds': self._options.startup_timeout_seconds})
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as control:
                    control.bind(('127.0.0.1', 0))
                    control.listen(8)
                    state = {'schema': SCHEMA, 'identity': identity, 'generation': generation,
                             'control_port': control.getsockname()[1], 'key': secrets.token_hex(32),
                             'status': 'starting', 'pid': None, 'supervisor_pid': None,
                             'binary_path': spec['binary_path'], 'binary_digest': spec['binary_digest'],
                             'settings_identity': sha256(settings).hexdigest(),
                             'log_path': str(work / 'server.log')}
                    atomic_json(state_path, state)
                    helper = Path(__file__).with_name('rustxng_service.py')
                    try:
                        subprocess.Popen(
                            [sys.executable, str(helper), str(work), str(coordination), str(lease), str(control.fileno())],
                            cwd=work, env={'PATH': os.defpath, 'HOME': str(work)},
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True, close_fds=True,
                            pass_fds=(coordination, lease, control.fileno()),
                        )
                    except OSError:
                        state.update(status='failed', error='launcher_failed')
                        atomic_json(state_path, state)
                        raise failure('start_failed', 'RustXNG launcher could not execute; check the Python installation.') from None
                    transferred = True
            finally:
                # Do not LOCK_UN: the supervisor/native child intentionally hold
                # the same open-file-description lease until both have exited.
                os.close(lease)
        finally:
            if not transferred:
                fcntl.flock(coordination, fcntl.LOCK_UN)
            os.close(coordination)
        # The helper owns the preparation lock through readiness + atomic state
        # publication, even when this initiating Gear process is interrupted.
        coordination = private_open(directory / 'prepare.lock', os.O_RDWR)
        try:
            _lock(coordination, deadline)
            state = read_json(directory / 'state.json')
            _validate_state(state, identity)
            if state['status'] == 'failed':
                category = state.get('error')
                if category == 'port_in_use':
                    raise failure('port_in_use', 'RustXNG loopback port is already in use; no existing service was stopped.')
                raise failure('start_failed', 'RustXNG failed to start; inspect its private bounded log. '
                              + _start_reason(category))
            return _request_ready(state, deadline)
        finally:
            fcntl.flock(coordination, fcntl.LOCK_UN)
            os.close(coordination)

    def _inputs(self) -> tuple[dict[str, Any], bytes]:
        options = self._options
        try:
            binary = options.binary_path.resolve(strict=True)
            if not stat.S_ISREG(binary.stat().st_mode) or not os.access(binary, os.X_OK):
                raise OSError(errno.EACCES, 'Executable required')
            digest = binary_digest(binary)
        except OSError as error:
            raise failure('binary_unavailable', f'RustXNG binary_path is not an accessible executable (errno {error.errno}). '
                          'Complete explicit native setup; OS protections are not modified.') from None
        settings = b''
        if options.settings_path is not None:
            try:
                with open_regular_input(options.settings_path) as stream:
                    settings = stream.read(1024 * 1024 + 1)
                if len(settings) > 1024 * 1024:
                    raise ValueError('Settings size')
                tomllib.loads(settings.decode())
            except (OSError, ValueError, UnicodeError):
                raise failure('settings_invalid', 'RustXNG settings_path must contain a readable TOML file of at most 1 MiB.') from None
        environment = dict(self._environment)
        # CA files can change in place; include their bytes in private identity.
        ca_identity: dict[str, str] = {}
        for name in ('SSL_CERT_FILE', 'SSL_CERT_DIR'):
            if name in environment:
                path = Path(environment[name])
                if not path.is_absolute():
                    raise failure('environment_invalid', 'RustXNG CA paths must be absolute.')
                try:
                    if name == 'SSL_CERT_FILE':
                        ca_identity[name] = binary_digest(path)
                    else:
                        ca_identity[name] = sha256(encode([(str(p), binary_digest(p)) for p in sorted(path.iterdir()) if p.is_file()])).hexdigest()
                except OSError as error:
                    raise failure('environment_invalid', f'RustXNG {name} must reference readable regular CA files '
                                  f'(errno {error.errno}).') from None
        return {**({'embedded_settings': True} if options.settings_path is None else {}),
                'schema': SCHEMA, 'binary_path': str(binary), 'binary_digest': digest,
                'settings_digest': sha256(settings).hexdigest(), 'environment': environment,
                'ca_identity': ca_identity, 'port': options.port,
                'idle_timeout_seconds': options.idle_timeout_seconds}, settings


def open_regular_input(path: Path) -> BinaryIO:
    """Opens a regular input without waiting for a FIFO writer.

    Args:
        path: Binary, settings or CA path; symlinks to regular inputs are allowed.

    Returns:
        Binary stream whose opened descriptor has been checked with fstat.

    Raises:
        OSError: If the input cannot be opened or is not a regular file.
    """
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, 'RustXNG input must be a regular file', str(path))
        return os.fdopen(fd, 'rb')
    except BaseException:
        os.close(fd)
        raise


def binary_digest(path: Path) -> str:
    digest = sha256()
    with open_regular_input(path) as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _lock(fd: int, deadline: float) -> None:
    import fcntl

    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            wait_seconds = deadline - time.monotonic()
            if wait_seconds <= 0:
                raise failure('lock_timeout', 'RustXNG preparation lock deadline exceeded; another preparation may still be running.')
            time.sleep(min(0.025, wait_seconds))


def _validate_state(state: dict[str, Any], identity: str) -> None:
    if (state.get('schema') != SCHEMA or state.get('identity') != identity
            or state.get('status') not in {'starting', 'ready', 'failed'}
            or not isinstance(state.get('generation'), str)
            or type(state.get('control_port')) is not int or not 1 <= state['control_port'] <= 65535
            or not isinstance(state.get('key'), str) or len(state['key']) != 64):
        raise failure('state_invalid', 'RustXNG private state has an invalid schema or identity.')
    try:
        bytes.fromhex(state['key'])
    except ValueError:
        raise failure('state_invalid', 'RustXNG private state has an invalid ownership key.') from None


def _request_ready(state: dict[str, Any], deadline: float) -> str:
    nonce = secrets.token_hex(16)
    request = {'nonce': nonce, 'generation': state['generation']}
    try:
        with socket.create_connection(('127.0.0.1', state['control_port']), timeout=remaining(deadline)) as connection:
            send_packet(connection, request, state['key'], deadline)
            response = receive_packet(connection, state['key'], deadline)
    except (OSError, GearError):
        raise failure('ownership_unverified', 'RustXNG owner is unavailable or unverified; no process was adopted or stopped. '
                      'Retry after native idle expiry or inspect private state.') from None
    if response.get('nonce') != nonce or response.get('generation') != state['generation']:
        raise failure('ownership_unverified', 'RustXNG ownership response did not match this request.')
    if response.get('status') != 'ready':
        raise failure('not_ready', 'RustXNG owned process failed its readiness check; no search was sent.')
    port = response.get('port')
    if type(port) is not int or not 1 <= port <= 65535:
        raise failure('control_invalid', 'RustXNG owner returned an invalid loopback port.')
    return f'http://127.0.0.1:{port}'


def _start_reason(category: object) -> str:
    reasons = {'configuration': 'Native settings were rejected.', 'permission': 'Execution was denied; use explicit setup.',
               'architecture': 'Executable format or architecture is unsupported.', 'deadline': 'Readiness deadline exceeded.',
               'identity': 'Health/config did not identify the expected RustXNG service.',
               'binary_changed': 'The executable changed during startup.', 'early_exit': 'The native process exited early.'}
    return reasons[category] if isinstance(category, str) and category in reasons else 'Launcher or native startup failed.'


def build_rustxng_manager(config: WebSearchConfig | RustXNGSearchConfig | None,
                          environment: Mapping[str, str]) -> RustXNGManager | None:
    """Constructs only for managed search; performs no disk/process operations.

    Args:
        config: Enabled search configuration, or None when disabled.
        environment: Effective Gear process inputs, never passed through wholesale.

    Returns:
        Inert native manager, absent for every other provider or mode.
    """
    if not isinstance(config, RustXNGSearchConfig) or not isinstance(config.options, RustXNGManagedOptions):
        return None
    if environment.get('XDG_STATE_HOME'):
        root = Path(environment['XDG_STATE_HOME'])
        if not root.is_absolute():
            raise failure('environment_invalid', 'XDG_STATE_HOME must be absolute for managed RustXNG.')
    else:
        home = environment.get('HOME')
        if not home or not Path(home).is_absolute():
            raise failure('environment_invalid', 'Managed RustXNG requires an absolute HOME or XDG_STATE_HOME.')
        root = Path(home) / '.local/state'
    return RustXNGManager(config.options, root / 'gear/rustxng', environment)
