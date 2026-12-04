"""Detached owner of one native process, its lease and bounded private logs."""
from __future__ import annotations

# An absolute script entry point works in both installed and editable packages,
# without inheriting a project-controlled PYTHONPATH into the detached owner.
import sys
from pathlib import Path
if __package__ in {None, ''}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hashlib import sha256
from queue import Queue, Empty
from threading import Thread
from typing import Any, BinaryIO
import errno
import fcntl
import os
import socket
import subprocess
import time

import httpx
import psutil

from gear_agent.errors import GearError
from gear_agent.rustxng_manager import binary_digest
from gear_agent.rustxng_state import (
    atomic_json, encode, failure, private_open, read_json,
    receive_packet, remaining, send_packet,
)


LOG_LIMIT = 1024 * 1024
HEALTH_LIMIT = 256 * 1024


class BoundedLog:
    """Continuously drains native output to two private files of at most 1 MiB."""

    def __init__(self, path: Path, source: BinaryIO) -> None:
        self._path = path
        self._source = source
        self.category = 'early_exit'
        self.thread = Thread(target=self._drain, daemon=True)
        self.thread.start()

    def _drain(self) -> None:
        output: BinaryIO | None = None
        try:
            output = os.fdopen(private_open(self._path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY), 'wb')
            size = 0
            while block := self._source.read1(16384):
                if b'invalid settings' in block or b'could not read settings' in block:
                    self.category = 'configuration'
                if b'could not listen' in block or b'Address already in use' in block:
                    self.category = 'port_in_use'
                if size + len(block) > LOG_LIMIT:
                    output.close()
                    os.replace(self._path, self._path.with_suffix('.log.1'))
                    output = os.fdopen(private_open(self._path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY), 'wb')
                    size = 0
                output.write(block)
                output.flush()
                size += len(block)
        except (OSError, GearError):
            # The owner fails and stops its child; it never silently discards
            # output or leaves a server blocked on an unread PIPE.
            self.category = 'log_failed'
        finally:
            if output is not None:
                output.close()
            self._source.close()


class ListenerNotReady(Exception):
    """The owned child has not acquired its exact loopback listener yet."""


def _require_listener(pid: int, port: int) -> None:
    try:
        connections = psutil.Process(pid).net_connections(kind='tcp')
    except psutil.NoSuchProcess:
        raise ListenerNotReady() from None
    except psutil.Error:
        raise failure('ownership_unverified', 'Cannot verify the native child listener with OS process information.') from None
    if not any(item.status == psutil.CONN_LISTEN and item.laddr.ip == '127.0.0.1'
               and item.laddr.port == port for item in connections):
        raise ListenerNotReady()


class Probe:
    """Bounds wall time as well as HTTP inactivity, including slow headers."""

    def __init__(self) -> None:
        self._worker: Thread | None = None

    def check(self, port: int, deadline: float, child: subprocess.Popen[bytes]) -> dict[str, Any]:
        if self._worker is not None and self._worker.is_alive():
            raise failure('not_ready', 'An earlier RustXNG health request is still pending.')
        result: Queue[dict[str, Any] | BaseException] = Queue(maxsize=1)
        def inspect() -> None:
            try:
                result.put(_probe(port, deadline, child.pid))
            except BaseException as error:
                result.put(error)
        self._worker = Thread(target=inspect, daemon=True)
        self._worker.start()
        while True:
            if child.poll() is not None:
                raise ListenerNotReady()
            try:
                value = result.get(timeout=min(0.025, remaining(deadline)))
                break
            except Empty:
                continue
        if isinstance(value, BaseException):
            raise value
        return value


def _probe(port: int, deadline: float, pid: int) -> dict[str, Any]:
    _require_listener(pid, port)
    with httpx.Client(trust_env=False, follow_redirects=False) as client:
        bodies = []
        for path in ('/healthz', '/config'):
            with client.stream('GET', f'http://127.0.0.1:{port}' + path,
                               headers={'Accept-Encoding': 'identity'}, timeout=remaining(deadline)) as response:
                if response.status_code != 200 or response.headers.get('Content-Encoding', 'identity') != 'identity':
                    raise failure('identity_invalid', 'RustXNG health/config response is invalid.')
                body = bytearray()
                for chunk in response.iter_raw():
                    remaining(deadline)
                    if len(body) + len(chunk) > HEALTH_LIMIT:
                        raise failure('identity_invalid', 'RustXNG health/config response is oversized.')
                    body.extend(chunk)
                bodies.append(bytes(body))
        import json
        if bodies[0].strip() != b'OK':
            raise failure('identity_invalid', 'RustXNG health response is invalid.')
        config = json.loads(bodies[1])
        version = config.get('version')
        if (not isinstance(version, str) or not version.startswith('RustXNG ') or len(version) > 200
                or not isinstance(config.get('engines'), list)
                or not isinstance(config.get('brand'), dict)
                or config['brand'].get('GIT_URL') not in {'https://github.com/sahenjp/RustXNG', 'https://github.com/RustXNG/RustXNG'}):
            raise failure('identity_invalid', 'RustXNG config does not identify a supported service.')
        _require_listener(pid, port)
        return {'version': version, 'config_digest': sha256(encode(config)).hexdigest()}


def _choose_port(requested: int | None) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reserve:
        try:
            reserve.bind(('127.0.0.1', 0 if requested is None else requested))
        except OSError as error:
            if error.errno == errno.EADDRINUSE:
                raise failure('port_in_use', 'The explicit RustXNG port is occupied.') from None
            raise
        return reserve.getsockname()[1]


def _stop_owned(child: subprocess.Popen[bytes]) -> None:
    # A live, unreaped Popen child cannot have its PID recycled. Never signal
    # processes named by persisted state or by a port/HTTP branding response.
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=1)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=1)


def serve(work: Path, coordination: int, lease: int, control_fd: int) -> None:
    spec = read_json(work / 'launch.json')
    state_path = work.parent / 'state.json'
    state = read_json(state_path)
    state['supervisor_pid'] = os.getpid()
    child: subprocess.Popen[bytes] | None = None
    log: BoundedLog | None = None
    locked = True
    ready = False
    category = 'early_exit'
    deadline = spec['deadline']
    probe = Probe()
    with socket.socket(fileno=control_fd) as control:
        try:
            for attempt in range(3):
                port = _choose_port(spec['port'])
                argv = [spec['binary_path']]
                if 'embedded_settings' not in spec:
                    argv.extend(['--config', str(work / 'settings.toml')])
                argv.extend(['--bind', '127.0.0.1', '--port', str(port)])
                environment = {'PATH': os.defpath, 'HOME': str(work), 'RUST_LOG': 'info', **spec['environment'],
                               'SEARXNG_BIND_ADDRESS': '127.0.0.1', 'SEARXNG_PORT': str(port),
                               'RUSTXNG_IDLE_TIMEOUT': str(spec['idle_timeout_seconds'])}
                if binary_digest(Path(spec['binary_path'])) != spec['binary_digest']:
                    category = 'binary_changed'
                    break
                child = subprocess.Popen(argv, cwd=work, env=environment, stdin=subprocess.DEVNULL,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         start_new_session=True, close_fds=True, pass_fds=(lease,))
                assert child.stdout is not None
                log = BoundedLog(work / 'server.log', child.stdout)
                if binary_digest(Path(spec['binary_path'])) != spec['binary_digest']:
                    category = 'binary_changed'
                    break
                while time.monotonic() < deadline:
                    if log.category == 'log_failed':
                        category = 'log_failed'
                        break
                    if child.poll() is not None:
                        log.thread.join(timeout=0.1)
                        category = log.category
                        break
                    try:
                        identification = probe.check(port, deadline, child)
                        if child.poll() is not None:
                            category = 'early_exit'
                            break
                        ready = True
                        break
                    except (httpx.ConnectError, ListenerNotReady):
                        time.sleep(min(0.025, remaining(deadline)))
                    except httpx.TimeoutException:
                        category = 'deadline'
                        break
                    except GearError as error:
                        category = 'deadline' if error.error_type == 'rustxng_startup_timeout' else 'identity'
                        break
                    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
                        category = 'identity'
                        break
                else:
                    category = 'deadline'
                if ready:
                    break
                _stop_owned(child)
                log.thread.join(timeout=0.2)
                if log.category in {'configuration', 'port_in_use', 'log_failed'}:
                    category = log.category
                # Retry an automatically chosen port only after a positively
                # classified bind collision, never arbitrary native failures.
                if spec['port'] is not None or category != 'port_in_use' or attempt == 2:
                    break
                remaining(deadline)
            if not ready or child is None or log is None:
                state.update(status='failed', error=category)
                return
            state.update(status='ready', pid=child.pid, endpoint=f'http://127.0.0.1:{port}',
                         **identification)
            atomic_json(state_path, state)
            fcntl.flock(coordination, fcntl.LOCK_UN)
            os.close(coordination)
            locked = False
            control.settimeout(0.1)
            while child.poll() is None:
                if log.category == 'log_failed':
                    raise failure('log_failed', 'The private RustXNG log cannot be written.')
                try:
                    connection, _ = control.accept()
                except socket.timeout:
                    continue
                with connection:
                    request_deadline = time.monotonic() + min(5, spec['startup_timeout_seconds'])
                    try:
                        request = receive_packet(connection, state['key'], request_deadline)
                        if request.get('generation') != state['generation'] or not isinstance(request.get('nonce'), str):
                            continue
                        current = probe.check(port, request_deadline, child)
                        status = 'ready' if (child.poll() is None and current == identification
                                             and log.category != 'log_failed') else 'unavailable'
                        response = {'nonce': request['nonce'], 'generation': state['generation'],
                                    'status': status, 'port': port}
                        send_packet(connection, response, state['key'], request_deadline)
                    except (OSError, GearError, httpx.HTTPError, ListenerNotReady, ValueError, TypeError, AttributeError):
                        # Fail this control request closed. No periodic health
                        # traffic, automatic restart or search is issued here.
                        continue
        except OSError as error:
            category = {errno.EACCES: 'permission', errno.EPERM: 'permission', errno.ENOEXEC: 'architecture',
                        errno.EADDRINUSE: 'port_in_use'}.get(error.errno, 'local_io')
            state.update(status='failed', error=category)
        except GearError as error:
            state.update(status='failed', error='port_in_use' if error.error_type == 'rustxng_port_in_use' else 'deadline')
        finally:
            if child is not None:
                _stop_owned(child)
            if log is not None:
                log.thread.join(timeout=0.5)
            if locked:
                if state['status'] != 'failed':
                    state.update(status='failed', error=category)
                atomic_json(state_path, state)
                fcntl.flock(coordination, fcntl.LOCK_UN)
                os.close(coordination)
            os.close(lease)


def main() -> None:
    os.umask(0o077)
    work, coordination, lease, control = sys.argv[1:]
    serve(Path(work), int(coordination), int(lease), int(control))


if __name__ == '__main__':
    main()
