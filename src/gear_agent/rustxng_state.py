"""Private, bounded POSIX state and authenticated local control messages."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any
import hmac
import json
import os
import socket
import stat
import time
from uuid import uuid4

from gear_agent.errors import GearError, gear_error


SCHEMA = 1
MAX_STATE_BYTES = 1024 * 1024
MAX_PACKET_BYTES = 65536


def failure(category: str, message: str) -> GearError:
    return gear_error('rustxng_' + category, message, 'rustxng_managed', True, {})


def private_directory(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise failure('state_permissions', 'RustXNG state requires a private, user-owned directory without symlinks.')


def private_open(path: Path, flags: int) -> int:
    # Validate the opened descriptor without waiting for a FIFO peer first.
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        os.close(fd)
        raise failure('state_permissions', 'RustXNG state requires private, user-owned regular files.')
    return fd


def atomic_bytes(path: Path, data: bytes) -> None:
    temporary = path.with_name('.' + path.name + '.' + uuid4().hex)
    try:
        with os.fdopen(private_open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY), 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def encode(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    atomic_bytes(path, encode(value))


def read_json(path: Path) -> dict[str, Any]:
    try:
        with os.fdopen(private_open(path, os.O_RDONLY), 'rb') as stream:
            raw = stream.read(MAX_STATE_BYTES + 1)
        if len(raw) > MAX_STATE_BYTES:
            raise ValueError('State size')
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError('State type')
        return value
    except (ValueError, RecursionError):
        raise failure('state_invalid', 'RustXNG private state is corrupt; inspect the private state directory.') from None


def remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise failure('startup_timeout', 'RustXNG preparation exceeded its deadline.')
    return seconds


def send_packet(connection: socket.socket, data: dict[str, Any], key: str, deadline: float) -> None:
    payload = encode(data)
    packet = encode({'data': data, 'mac': hmac.new(bytes.fromhex(key), payload, sha256).hexdigest()}) + b'\n'
    if len(packet) > MAX_PACKET_BYTES:
        raise failure('control_invalid', 'RustXNG control response exceeds its limit.')
    connection.settimeout(remaining(deadline))
    connection.sendall(packet)


def receive_packet(connection: socket.socket, key: str, deadline: float) -> dict[str, Any]:
    raw = bytearray()
    while not raw.endswith(b'\n'):
        connection.settimeout(remaining(deadline))
        part = connection.recv(min(4096, MAX_PACKET_BYTES + 1 - len(raw)))
        if not part or len(raw) + len(part) > MAX_PACKET_BYTES:
            raise failure('control_invalid', 'RustXNG control response is missing or oversized.')
        raw.extend(part)
    try:
        envelope = json.loads(raw)
        data, mac = envelope['data'], envelope['mac']
        if not isinstance(data, dict) or not isinstance(mac, str):
            raise ValueError('Control type')
        expected = hmac.new(bytes.fromhex(key), encode(data), sha256).hexdigest()
        if not hmac.compare_digest(expected, mac):
            raise ValueError('Control authentication')
    except (KeyError, ValueError, TypeError, RecursionError):
        raise failure('ownership_unverified', 'RustXNG service ownership could not be authenticated.') from None
    return data
