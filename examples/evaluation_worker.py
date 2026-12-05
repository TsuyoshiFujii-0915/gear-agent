"""Supervise local retry evaluation processes and their Docker containers on Linux and macOS."""

from collections.abc import Callable
from contextvars import ContextVar
from multiprocessing import get_context
from multiprocessing.process import BaseProcess
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from types import FrameType
from uuid import uuid4

from gear_agent.config import DEFAULT_DOCKER_IMAGE


# The parent can release a container even when its worker cannot run Python cleanup.
_CONTAINER_LEASES: ContextVar[Path | None] = ContextVar('container_leases', default=None)


def _remove_container(name: str) -> None:
    subprocess.run(['docker', 'rm', '--force', name], check=True, capture_output=True, timeout=5)


def container_test(workspace: Path, command: list[str], mounts: list[str]) -> subprocess.CompletedProcess[str]:
    """Run the evaluator with a private container name registered before Docker starts."""
    name = f'gear-retry-{uuid4().hex}'
    leases = _CONTAINER_LEASES.get()
    marker = leases / name if leases is not None else None
    if marker is not None:
        marker.touch(exist_ok=False)
    try:
        result = subprocess.run([
            'docker', 'run', '--rm', '--name', name, '--pull=never', '--network=none', '--read-only',
            '--pids-limit=32', '--memory=128m', '--cap-drop=ALL', '--security-opt=no-new-privileges',
            '-v', f'{workspace / "retry.py"}:/retry.py:ro', *mounts, DEFAULT_DOCKER_IMAGE,
            'timeout', '-k', '1', '8', 'python', '-I', '-B', *command,
        ], capture_output=True, text=True, timeout=20, check=False)
    except FileNotFoundError:
        # exec failed before a Docker client could create a container.
        if marker is not None:
            marker.unlink()
        raise
    except BaseException:
        # subprocess.run has killed and waited for its client. A daemon-side container can outlive it.
        _remove_container(name)
        if marker is not None:
            marker.unlink()
        raise
    if result.returncode < 0 or result.returncode == 125:
        _remove_container(name)
    if marker is not None:
        marker.unlink()
    return result


def _cancel(signum: int, frame: FrameType | None) -> None:
    raise SystemExit(128 + signum)


def _run_worker(target: Callable[..., object], arguments: tuple[object, ...], leases: Path) -> None:
    os.setsid()
    signal.signal(signal.SIGTERM, _cancel)
    _CONTAINER_LEASES.set(leases)
    target(*arguments)


def _signal_worker(worker: BaseProcess, sig: signal.Signals) -> None:
    pid = worker.pid
    if pid is None:
        raise RuntimeError('Evaluation worker has not been started.')
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        # A spawn interrupted before setsid() has no group or evaluator children yet.
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def bounded(target: Callable[..., object], arguments: tuple[object, ...], seconds: int) -> str:
    """Enforce a trial deadline, then reap its local worker and release any active container."""
    with TemporaryDirectory(prefix='gear-retry-') as scratch:
        leases = Path(scratch)
        worker = get_context('spawn').Process(target=_run_worker, args=(target, arguments, leases))
        deadline = monotonic() + seconds
        worker.start()
        try:
            worker.join(max(0.0, deadline - monotonic()))
            if worker.is_alive():
                return 'deadline_exceeded'
            return 'finished' if worker.exitcode == 0 else 'worker_error'
        finally:
            if worker.is_alive():
                _signal_worker(worker, signal.SIGTERM)
                worker.join(1)
                if worker.is_alive():
                    _signal_worker(worker, signal.SIGKILL)
                    worker.join()
            worker.close()
            for marker in leases.iterdir():
                _remove_container(marker.name)
