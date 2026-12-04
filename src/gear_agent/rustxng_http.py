"""Wall-clock supervision of synchronous RustXNG setup and diagnostic HTTP."""
from __future__ import annotations

from collections.abc import Callable
from multiprocessing import get_context
from multiprocessing.connection import Connection
from time import monotonic

from gear_agent.errors import GearError


def _read(operation: Callable[[], bytes], writer: Connection) -> None:
    with writer:
        try:
            body = operation()
        except GearError as error:
            writer.send(error.message)
        except Exception as error:
            # Transport exceptions may contain private URLs or credentials.
            writer.send(f'HTTP worker failed ({type(error).__name__}).')
        else:
            # Signal completion only after the network operation closed its client.
            writer.send(None)
            writer.send_bytes(body)


def read_before_deadline(operation: Callable[[], bytes], seconds: int, label: str,
                         failure: Callable[[str], GearError]) -> bytes:
    """Runs one bounded HTTP read under a parent-owned monotonic deadline.

    Args:
        operation: Spawnable read that owns its HTTP client and limits response bytes.
        seconds: Wall-clock budget including startup, redirects, headers and body.
        label: Public diagnostic stage, independent of the endpoint and credentials.
        failure: Error constructor for the calling command.

    Returns:
        Validated response bytes from the completed read.

    Raises:
        GearError: If the deadline expires or the HTTP operation fails.
    """
    end = monotonic() + seconds
    context = get_context('spawn')
    reader, writer = context.Pipe(duplex=False)
    with reader, writer:
        worker = context.Process(target=_read, args=(operation, writer), daemon=True)
        worker.start()
        writer.close()
        try:
            remaining = end - monotonic()
            if remaining <= 0 or not reader.poll(remaining):
                raise failure(f'{label} exceeded its deadline.')
            try:
                error = reader.recv()
                if error is not None:
                    raise failure(error)
                return reader.recv_bytes()
            except EOFError:
                raise failure(f'{label} HTTP worker exited before returning its response.') from None
        finally:
            # The child owns only the network read. Files and the installation
            # lock stay in the caller and unwind normally on timeout/interrupt.
            if worker.is_alive():
                worker.kill()
            worker.join()
            worker.close()
