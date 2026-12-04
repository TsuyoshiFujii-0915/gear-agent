"""Read-only RustXNG diagnostics and a single optional production search."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit
import json
import platform
import re

import httpx

from gear_agent.config import load_rustxng_check_config
from gear_agent.errors import GearError
from gear_agent.rustxng_config import RustXNGSearchOptions, identified_version
from gear_agent.rustxng_http import read_before_deadline
from gear_agent.rustxng_manager import RustXNGManager, build_rustxng_manager, open_regular_input
from gear_agent.rustxng_setup import check_architecture, native_target
from gear_agent.tools.providers.rustxng import RustXNGSearchProvider


def _failure(message: str) -> GearError:
    return GearError('rustxng_check_failed', message, 'rustxng_check', True, {})


def _get(endpoint: str, route: str, headers: dict[str, str], trust_env: bool, timeout: int) -> bytes:
    try:
        with httpx.Client(headers=headers, trust_env=trust_env, follow_redirects=False) as client:
            request = client.build_request('GET', endpoint.rstrip('/') + route, timeout=timeout)
            response = client.send(request, stream=True)
            try:
                if response.status_code != 200:
                    raise _failure(f'{route} returned HTTP {response.status_code}.')
                if response.headers.get('content-encoding', 'identity').lower() != 'identity':
                    raise _failure(f'{route} returned unsupported content encoding.')
                body = bytearray()
                for chunk in response.iter_raw():
                    if len(body) + len(chunk) > 256 * 1024:
                        raise _failure(f'{route} exceeded its byte limit.')
                    body.extend(chunk)
                return bytes(body)
            finally:
                response.close()
    except httpx.HTTPError as exc:
        raise _failure(f'{route} request failed ({type(exc).__name__}).') from None


@dataclass(frozen=True)
class _RunningOnly:
    manager: RustXNGManager

    def ensure_ready(self) -> str:
        """Resolves the authenticated owner without starting or reviving a server."""
        return self.manager.running_service()[0]


def check(path: Path, query: str | None, environment: Mapping[str, str]) -> None:
    config = load_rustxng_check_config(path, environment)
    options = config.options
    print(f'Mode: {options.mode}')
    manager = build_rustxng_manager(config, environment)
    if isinstance(options, RustXNGSearchOptions):
        endpoint = options.base_url
        parts = urlsplit(endpoint)
        # Proxy paths, DNS labels and credentials can identify private services.
        display = parts.netloc if parts.hostname in {'127.0.0.1', 'localhost', '::1'} else '[configured host]'
        print(f'Endpoint: {parts.scheme}://{display} (web_search.rustxng.base_url)')
        print('Binary and logs: maintained by external operator.')
    else:
        assert manager is not None
        print(f'Binary: {json.dumps(str(options.binary_path))} (checking configured executable and content identity)')
        target = native_target()
        with open_regular_input(options.binary_path) as stream:
            interpreted = stream.read(2) == b'#!'
        if interpreted:
            print('Target: interpreted launcher (native target is not encoded in a script).')
        else:
            check_architecture(options.binary_path, target)
            print(f'Target: compatible with {target.partition("-")[0]} on {platform.system()}')
        endpoint, log = manager.running_service()
        print(f'Endpoint: {endpoint}\nLog: {json.dumps(str(log))}')
    headers = {'Accept-Encoding': 'identity'}
    if config.api_key is not None:
        headers['Authorization'] = 'Bearer ' + config.api_key
    def read_route(route: str) -> bytes:
        read = partial(_get, endpoint, route, headers, manager is None, config.timeout_seconds)
        return read_before_deadline(read, config.timeout_seconds, route, _failure)

    if read_route('/healthz').strip() != b'OK':
        raise _failure('/healthz returned an unexpected response.')
    print('Health: OK')
    raw = read_route('/config')
    try:
        metadata = json.loads(raw)
    except (ValueError, RecursionError):
        raise _failure('/config returned invalid JSON.') from None
    version = identified_version(metadata)
    if not re.fullmatch(r'RustXNG [0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.-]+)?', version):
        raise _failure('/config returned an unrecognized version string.')
    print(f'Identity: {version}')
    if 'formats' in metadata:
        formats = metadata['formats']
        if not isinstance(formats, list) or 'json' not in formats:
            raise _failure('/config does not enable the JSON search format.')
        print('JSON search format: enabled')
    else:
        print('JSON search format: not advertised by /config. An explicit search can verify it.')
    if query is None:
        print('Search: skipped (use --search-query to send one query to upstream engines).')
        return
    if not query.strip():
        raise _failure('Expected a nonblank search query.')
    print(f'Sending query to the configured upstream engines: {json.dumps(query, ensure_ascii=True)}', flush=True)
    provider = RustXNGSearchProvider(replace(config, max_results=min(5, config.max_results)),
                                     _RunningOnly(manager) if manager is not None else None)
    result = provider.search(query).serialize('rustxng')
    failures = result['provider_metadata']['rustxng']['unresponsive_engines']
    print(f'Search: {len(result["results"])} results')
    if failures:
        counts = Counter(failure['reason'] for failure in failures)
        print('Partial engine failures (reported): ' + json.dumps(counts, sort_keys=True))
