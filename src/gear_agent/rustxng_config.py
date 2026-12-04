from __future__ import annotations

from dataclasses import dataclass, field
from ipaddress import ip_address
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlsplit
import re
import unicodedata

from gear_agent.errors import GearError, gear_error


@dataclass(frozen=True)
class RustXNGSearchOptions:
    """Connection-only settings; the configured endpoint is diagnostic-private."""

    mode: Literal['external']
    base_url: str = field(repr=False)


@dataclass(frozen=True)
class RustXNGManagedOptions:
    """Explicit native lifecycle settings; paths never enter public metadata."""

    mode: Literal['managed']
    binary_path: Path = field(repr=False)
    settings_path: Path | None = field(repr=False)
    startup_timeout_seconds: int
    idle_timeout_seconds: int
    port: int | None


@dataclass(frozen=True)
class RustXNGSearchConfig:
    """Keyless search configuration independent of key-required providers."""

    api_key: str | None = field(repr=False)
    max_results: int
    timeout_seconds: int
    provider: Literal['rustxng']
    options: RustXNGSearchOptions | RustXNGManagedOptions


def load_managed_options(options: dict[str, object], search_timeout: int) -> RustXNGManagedOptions:
    """Validates native options without touching files or starting processes.

    Args:
        options: Explicit managed table.
        search_timeout: Search transport timeout used to constrain idle expiry.

    Returns:
        Typed options with the documented 30/600 second defaults.

    Raises:
        GearError: If a path, range or idle/search relationship is invalid.
    """
    allowed = {'mode', 'binary_path', 'settings_path', 'startup_timeout_seconds', 'idle_timeout_seconds', 'port'}
    if options.keys() - allowed:
        raise _managed_invalid('options', 'Unsupported native managed option.')
    binary = _absolute_path(options.get('binary_path'), 'binary_path')
    settings = _absolute_path(options['settings_path'], 'settings_path') if 'settings_path' in options else None
    startup = options.get('startup_timeout_seconds', 30)
    idle = options.get('idle_timeout_seconds', 600)
    if type(startup) is not int or not 1 <= startup <= 300:
        raise _managed_invalid('startup_timeout_seconds', 'Expected an integer from 1 to 300 seconds.')
    if type(idle) is not int or not 0 <= idle <= 2**63 - 1:
        raise _managed_invalid('idle_timeout_seconds', 'Expected a nonnegative 64-bit integer.')
    if idle != 0 and idle < 2 * search_timeout + 1:
        raise _managed_invalid('idle_timeout_seconds', 'Idle timeout must be zero or at least twice the search timeout plus one second.')
    port = options.get('port')
    if 'port' in options and (type(port) is not int or not 1 <= port <= 65535):
        raise _managed_invalid('port', 'Expected a port from 1 to 65535.')
    return RustXNGManagedOptions('managed', binary, settings, startup, idle, port)


def _absolute_path(value: object, key: str) -> Path:
    if (not isinstance(value, str) or not value or not Path(value).is_absolute()
            or any(unicodedata.category(c).startswith('C') for c in value)):
        raise _managed_invalid(key, 'Expected an absolute native path.')
    return Path(value)


def _managed_invalid(key: str, message: str) -> GearError:
    return gear_error('config_value_invalid', f'web_search.rustxng.{key}: {message}',
                      'config', True, {'origin': f'web_search.rustxng.{key}'})


def validate_rustxng_endpoint(value: str) -> str:
    """Validates an operator-controlled endpoint, including local/LAN hosts.

    Args:
        value: Explicit base URL with an optional reverse-proxy path prefix.

    Returns:
        Original validated URL.

    Raises:
        GearError: If the URL contains credentials or unsafe syntax.
    """
    try:
        decoded = unquote(value, errors='strict')
        if (not 0 < len(value) <= 2048 or any(c.isspace() or unicodedata.category(c).startswith('C')
                                             for c in decoded) or '\\' in decoded):
            raise ValueError('Invalid URL characters')
        parsed = urlsplit(value)
        if (parsed.scheme not in {'http', 'https'} or not parsed.hostname
                or parsed.username is not None or parsed.password is not None
                or '?' in value or '#' in value or '%' in parsed.netloc
                or (parsed.port is not None and parsed.port < 1)):
            raise ValueError('Invalid endpoint')
        host = parsed.hostname.encode('idna').decode('ascii')
        try:
            ip_address(host)
        except ValueError:
            if any(re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?', label) is None
                   for label in host.rstrip('.').split('.')):
                raise ValueError('Invalid hostname') from None
    except (ValueError, UnicodeError):
        raise gear_error('config_value_invalid',
                         'web_search.rustxng.base_url requires an HTTP(S) URL without credentials, query or fragment.',
                         'config', True, {'origin': 'web_search.rustxng.base_url'}) from None
    return value


def identified_version(config: object) -> str:
    """Validates the upstream branding shared by readiness and diagnostics."""
    if isinstance(config, dict):
        version = config.get('version')
        brand = config.get('brand')
        if (isinstance(version, str) and version.startswith('RustXNG ') and len(version) <= 200
                and isinstance(config.get('engines'), list) and isinstance(brand, dict)
                and brand.get('GIT_URL') in ('https://github.com/sahenjp/RustXNG', 'https://github.com/RustXNG/RustXNG')):
            return version
    raise gear_error('rustxng_identity_invalid', 'RustXNG config does not identify a supported service.',
                     'rustxng_managed', True, {})
