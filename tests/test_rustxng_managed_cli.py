from __future__ import annotations

from pathlib import Path
import json
import os
import signal
import select
from threading import Event, Thread
import subprocess
import sys
import time

import pytest

from gear_agent.config import DEFAULT_CONFIG_TEXT
from tests.test_headless import model_endpoint, json_response, message, tool_call
from tests.test_rustxng_managed import native, managed_text, events


def cli_environment(root: Path) -> dict[str, str]:
    return {**os.environ, 'HOME': str(root), 'XDG_STATE_HOME': str(root / 'state'),
            'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'src')}


def invoke(root: Path, arguments: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, '-m', 'gear_agent.cli', '--config', str(root / 'config.toml'),
                           '--workdir', str(root), '--session-dir', str(root / 'sessions'), *arguments],
                          env=cli_environment(root), cwd=root, capture_output=True, text=True, timeout=15)


@pytest.mark.parametrize('arguments', [
    ['--help'], ['init'], ['resume', 'missing'], ['resume', '--latest'],
    ['run', '--prompt', ' '], ['run', '--prompt-file', 'missing.txt'],
    ['--workdir', '/nonexistent-gear-managed-test', 'run', '--prompt', 'task'],
])
def test_non_execution_commands_and_local_errors_do_not_start(tmp_path: Path, native: tuple[Path, Path, Path],
                                                            arguments: list[str]) -> None:
    binary, settings, record = native
    (tmp_path / 'config.toml').write_text(managed_text(binary, settings))
    result = invoke(tmp_path, arguments)
    assert result.returncode in {0, 1}
    assert not events(record)
    assert not (tmp_path / 'state/gear/rustxng').exists()


def test_model_check_and_existing_artifacts_do_not_start(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    with model_endpoint([]) as (url, calls):
        text = managed_text(binary, settings).replace('http://localhost:1234/v1/responses', url)
        (tmp_path / 'config.toml').write_text(text)
        check = invoke(tmp_path, ['model', 'check', '--json'])
        assert check.returncode in {0, 1}
        existing = tmp_path / 'existing'
        existing.mkdir()
        result = invoke(tmp_path, ['run', '--prompt', 'task', '--run-dir', str(existing)])
    assert result.returncode == 1 and 'artifact_destination_exists' in result.stderr
    assert not events(record) and not calls


def test_headless_prepares_before_model_and_reuses_for_tool(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    settings.write_text(settings.read_text().replace('0.1', '1'))
    with model_endpoint([json_response(tool_call('web_search', {'query': 'from-model'})),
                         json_response(message('done'))]) as (url, calls):
        (tmp_path / 'config.toml').write_text(managed_text(binary, settings).replace('http://localhost:1234/v1/responses', url))
        result = invoke(tmp_path, ['run', '--prompt', 'task'])
    assert result.returncode == 0, result.stderr
    assert len(calls) == 2
    assert sum(row['event'] == 'launch' for row in events(record)) == 1
    assert sum(row['event'] == 'search:from-model' for row in events(record)) == 1
    assert not any(row['event'] == 'exit' for row in events(record))


def test_prepare_failure_prevents_model_request(tmp_path: Path, native: tuple[Path, Path, Path]) -> None:
    binary, settings, record = native
    with model_endpoint([]) as (url, calls):
        (tmp_path / 'config.toml').write_text(managed_text(tmp_path / 'missing', settings).replace('http://localhost:1234/v1/responses', url))
        result = invoke(tmp_path, ['run', '--prompt', 'task'])
    assert result.returncode == 1 and 'rustxng_binary_unavailable' in result.stderr
    assert not calls and not events(record)


@pytest.mark.parametrize('selection', ['disabled', 'other', 'external'])
def test_inactive_managed_config_never_checks_binary(tmp_path: Path, selection: str) -> None:
    with model_endpoint([json_response(message('done'))]) as (url, calls):
        if selection == 'other':
            text = DEFAULT_CONFIG_TEXT.replace('web_search = false', 'web_search = true')
        else:
            text = managed_text(tmp_path / 'missing', tmp_path / 'missing-settings')
            if selection == 'disabled':
                text = text.replace('web_search = true', 'web_search = false')
            else:
                start = text.index('[web_search.rustxng]')
                end = text.index('[web_fetch]', start)
                text = text[:start] + '[web_search.rustxng]\nmode = "external"\nbase_url = "http://127.0.0.1:1"\n' + text[end:]
        (tmp_path / 'config.toml').write_text(text.replace('http://localhost:1234/v1/responses', url))
        env = cli_environment(tmp_path)
        env['TAVILY_API_KEY'] = 'test-key'
        result = subprocess.run([sys.executable, '-m', 'gear_agent.cli', '--config', str(tmp_path / 'config.toml'),
                                 '--workdir', str(tmp_path), 'run', '--prompt', 'task'], cwd=tmp_path,
                                env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert len(calls) == 1 and not (tmp_path / 'state/gear/rustxng').exists()


@pytest.mark.parametrize('resume', [False, True])
def test_actual_tui_start_and_resume_prepare_shared_service(tmp_path: Path, native: tuple[Path, Path, Path], resume: bool) -> None:
    import pty
    from gear_agent.store.jsonl import JsonlContextStore

    binary, settings, record = native
    settings.write_text(settings.read_text().replace('0.1', '1'))
    (tmp_path / 'config.toml').write_text(managed_text(binary, settings))
    session = 'existing-session'
    if resume:
        JsonlContextStore(tmp_path / 'sessions').append(session, 'user_input', {'text': 'hello'})
    master, slave = pty.openpty()
    process = subprocess.Popen([sys.executable, '-m', 'gear_agent.cli', '--config', str(tmp_path / 'config.toml'),
                                '--workdir', str(tmp_path), '--session-dir', str(tmp_path / 'sessions'),
                                *(['resume', session] if resume else [])],
                               env=cli_environment(tmp_path), cwd=tmp_path, stdin=slave, stdout=slave, stderr=slave,
                               start_new_session=True)
    os.close(slave)
    stop_reader = Event()
    def drain_terminal() -> None:
        while not stop_reader.is_set():
            if select.select([master], [], [], 0.05)[0]:
                try:
                    if not os.read(master, 65536):
                        return
                except OSError:
                    return
    reader = Thread(target=drain_terminal, daemon=True)
    reader.start()
    try:
        deadline = time.monotonic() + 8
        while sum(row['event'] == '/config' for row in events(record)) < 2 and time.monotonic() < deadline:
            assert process.poll() is None
            time.sleep(0.05)
        assert sum(row['event'] == 'launch' for row in events(record)) == 1
        assert sum(row['event'] == '/config' for row in events(record)) >= 2
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=5)
        assert not any(row['event'] == 'exit' for row in events(record))
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        stop_reader.set()
        reader.join(timeout=1)
        os.close(master)
