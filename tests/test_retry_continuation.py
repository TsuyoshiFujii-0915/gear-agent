import json
from dataclasses import replace
from pathlib import Path
from subprocess import run
import sys
from unittest.mock import patch

import pytest

from examples.compaction_comparison import CURRENT, FIXTURES, TURNS
from examples.retry_continuation import run_trial
from gear_agent.agent.jev import JevAnswers, JevClient
from gear_agent.compaction_config import CompactionConfig, DEFAULT_JEV_POLICY, JevConfig
from gear_agent.context_budget import ContextBudgetConfig
from gear_agent.store.jsonl import JsonlContextStore
from gear_agent.tools.filesystem import FileReadTool
from tests.test_headless import json_response, message, model_endpoint
from tests.test_request_telemetry import configuration


def source_run(root: Path) -> Path:
    source = root / 'source'
    workspace = source / 'workspace'
    workspace.mkdir(parents=True)
    for name, content in FIXTURES.items():
        (workspace / name).write_text(content)
    (source / 'scenario.json').write_text(json.dumps({'current': CURRENT, 'turns': TURNS}))
    store = JsonlContextStore(source / 'sessions')
    reader = FileReadTool(workspace)
    for turn, files in zip(TURNS, [list(FIXTURES.keys() - {'retry-ticket.md'}), ['retry-ticket.md']], strict=True):
        store.append('source', 'user_input', {'text': turn})
        calls = [{'type': 'function_call', 'name': 'file_read', 'arguments': json.dumps({'path': name}),
                  'call_id': name} for name in sorted(files)]
        store.append('source', 'model_response', {'output': calls})
        for call in calls:
            name = call['call_id']
            store.append('source', 'tool_call', {'call_id': name, 'name': 'file_read', 'arguments': {'path': name}})
            store.append('source', 'tool_result', {'call_id': name, 'name': 'file_read',
                                                  'result': reader.run({'path': name})})
        store.append('source', 'assistant_message', {'text': 'done'})
    store.append('source', 'user_input', {'text': CURRENT})
    return source


@pytest.mark.parametrize(('condition', 'route'), [
    ('none', 'none'), ('summary', 'summary'), ('jev', 'jev'), ('jev-fallback', 'summary_fallback'),
])
def test_continues_same_source_with_one_pending_request(tmp_path: Path, condition: str, route: str) -> None:
    source = source_run(tmp_path)
    raw = (source / 'sessions/source.jsonl').read_bytes()
    summary = route in ('summary', 'summary_fallback')
    replies = [json_response(message('summary'))] * int(summary) + [json_response(message('proposal'))]
    with model_endpoint(replies) as (url, requests):
        config = configuration(tmp_path, url, False)
        jev = JevConfig('jev-1.13.0', 'private-key', 5, DEFAULT_JEV_POLICY)
        config = replace(config, model=replace(config.model, max_output_tokens=512),
                         context_budget=ContextBudgetConfig(True, 64000, 1024, 5500),
                         compaction=CompactionConfig('jev', 'none', jev))

        def score(state: str, questions: dict[str, str]) -> JevAnswers:
            return JevAnswers(dict.fromkeys(questions, 1.0 if condition == 'jev-fallback' else 0.0),
                              {'input_tokens': 10, 'output_tokens': None})

        with patch.object(JevClient, 'evaluate', side_effect=score) as api:
            output = tmp_path / 'trial'
            run_trial(config, source, output, 'proposal', condition, 1)
    report = json.loads((output / 'result.json').read_text())
    assert report['route'] == route
    assert report['quality'] == 'needs_review'
    assert report['execution'] == 'completed'
    assert api.call_count == int(condition.startswith('jev'))
    assert len(requests) == len(replies)
    assert requests[-1]['input'].count({'role': 'user', 'content': CURRENT}) == 1
    assert [tool['name'] for tool in requests[-1]['tools']] == ['file_read']
    assert (output / 'final.txt').read_text() == 'proposal'
    assert (source / 'sessions/source.jsonl').read_bytes() == raw
    (output / 'workspace/retry.py').write_text('independent')
    assert (source / 'workspace/retry.py').read_text() == FIXTURES['retry.py']
    metrics = json.loads((output / 'metrics.json').read_text())
    assert len(metrics['model']['requests']) == len(requests)
    assert metrics['model']['cache_by_purpose']['agent']['ratio'] is None


def test_oversize_control_stops_before_model_dispatch(tmp_path: Path) -> None:
    with model_endpoint([]) as (url, requests):
        config = configuration(tmp_path, url, False)
        config = replace(config, model=replace(config.model, max_output_tokens=512),
                         context_budget=ContextBudgetConfig(True, 2500, 512, 1000))
        out = tmp_path / 'out'
        run_trial(config, source_run(tmp_path), out, 'proposal', 'none', 0)
    assert requests == []
    result = json.loads((out / 'result.json').read_text())
    assert result['execution'] == 'failed'
    assert result['error']['type'] == 'context_budget_exceeded'


def test_independent_oracle_detects_boundary_regression(tmp_path: Path) -> None:
    verifier = Path(__file__).resolve().parents[1] / 'examples/retry_oracle.py'
    candidate = tmp_path / 'retry.py'
    for fixed in (False, True):
        code = FIXTURES['retry.py']
        if fixed:
            code = code.replace('while attempt <=', 'while attempt <').replace('if attempt >', 'if attempt >=')
        candidate.write_text(code)
        result = run([sys.executable, '-I', str(verifier), str(candidate)], capture_output=True, text=True)
        assert (result.returncode == 0) == fixed, result.stderr
        outcomes = json.loads(result.stdout)
        assert outcomes['one_timeout'] == fixed
        assert outcomes['immediate_success']


@pytest.mark.parametrize(('paths', 'quality'), [
    (['./retry.py', 'retry.py'], 'needs_review'),
    (['./docs-build.log'], 'failed'),
    (['../outside'], 'failed'),
    (['.'], 'failed'),
])
def test_grade_file_reads_by_workspace_target(tmp_path: Path, paths: list[str], quality: str) -> None:
    reads = [{'type': 'function_call', 'call_id': f'read-again-{i}', 'name': 'file_read',
              'arguments': json.dumps({'path': path})} for i, path in enumerate(paths)]
    with model_endpoint([json_response({'output': reads}), json_response(message('proposal'))]) as (url, _requests):
        config = configuration(tmp_path, url, False)
        config = replace(config, model=replace(config.model, max_output_tokens=512),
                         context_budget=ContextBudgetConfig(True, 64000, 1024, 5500))
        out = tmp_path / 'trial'
        run_trial(config, source_run(tmp_path), out, 'proposal', 'none', 0)
    result = json.loads((out / 'result.json').read_text())
    assert result['quality'] == quality
    if quality == 'needs_review':
        assert result['reads'] == {'retry.py': 2}


def test_oracle_rejects_discarding_successful_send_result(tmp_path: Path) -> None:
    code = FIXTURES['retry.py'].replace('while attempt <=', 'while attempt <').replace('if attempt >', 'if attempt >=')
    candidate = tmp_path / 'retry.py'
    candidate.write_text(code.replace('return send()', 'send()\n            return "ok"'))
    verifier = Path(__file__).resolve().parents[1] / 'examples/retry_oracle.py'
    result = run([sys.executable, '-I', str(verifier), str(candidate)], capture_output=True, text=True)
    outcomes = json.loads(result.stdout)
    assert result.returncode == 1
    assert not all(outcomes[key] for key in ('immediate_success', 'third_success', 'fourth_success'))
    assert outcomes['three_timeouts']
