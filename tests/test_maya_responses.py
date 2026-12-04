"""Exercise the pinned Maya wire contract through Gear's production runtime."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from gear_agent.agent.events import SilentAgentLoopEventSink
from gear_agent.agent.history import COMPACTION_SUMMARY_PREFIX
from gear_agent.config import AppConfig, ReasoningReplayMode, load_config
from gear_agent.errors import GearError
from gear_agent.runtime import AgentRuntime, build_agent_runtime
from gear_agent.tui import performance_values
from tests.test_generation_config import wire_response
from tests.test_headless import json_response, model_endpoint, tool_call
from tests.test_model_check import Endpoint, endpoint
from tests.test_request_telemetry import configuration, records

FIXTURES = Path(__file__).parent / 'fixtures/maya'
EXAMPLE = FIXTURES.parents[2] / 'examples/maya/local.toml'
ANSWER = '確認しました。'


def terminal(name: str) -> dict[str, Any]:
    data = (FIXTURES / f'{name}.sse').read_text().splitlines()
    return json.loads(next(line[6:] for line in reversed(data) if line.startswith('data: ')))['response']


def reply(name: str, stream: bool) -> tuple[int, str, bytes]:
    if stream:
        return 200, 'text/event-stream', (FIXTURES / f'{name}.sse').read_bytes()
    body = json.loads((FIXTURES / 'answer.json').read_text()) if name == 'answer' else terminal(name)
    return (500 if body['status'] == 'failed' else 200), 'application/json', json.dumps(body).encode()


def runtime(config: AppConfig) -> AgentRuntime:
    return build_agent_runtime(config, config.runtime, SilentAgentLoopEventSink())


@pytest.mark.parametrize('stream', [False, True], ids=['json', 'sse'])
@pytest.mark.parametrize('mode', list(ReasoningReplayMode))
def test_tool_continuation_resume_and_summary(tmp_path: Path, stream: bool, mode: ReasoningReplayMode) -> None:
    pair = 'pair-opaque' if mode is ReasoningReplayMode.ENCRYPTED else 'pair'
    names = ['single', pair, 'answer', 'answer', 'summary', 'answer']
    with model_endpoint([reply(name, stream) for name in names]) as (url, requests):
        config = configuration(tmp_path, url, stream)
        config = replace(config, model=replace(config.model, reasoning_replay=mode,
                                               reasoning_effort='medium', max_output_tokens=512))
        agent = runtime(config)
        assert agent.loop.run_turn('s', '調べて', 3, 4, 2).final_text == ANSWER
        assert (tmp_path / 'result.txt').read_text() == '完了'
        resumed = runtime(config)
        assert resumed.loop.run_turn('s', '続き', 1, 4, 2).final_text == ANSWER
        assert resumed.compaction.compact('s', resumed.store, 4, 2) == '要約'
        assert runtime(config).loop.run_turn('s', '次へ', 1, 4, 2).final_text == ANSWER

    assert len(requests) == len(names)
    for request in requests:
        assert request['reasoning'] == {'effort': 'medium'}
        assert request['max_output_tokens'] == 512
        assert request.get('include', []) == (['reasoning.encrypted_content'] if mode is ReasoningReplayMode.ENCRYPTED else [])
        assert not {'store', 'background', 'previous_response_id'} & request.keys()
    user = {'role': 'user', 'content': '調べて'}
    assert requests[0]['input'] == [user]
    assert all(tool['strict'] for tool in requests[0]['tools'])
    first_call, = terminal('single')['output']
    reasoning, read, write = terminal(pair)['output']
    assert requests[1]['input'][:2] == [user, first_call]
    first_result = requests[1]['input'][2]
    assert first_result['call_id'] == first_call['call_id']
    history = requests[2]['input']
    assert history[:-2] == [user, first_call, first_result, reasoning, read, write]
    read_result, write_result = history[-2:]
    assert [(item['type'], item['call_id']) for item in (first_result, read_result, write_result)] == [
        ('function_call_output', call['call_id']) for call in (first_call, read, write)]
    assert json.loads(read_result['output'])['error']['type'] == 'file_missing'
    assert json.loads(write_result['output'])['bytes_written'] == len('完了'.encode())
    assert requests[3]['input'] == [*history, *terminal('answer')['output'], {'role': 'user', 'content': '続き'}]
    assert 'tools' not in requests[4] and isinstance(requests[4]['input'], str)
    assert reasoning['content'][0]['text'] in requests[4]['input']
    assert 'maya-r1:' not in requests[4]['input']
    assert requests[5]['input'] == [
        {'role': 'user', 'content': COMPACTION_SUMMARY_PREFIX + '\n\n要約'}, {'role': 'user', 'content': '次へ'}]
    row = records(tmp_path)[2]
    assert performance_values(row) == ('Unavailable', 'Unavailable', '37.5% (3 tok)')
    assert row['statistics']['cache_write_tokens']['value'] == 0
    assert row['statistics']['cache_write_tokens']['origin'] == 'server_reported'


@pytest.mark.parametrize(('name', 'error'), [
    ('invalid-schema', 'response_failed'), ('undeclared', 'response_failed'),
    ('unfinished-call', 'response_failed'), ('length', 'response_incomplete'), ('cut', 'response_stream_terminated'),
])
@pytest.mark.parametrize('purpose', ['agent', 'summary'])
def test_unsuccessful_stream_never_commits(tmp_path: Path, name: str, error: str, purpose: str) -> None:
    if name == 'cut':
        data = (FIXTURES / 'pair.sse').read_bytes().split(b'event: response.completed\n')[0]
        failure = 200, 'text/event-stream', data
    else:
        failure = reply(name, True)
    replies = [reply('single', True), failure] if purpose == 'agent' else [failure]
    with model_endpoint(replies) as (url, requests):
        agent = runtime(configuration(tmp_path, url, True))
        agent.store.append('s', 'user_input', {'text': '以前'})
        with pytest.raises(GearError) as caught:
            if purpose == 'agent':
                agent.loop.run_turn('s', '実行', 3, 4, 2)
            else:
                agent.compaction.compact('s', agent.store, 4, 2)
    assert caught.value.error_type == error
    assert len(requests) == len(replies)
    events = agent.store.load('s')
    assert not {'assistant_message', 'compaction_summary'} & {e['kind'] for e in events}
    assert [e['payload']['call_id'] for e in events if e['kind'] == 'tool_call'] == (
        ['first'] if purpose == 'agent' else [])
    assert len([e for e in events if e['kind'] == 'model_response']) == (1 if purpose == 'agent' else 0)
    if purpose == 'agent':
        assert (tmp_path / 'result.txt').read_text() == '先行'
    else:
        assert not (tmp_path / 'result.txt').exists()


@pytest.mark.parametrize('case', ['missing', 'empty', 'duplicate', 'previous', 'truncated'])
def test_malformed_call_batch_cannot_dispatch(tmp_path: Path, case: str) -> None:
    prior = tool_call('file_write', {'path': 'completed.txt', 'content': 'accepted'})
    body = tool_call('file_write', {'path': 'late.txt', 'content': 'unexpected'})
    first = body['output'][0]
    first['call_id'] = 'new'
    second = deepcopy(first)
    second['call_id'] = 'other'
    if case == 'missing':
        del second['call_id']
    elif case == 'empty':
        second['call_id'] = ''
    elif case == 'duplicate':
        second['call_id'] = first['call_id']
    elif case == 'previous':
        second['call_id'] = prior['output'][0]['call_id']
    else:
        second['arguments'] = '{"path":'
    body['output'].append(second)
    with model_endpoint([json_response(prior), json_response(body)]) as (url, requests):
        agent = runtime(configuration(tmp_path, url, False))
        with pytest.raises(GearError) as caught:
            agent.loop.run_turn('s', 'go', 3, 4)
    assert caught.value.error_type == 'response_shape_invalid'
    assert (tmp_path / 'completed.txt').read_text() == 'accepted'
    assert not (tmp_path / 'late.txt').exists()
    assert len(requests) == 2


@pytest.mark.parametrize('stream', [False, True], ids=['json', 'sse'])
def test_duplicate_call_ids_preserve_terminal_statistics(tmp_path: Path, stream: bool) -> None:
    body = terminal('pair')
    _, read, write = body['output']
    write['call_id'] = read['call_id']
    with model_endpoint([wire_response(body, stream)]) as (url, requests):
        agent = runtime(configuration(tmp_path, url, stream))
        with pytest.raises(GearError) as caught:
            agent.loop.run_turn('s', 'go', 2, 4, 2)

    assert caught.value.error_type == 'response_shape_invalid'
    assert len(requests) == 1
    assert [event['kind'] for event in agent.store.load('s')] == ['user_input']
    assert not (tmp_path / 'result.txt').exists()
    row, = records(tmp_path)
    assert row['statistics_reason'] is None
    statistics = row['statistics']
    assert [statistics[key]['value'] for key in ('input_tokens', 'output_tokens', 'total_tokens')] == [8, 2, 10]
    assert statistics['cached_tokens']['value'] == 3
    assert statistics['cache_hit_ratio']['value'] == 3 / 8
    assert row['status'] == 'invalid_response'
    assert row['error']['type'] == 'response_shape_invalid'
    assert row['usage'] is None


@pytest.mark.parametrize('status', [200, 400, 401, 403, 503])
@pytest.mark.parametrize('key', [None, 'fixture-token'])
def test_full_url_auth_and_no_implicit_retry(endpoint: Endpoint, tmp_path: Path, status: int, key: str | None) -> None:
    path = '/private-tunnel/v1/responses'
    endpoint.routes[path] = reply('answer', False) if status == 200 else (status, 'application/json', b'{"error":"fixture"}')
    config = configuration(tmp_path, endpoint.base + '/v1/responses', False)
    config = replace(config, model=replace(config.model, api_key=key, max_output_tokens=512))
    agent = runtime(config)
    prompt = '容量確認' * 1200
    if status == 200:
        assert agent.loop.run_turn('s', prompt, 1, 3).final_text == ANSWER
    else:
        with pytest.raises(GearError) as caught:
            agent.loop.run_turn('s', prompt, 2, 3)
        assert caught.value.details['status'] == status
    (method, route, header, raw), = endpoint.requests
    assert (method, route, header) == ('POST', path, None if key is None else 'Bearer fixture-token')
    request = json.loads(raw)
    assert request['max_output_tokens'] == 512 and 'reasoning' not in request
    assert request['input'] == [{'role': 'user', 'content': prompt}]


def test_example_loads_with_explicit_replay_and_reserve() -> None:
    config = load_config(EXAMPLE, {'MAYA_API_KEY': 'fixture-key'})
    assert config.model.url.endswith('/v1/responses')
    assert config.model.stream and config.model.reasoning_replay is ReasoningReplayMode.NONE
    assert config.context_budget.reserved_tokens >= config.model.max_output_tokens



def test_all_configured_tool_definitions_match_upstream_accepted_schemas(tmp_path: Path) -> None:
    from tests.maya_schemas import schema_sets

    supported = json.loads((FIXTURES / 'tools.json').read_text())
    groups = schema_sets(tmp_path)
    assert {tool['name'] for group in groups for tool in group} == {
        'file_read', 'file_write', 'apply_patch', 'shell', 'glob', 'grep', 'web_search', 'web_fetch'}
    for group in groups:
        for tool in group:
            assert tool['strict'] is True
            assert tool in supported


@pytest.mark.parametrize('change', ['same', 'endpoint', 'model'])
def test_selective_checkpoint_replays_only_retained_scoped_items(tmp_path: Path, change: str) -> None:
    from tests.test_jev_compaction import JevAPI, POLICY, strategy

    (tmp_path / 'missing.txt').write_text('historical input')
    with model_endpoint([reply('pair-opaque', True), reply('answer', True),
                         reply('answer', True), reply('answer', True)]) as (url, requests):
        config = configuration(tmp_path, url, True)
        config = replace(config, model=replace(config.model, reasoning_replay=ReasoningReplayMode.ENCRYPTED))
        agent = runtime(config)
        assert agent.loop.run_turn('s', 'original', 2, 4, 2).final_text == ANSWER
        assert agent.loop.run_turn('s', 'recent', 1, 4, 2).final_text == ANSWER
        api = JevAPI({'read': (0.0, 0.0)})
        candidate = strategy(api, replace(POLICY, preserve_recent_turns=0)).compact(agent.store.load('s'), 4, 2)
        agent.store.append('s', candidate.kind, candidate.payload)
        if change == 'endpoint':
            config = replace(config, model=replace(config.model, url=url.replace('/v1/', '/proxy/v1/')))
        elif change == 'model':
            config = replace(config, model=replace(config.model, model='another-model'))
        assert runtime(config).loop.run_turn('s', 'latest', 1, 4, 2).final_text == ANSWER
    reasoning, read, write = terminal('pair-opaque')['output']
    if change != 'same':
        del reasoning['encrypted_content']
    latest = requests[-1]['input']
    assert [i for i in latest if i.get('type') == 'reasoning'] == [reasoning]
    assert [i for i in latest if i.get('type') == 'function_call'] == [write]
    assert [i['call_id'] for i in latest if i.get('type') == 'function_call_output'] == [write['call_id']]
    assert latest.count({'role': 'user', 'content': 'latest'}) == 1


@pytest.mark.parametrize('case', ['duplicate-call', 'orphan-result', 'duplicate-result', 'missing-result', 'empty-id'])
def test_invalid_jsonl_call_history_fails_before_http(tmp_path: Path, case: str) -> None:
    call = tool_call('file_read', {'path': 'old.txt'})
    result = {'call_id': 'call-1', 'name': 'file_read', 'result': {'path': 'old.txt', 'content': 'old'}}
    with model_endpoint([]) as (url, requests):
        agent = runtime(configuration(tmp_path, url, False))
        agent.store.append('s', 'user_input', {'text': 'old'})
        if case == 'empty-id':
            call['output'][0]['call_id'] = result['call_id'] = ''
        if case != 'orphan-result':
            agent.store.append('s', 'model_response', call)
        if case == 'duplicate-call':
            agent.store.append('s', 'model_response', call)
        if case != 'missing-result':
            agent.store.append('s', 'tool_result', result)
        if case == 'duplicate-result':
            agent.store.append('s', 'tool_result', result)
        with pytest.raises(GearError) as caught:
            runtime(agent.config).loop.run_turn('s', 'continue', 1, 3)
    assert caught.value.error_type == 'history_shape_invalid'
    assert requests == []
