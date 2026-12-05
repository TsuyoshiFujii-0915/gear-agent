"""Generate synthetic wire fixtures using the pinned Maya protocol implementation."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import count
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch
from uuid import NAMESPACE_URL, UUID, uuid5

from serve import responses
from serve.frontend import Event, ToolCall

from gear_agent.tools.filesystem import FileReadTool, FileWriteTool
from tests.maya_schemas import schema_sets

HERE = Path(__file__).resolve().parent
COMMIT = '22fc101f2c109b7e7174c975ff3c2d8e9ce0a867'


def write_json(filename: str, value: object) -> None:
    (HERE / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def engine(events: list[Event], finish: str) -> Iterator[tuple[str, object]]:
    for event in events:
        yield 'event', event
        # The engine may ping after private generation but before validation.
        if event is events[0]:
            yield 'ping', None
    yield 'done', {'finish': finish, 'prompt_tokens': 8, 'completion_tokens': 2, 'reused': 3,
                   'reasoning_tokens': 1, 'timings': {'predicted_per_second': 100}}


def write_case(name: str, req: dict[str, Any], events: list[Event], finish: str) -> dict[str, Any]:
    validation = responses.normalize_request(req)['_response_validation']
    # Stabilize only the non-deterministic IDs and timestamps.
    ids = count(1)

    def fixture_uuid() -> UUID:
        return uuid5(NAMESPACE_URL, f'maya-fixture/{name}/{next(ids)}')

    with patch('uuid.uuid4', fixture_uuid), patch('time.time', return_value=1700000000):
        stream = responses.response_events('fixture-model', req, engine(events, finish),
                                           response_id='resp_' + name, validation=validation)
        blocks = []
        for item in stream:
            if item is None:
                blocks.append(': keep-alive\n\n')
            else:
                event, data = item
                blocks.append(f'event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n')
        (HERE / f'{name}.sse').write_bytes(''.join(blocks).encode())
        # Collect the independent JSON path with exactly the same item identities.
        ids = count(1)
        return responses.response_collect(responses.response_events(
            'fixture-model', {**req, 'stream': False}, engine(events, finish),
            response_id='resp_' + name, validation=validation))


def generate(workspace: Path) -> None:
    supported: list[dict[str, object]] = []
    for schemas in schema_sets(workspace):
        normalized = responses.normalize_request({'input': 'schema check', 'tools': schemas})
        assert normalized['_response_validation'].buffered
        for schema in schemas:
            if schema not in supported:
                supported.append(schema)
    write_json('tools.json', supported)

    req = {'model': 'fixture-model', 'input': [{'role': 'user', 'content': '調べて'}],
           'stream': True, 'tools': [FileReadTool(workspace).schema(), FileWriteTool(workspace).schema()],
           'tool_choice': 'auto', 'reasoning': {'effort': 'medium'}, 'max_output_tokens': 512}
    first = ToolCall('file_write', {'path': 'result.txt', 'content': '先行'}, id='first')
    read = ToolCall('file_read', {'path': 'missing.txt'}, id='read')
    write = ToolCall('file_write', {'path': 'result.txt', 'content': '完了'}, id='write')
    write_case('single', req, [Event('tool_call', call=first)], 'stop')
    pair = [Event('reasoning', 'ファイルを確認。'), Event('tool_call', call=read),
            Event('tool_start', call=write), Event('tool_args', '{"path":"result.txt",', call=write),
            Event('tool_args', '"content":"完了"}', call=write), Event('tool_call', call=write)]
    result = write_case('pair', req, pair, 'stop')
    write_case('pair-opaque', {**req, 'include': ['reasoning.encrypted_content']}, pair, 'stop')
    continued = [*req['input'], *result['output'],
                 {'type': 'function_call_output', 'call_id': 'read', 'output': '{"error":"file_missing"}'},
                 {'type': 'function_call_output', 'call_id': 'write', 'output': '{"bytes_written":6}'}]
    answer = write_case('answer', {**req, 'input': continued},
                        [Event('content', '確認'), Event('content', 'しました。')], 'stop')
    write_json('answer.json', answer)
    write_case('summary', {'input': 'Summarize the preceding turns.', 'stream': True},
               [Event('content', '要約')], 'stop')
    invalid = ToolCall('file_write', {'path': 'result.txt'}, id='bad')
    unknown = ToolCall('not_declared', {}, id='bad')
    for name, tail in [('invalid-schema', Event('tool_call', call=invalid)),
                       ('undeclared', Event('tool_call', call=unknown)),
                       ('unfinished-call', Event('tool_call', call=write, complete=False))]:
        failed = write_case(name, req, [Event('tool_call', call=first), tail], 'stop')
        assert failed['status'] == 'failed'
    limited = write_case('length', req, [Event('tool_call', call=write, complete=False)], 'length')
    assert limited['status'] == 'incomplete'


if __name__ == '__main__':
    checkout = Path(responses.__file__).resolve().parents[1]
    revision = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != COMMIT:
        raise ValueError(f'Expected Maya {COMMIT} at {checkout}, found {revision}')
    with TemporaryDirectory() as temporary:
        generate(Path(temporary))

