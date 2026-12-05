"""Check the documented Maya experiment entry points with local HTTP responses."""

from dataclasses import replace
import json
import os
from pathlib import Path

import pytest

from examples.compaction_comparison import CURRENT, FIXTURES, TURNS
from examples.continuation_matrix import generate_source
from examples.retry_continuation import run_trial
from gear_agent.config import load_config
from tests.test_headless import json_response, message, model_endpoint, tool_call


def read_files(names: list[str]) -> tuple[int, str, bytes]:
    return json_response({'output': [{'type': 'function_call', 'call_id': name, 'name': 'file_read',
                                      'arguments': json.dumps({'path': name})} for name in names]})


@pytest.mark.skipif(os.environ.get('GEAR_TEST_RETRY_DOCKER') != '1', reason='requires local evaluator image')
@pytest.mark.parametrize('write_path', ['retry.py', './retry.py'])
def test_maya_edit_is_graded_outside_workspace(tmp_path: Path, write_path: str) -> None:
    sample = Path(__file__).resolve().parents[1] / 'examples/maya/evaluation.toml'
    config = load_config(sample, {'MAYA_API_KEY': 'private', 'TYPESAFE_API_KEY': 'private'})
    fixed = FIXTURES['retry.py'].replace('while attempt <=', 'while attempt <').replace('if attempt >', 'if attempt >=')
    edit = tool_call('file_write', {'path': write_path, 'content': fixed})
    smoke = tool_call('test_retry', {})
    smoke['output'][0]['call_id'] = 'smoke'
    replies = [read_files(sorted(FIXTURES.keys() - {'retry-ticket.md'})), json_response(message('investigated')),
               read_files(['retry-ticket.md']), json_response(message('confirmed')),
               json_response(edit), json_response(smoke), json_response(message('fixed and tested'))]
    with model_endpoint(replies) as (url, requests):
        config = replace(config, model=replace(config.model, url=url, stream=False))
        source = tmp_path / 'source'
        source.mkdir()
        generate_source(config, source)
        run_trial(config, source, tmp_path / 'trial', 'edit', 'none', 0)
    assert requests[0]['input'] == [{'role': 'user', 'content': TURNS[0]}]
    assert len(requests) == len(replies)
    assert all(CURRENT not in str(item) for item in requests[4]['input'])
    assert requests[4]['input'][-1]['content'].count('You may now edit retry.py') == 1
    assert (source / 'workspace/retry.py').read_text() == FIXTURES['retry.py']
    result = json.loads((tmp_path / 'trial/result.json').read_text())
    assert result['quality'] == 'passed' and result['changed_files'] == ['retry.py']
    assert all(json.loads((tmp_path / 'trial/oracle.json').read_text()).values())
