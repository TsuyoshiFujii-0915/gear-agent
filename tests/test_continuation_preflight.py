from dataclasses import replace
from pathlib import Path

from examples.compaction_comparison import FIXTURES
from examples.continuation_matrix import generate_source
from examples.retry_continuation import measure_source
from gear_agent.config import load_config
from tests.test_headless import json_response, message, model_endpoint
from tests.test_maya_evaluation import read_files


def test_reports_physical_and_trigger_limits_without_inference(tmp_path: Path) -> None:
    config = load_config(Path('examples/maya/evaluation.toml'), {'MAYA_API_KEY': 'mock', 'TYPESAFE_API_KEY': 'mock'})
    replies = [read_files(sorted(FIXTURES.keys() - {'retry-ticket.md'})), json_response(message('first')),
               read_files(['retry-ticket.md']), json_response(message('second'))]
    with model_endpoint(replies) as (url, requests):
        config = replace(config, model=replace(config.model, url=url, stream=False),
                         context_budget=replace(config.context_budget, max_input_tokens=3000))
        source = tmp_path / 'source'
        source.mkdir()
        generate_source(config, source)
        original = (source / 'sessions/source.jsonl').read_bytes()
        proposal = measure_source(config, source, 'proposal')
        edit = measure_source(config, source, 'edit')
    assert len(requests) == 4
    assert (source / 'sessions/source.jsonl').read_bytes() == original
    assert 3000 < proposal['agent_tokens'] < edit['agent_tokens'] < proposal['physical_input_limit']
    assert proposal['summary_tokens'] > proposal['agent_tokens']
    assert proposal['source_sha256'] == edit['source_sha256']
    assert proposal['prompt_sha256'] != edit['prompt_sha256']
