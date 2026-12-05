import json
from pathlib import Path
from unittest.mock import patch

import pytest

from examples.compaction_comparison import FIXTURES, TURNS
from examples.continuation_matrix import generate_source
from examples.retry_continuation import run_trial
from gear_agent.agent.jev import JevAnswers, JevClient
from gear_agent.config import load_config
from dataclasses import replace
from tests.test_headless import message, model_endpoint, json_response
from tests.test_maya_evaluation import read_files


def test_fixed_scores_require_identical_scoring_input(tmp_path: Path) -> None:
    config = load_config(Path('examples/maya/evaluation.toml'), {'MAYA_API_KEY': 'mock', 'TYPESAFE_API_KEY': 'mock'})
    replies = [read_files(sorted(FIXTURES.keys() - {'retry-ticket.md'})), json_response(message('first')),
               read_files(['retry-ticket.md']), json_response(message('second'))]
    replies.extend([json_response(message('proposal'))] * 2)
    with model_endpoint(replies) as (url, requests):
        config = replace(config, model=replace(config.model, url=url, stream=False),
                         context_budget=replace(config.context_budget, max_input_tokens=5600))
        source = tmp_path / 'source'
        source.mkdir()
        generate_source(config, source)

        def scores(state: str, questions: dict[str, str]) -> JevAnswers:
            return JevAnswers(dict.fromkeys(questions, 0.0), {'input_tokens': 42, 'output_tokens': 1})

        with patch.object(JevClient, 'evaluate', side_effect=scores) as api:
            run_trial(config, source, tmp_path / 'live', 'proposal', 'jev', 1)
            saved = tmp_path / 'live/jev-requests.json'
            run_trial(config, source, tmp_path / 'fixed', 'proposal', 'jev', 0, recorded_scores=saved)
            assert api.call_count == 1
            rows = json.loads(saved.read_text())
            rows[0]['state'] += 'mismatch'
            saved.write_text(json.dumps(rows))
            run_trial(config, source, tmp_path / 'mismatch', 'proposal', 'jev', 0, recorded_scores=saved)
    assert len(requests) == len(replies)
    fixed = json.loads((tmp_path / 'fixed/metrics.json').read_text())
    assert fixed['context']['strategies'][0]['jev_usage'] == [{}]
    assert json.loads((tmp_path / 'fixed/result.json').read_text())['route'] == 'jev'
    assert json.loads((tmp_path / 'mismatch/result.json').read_text())['error']['type'] == 'jev_recording_mismatch'
