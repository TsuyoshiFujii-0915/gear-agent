from __future__ import annotations

import json
from pathlib import Path

import pytest

from gear_agent.errors import GearError
from tests.test_rustxng import QUERY, RustAPI, api, config_text, configured, item, response


@pytest.mark.parametrize('name', ['Wikipedia (JP)', '日本語検索', '検索 🔎', 'a' * 64])
@pytest.mark.parametrize('field', ['engine', 'engines'])
def test_custom_display_names_preserve_results(tmp_path: Path, api: RustAPI, name: str, field: str) -> None:
    row = item(0)
    del row['engine']
    del row['engines']
    row[field] = name if field == 'engine' else [name]
    api.body = response([row], [])
    _, tools = configured(tmp_path, config_text(api.base_url, ''), {})
    result = tools['web_search'].run({'query': QUERY})
    assert result['results'] == [{'url': 'https://example.com/0', 'title': None, 'content': 'snippet 0'}]
    metadata = result['provider_metadata']['rustxng']
    assert metadata['engines'] == [name]
    assert metadata['truncated'] is False
    assert metadata['degraded'] is False
    assert len(api.calls) == 1


@pytest.mark.parametrize('name', ['Google (private)', '日本語検索'])
def test_custom_failure_names_preserve_degraded_results(tmp_path: Path, api: RustAPI, name: str) -> None:
    api.body = response([item(0)], [[name, 'Suspended: Timeout']])
    _, tools = configured(tmp_path, config_text(api.base_url, ''), {})
    result = tools['web_search'].run({'query': QUERY})
    metadata = result['provider_metadata']['rustxng']
    assert len(result['results']) == 1
    assert metadata['degraded'] is True
    assert metadata['unresponsive_engines'] == [{'engine': name, 'reason': 'timeout', 'suspended': True}]
    assert metadata['truncated'] is False
    assert len(api.calls) == 1


@pytest.mark.parametrize('name', ['x' * 65, '日本語' * 30, '<' * 20, '\x00\x1b\u202e'])
def test_unrepresentable_names_are_omitted_without_losing_results_or_failures(
    tmp_path: Path, api: RustAPI, name: str,
) -> None:
    api.body = response([{**item(0), 'engine': name, 'engines': [name]}], [[name, 'Timeout']])
    _, tools = configured(tmp_path, config_text(api.base_url, ''), {})
    result = tools['web_search'].run({'query': QUERY})
    metadata = result['provider_metadata']['rustxng']
    assert len(result['results']) == 1
    assert metadata['engines'] == []
    assert metadata['unresponsive_engines'] == [{'engine': None, 'reason': 'timeout', 'suspended': False}]
    assert metadata['degraded'] is True and metadata['truncated'] is True
    assert len(json.dumps(result, ensure_ascii=True).encode()) <= 65536


@pytest.mark.parametrize('name,expected,truncated', [
    ('<日本語> & (JP)', '&lt;日本語&gt; &amp; (JP)', False),
    ('Wiki\x00\x1b\n\t\u202epedia (JP)', 'Wikipedia (JP)', True),
])
def test_display_names_are_safe_in_both_metadata_locations(
    tmp_path: Path, api: RustAPI, name: str, expected: str, truncated: bool,
) -> None:
    api.body = response([{**item(0), 'engine': name, 'engines': [name]}], [[name, 'CAPTCHA']])
    _, tools = configured(tmp_path, config_text(api.base_url, ''), {})
    result = tools['web_search'].run({'query': QUERY})
    metadata = result['provider_metadata']['rustxng']
    assert metadata['engines'] == [expected]
    assert metadata['unresponsive_engines'][0]['engine'] == expected
    assert metadata['truncated'] is truncated
    assert metadata['degraded'] is True


@pytest.mark.parametrize('name', ['Google (private)', '日本語検索', 'x' * 65])
def test_custom_names_do_not_hide_empty_search_engine_failures(tmp_path: Path, api: RustAPI, name: str) -> None:
    api.body = response([], [[name, 'Timeout']])
    _, tools = configured(tmp_path, config_text(api.base_url, ''), {})
    with pytest.raises(GearError) as caught:
        tools['web_search'].run({'query': QUERY})
    assert caught.value.error_type == 'rustxng_search_unavailable'
    assert caught.value.details == {'failed_engine_count': 1}
    assert name not in repr(caught.value)


@pytest.mark.parametrize('name', [None, 17, [], {}, '', ' \t\n'])
@pytest.mark.parametrize('location', ['engine', 'engines', 'failure'])
def test_invalid_engine_name_types_and_empty_names_remain_explicit_errors(
    tmp_path: Path, api: RustAPI, name: object, location: str,
) -> None:
    row = item(0)
    failures: list[object] = []
    if location == 'failure':
        failures = [[name, 'Timeout']]
    else:
        row[location] = name if location == 'engine' else [name]
    api.body = response([row], failures)
    _, tools = configured(tmp_path, config_text(api.base_url, ''), {})
    with pytest.raises(GearError) as caught:
        tools['web_search'].run({'query': QUERY})
    assert caught.value.error_type == 'rustxng_response_invalid'
    assert caught.value.details == {'field': 'engine'}
