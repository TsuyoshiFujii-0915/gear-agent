"""Grade one synthetic retry.py inside the evaluator container."""

from collections.abc import Callable
from inspect import Parameter, signature
import json
from pathlib import Path
import runpy
import sys
from typing import get_type_hints
from unittest.mock import patch


def grade(candidate: Path) -> dict[str, bool]:
    """Exercise the retry contract with deterministic send and sleep observations."""
    retry = runpy.run_path(str(candidate))['send_with_retry']
    params = signature(retry).parameters
    results = {'public_api': list(params) == ['send', 'max_attempts']
               and all(p.kind == Parameter.POSITIONAL_OR_KEYWORD and p.default is Parameter.empty
                       for p in params.values())
               and get_type_hints(retry) == {'send': Callable[[], str], 'max_attempts': int, 'return': str}}
    timeout = TimeoutError('synthetic timeout')
    other = OSError('synthetic non-timeout')
    cases = [
        ('immediate_success', 3, ['first-response'], []),
        ('one_timeout', 1, [timeout], []),
        ('third_success', 3, [timeout, timeout, 'third-response'], [0.25, 0.5]),
        ('three_timeouts', 3, [timeout] * 3, [0.25, 0.5]),
        ('fourth_success', 4, [timeout] * 3 + ['fourth-response'], [0.25, 0.5, 1.0]),
        ('other_exception', 3, [other], []),
        ('invalid_zero', 0, [], []),
        ('invalid_negative', -1, [], []),
    ]
    for label, limit, responses, expected_delays in cases:
        calls = 0
        delays: list[float] = []

        def send() -> str:
            nonlocal calls
            calls += 1
            value = responses[calls - 1]
            if isinstance(value, BaseException):
                raise value
            return value

        with patch.dict(retry.__globals__, {'sleep': delays.append}), patch('time.sleep', delays.append):
            try:
                returned = retry(send, limit)
                ok = bool(responses) and isinstance(responses[-1], str) and returned == responses[-1]
            except Exception as exc:
                ok = (limit < 1 and type(exc) is ValueError) or (bool(responses) and exc is responses[-1])
        results[label] = bool(ok and calls == len(responses) and delays == expected_delays)
    return results


if __name__ == '__main__':
    outcomes = grade(Path(sys.argv[1]))
    print(json.dumps(outcomes))
    raise SystemExit(0 if all(outcomes.values()) else 1)
