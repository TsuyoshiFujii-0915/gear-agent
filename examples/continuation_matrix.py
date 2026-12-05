"""Run bounded retry-task experiments against an explicitly selected Responses model."""

import argparse
from dataclasses import replace
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
from time import monotonic
from typing import Any, Callable

from examples.compaction_comparison import CURRENT, FIXTURES, TURNS, copy_source_run, write_json
from examples.retry_continuation import (
    CONDITIONS, ROOT, TrialCollector, measure_source, run_trial, validate_workspace, workspace_file_name,
)
from gear_agent.compaction_config import SUMMARY_COMPACTION
from gear_agent.config import AppConfig, ToolConfig, load_config
from gear_agent.runtime import build_agent_runtime


def generate_source(config: AppConfig, output: Path) -> None:
    """Generate the two real read-only turns, preserving each completed turn on disk."""
    if not config.context_budget.auto_compaction or config.model.max_output_tokens is None:
        raise ValueError('Source generation requires loaded capacity, reserve and output cap.')
    workspace = output / 'workspace'
    workspace.mkdir()
    for name, content in FIXTURES.items():
        (workspace / name).write_text(content)
    write_json(output / 'scenario.json', {'turns': TURNS, 'current': CURRENT})
    runtime = replace(config.runtime, workdir=workspace, session_dir=output / 'sessions')
    config = replace(config, runtime=runtime, tool=ToolConfig(False, True, False, False, False, False, False, False),
                     context_budget=replace(config.context_budget, max_input_tokens=None), compaction=SUMMARY_COMPACTION)
    for prompt in TURNS:
        collector = TrialCollector('none')
        agent = build_agent_runtime(config, runtime, collector, collector)
        agent.loop.run_turn('source', prompt, runtime.max_iterations, runtime.model_timeout_seconds,
                            runtime.model_stream_idle_timeout_seconds)
    events = agent.store.load('source')
    reads = [e['payload'] for e in events if e['kind'] == 'tool_result']
    if any(e['name'] != 'file_read' or 'error' in e['result'] for e in reads):
        raise ValueError('Source generation contained an unsuccessful or unexpected tool call.')
    if {workspace_file_name(workspace, e['result'], e['name']) for e in reads} != FIXTURES.keys():
        raise ValueError('Source generation did not read every required retry fixture.')
    agent.store.append('source', 'user_input', {'text': CURRENT})


def bounded(target: Callable[..., None], arguments: tuple[object, ...], seconds: int) -> str:
    """Run a trial in a separate process so SSE keep-alives cannot extend its wall deadline."""
    worker = get_context('spawn').Process(target=target, args=arguments)
    worker.start()
    try:
        worker.join(seconds)
        if worker.is_alive():
            return 'deadline_exceeded'
        return 'finished' if worker.exitcode == 0 else 'worker_error'
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join()
        worker.close()


def save_ledger(path: Path, rows: list[dict[str, Any]]) -> None:
    """Publish the new trial ledger atomically, including remaining planned trials."""
    temporary = path.with_suffix('.tmp')
    write_json(temporary, rows)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    inspect = modes.add_parser('measure', help='Estimate agent and summary inputs locally, without inference.')
    inspect.add_argument('--config', required=True, type=Path)
    inspect.add_argument('--source-run', required=True, type=Path)
    inspect.add_argument('--scenario', choices=('proposal', 'edit'), required=True)
    source = modes.add_parser('source', help='Generate the #27 source on the selected model.')
    compare = modes.add_parser('compare', help='Finish independent copies of the retry task.')
    for sub in (source, compare):
        sub.add_argument('--config', required=True, type=Path)
        sub.add_argument('--output', required=True, type=Path)
        sub.add_argument('--deadline-seconds', required=True, type=int, help='Hard wall deadline per worker.')
        sub.add_argument('--allow-model', action='store_true', required=True)
    compare.add_argument('--source-run', required=True, type=Path)
    compare.add_argument('--scenario', choices=('proposal', 'edit'), required=True)
    compare.add_argument('--conditions', choices=CONDITIONS, nargs='+', required=True)
    compare.add_argument('--repetitions', type=int, required=True)
    compare.add_argument('--recorded-scores', type=Path, help='Reuse previously measured Jev batches, with no SDK calls.')
    compare.add_argument('--allow-jev', action='store_true')
    compare.add_argument('--max-jev-requests', type=int, required=True, help='SDK call limit per Jev trial.')
    args = parser.parse_args()
    if args.mode == 'measure':
        config = load_config(args.config.resolve(), os.environ)
        print(json.dumps(measure_source(config, args.source_run.resolve(), args.scenario), indent=2))
        return
    if args.deadline_seconds < 1:
        parser.error('deadline-seconds must be positive')
    if args.mode == 'compare':
        uses_jev = any(c.startswith('jev') for c in args.conditions)
        if args.recorded_scores is not None:
            if args.conditions != ['jev'] or args.max_jev_requests != 0 or args.allow_jev:
                parser.error('Recorded scores require --conditions jev --max-jev-requests 0 without --allow-jev.')
            uses_jev = False
        if (uses_jev and not args.allow_jev) or (uses_jev and args.max_jev_requests < 1):
            parser.error('Jev conditions require --allow-jev and a positive --max-jev-requests')
        if args.repetitions < 1 or args.max_jev_requests < 0 or len(set(args.conditions)) != len(args.conditions):
            parser.error('Specify positive repetitions, a nonnegative allowance, and unique conditions.')
    config = load_config(args.config.resolve(), os.environ)
    if not config.context_budget.auto_compaction or config.model.max_output_tokens is None:
        parser.error('Enable the loaded context budget and set an output token cap.')
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'test_outputs'):
        parser.error('Choose a new private output under test_outputs/ in this checkout.')
    if args.mode == 'compare' and output.is_relative_to(args.source_run.resolve()):
        parser.error('Keep trial outputs outside the immutable source run.')
    subprocess.run(['git', 'check-ignore', '-q', str(output)], cwd=ROOT, check=True)
    os.umask(0o077)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'plan.json', {
        'mode': args.mode, 'gear_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'gear_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT)),
        'deadline_seconds_per_trial': args.deadline_seconds,
        'max_iterations_per_turn': config.runtime.max_iterations,
        'max_output_tokens_per_request': config.model.max_output_tokens,
        'jev_requests_per_trial': args.max_jev_requests if args.mode == 'compare' else 0,
        'scoring': ('fixed_scores' if args.recorded_scores else 'end_to_end') if args.mode == 'compare' else None,
    })
    if args.mode == 'source':
        status = bounded(generate_source, (config, output), args.deadline_seconds)
        write_json(output / 'status.json', {'status': status})
        raise SystemExit(int(status != 'finished'))
    snapshot = output / 'source'
    snapshot.mkdir()
    validate_workspace(args.source_run / 'workspace')
    copy_source_run(args.source_run.resolve(), snapshot)
    rows: list[dict[str, Any]] = []
    for rep in range(args.repetitions):
        offset = rep % len(args.conditions)
        for condition in args.conditions[offset:] + args.conditions[:offset]:
            rows.append({'trial': f'trial-{len(rows) + 1:02d}', 'repetition': rep + 1, 'condition': condition,
                         'scenario': args.scenario, 'execution': 'planned'})
    ledger = output / 'trials.json'
    save_ledger(ledger, rows)
    for row in rows:
        directory = output / row['trial']
        row['execution'] = 'running'
        save_ledger(ledger, rows)
        started = monotonic()
        status = bounded(run_trial, (config, snapshot, directory, args.scenario,
                                     row['condition'], args.max_jev_requests, args.recorded_scores), args.deadline_seconds)
        row['wall_seconds'] = monotonic() - started
        if status == 'finished':
            row.update(json.loads((directory / 'result.json').read_text()))
        else:
            row.update(execution='incomplete', reason=status)
        save_ledger(ledger, rows)
        if status == 'deadline_exceeded':
            # The server may still be working. Keep the remaining trials visibly unstarted.
            break
    raise SystemExit(int(any(row['execution'] != 'completed' or row['quality'] == 'failed' for row in rows)))


if __name__ == '__main__':
    main()
