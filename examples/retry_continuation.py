"""Continue one private copy of the #27 retry task through the production agent loop."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
from typing import Any

from examples.compaction_comparison import CURRENT, FIXTURES, TURNS, RecordingJev, copy_source_run, write_json
from gear_agent.agent.compaction import CompactionService
from gear_agent.agent.events import AgentLoopEvent, ContextBudgetEvaluated
from gear_agent.agent.history import validate_tool_pairs
from gear_agent.agent.jev import JevAnswers, JevClient, JevEvaluator
from gear_agent.agent.loop import AGENT_INSTRUCTIONS, AgentLoop
from gear_agent.artifact_privacy import ArtifactPrivacy
from gear_agent.compaction_config import CompactionConfig, SUMMARY_COMPACTION
from gear_agent.config import AppConfig, DEFAULT_DOCKER_IMAGE
from gear_agent.context_budget import ByteTokenEstimator, ContextBudgetManager, ContextRequest, context_budget_error
from gear_agent.errors import GearError
from gear_agent.model.adapter import ModelAdapter
from gear_agent.model.factory import build_model_adapter
from gear_agent.model.replay import endpoint_identity
from gear_agent.observation import error_identity
from gear_agent.repository import RepositoryContext
from gear_agent.request_log import SessionRequestLog
from gear_agent.run_collector import EvalRunCollector
from gear_agent.store.jsonl import JsonlContextStore
from gear_agent.tools.base import Tool
from gear_agent.tools.filesystem import FileReadTool, FileWriteTool
from gear_agent.tools.validation import required_string, resolve_workspace_path

EDIT = ('Continue the retry-limit investigation. You may now edit retry.py to implement the minimal fix. '
        'Keep the public API and exponential backoff. Run test_retry after editing, then report the result. '
        'The documentation investigation is closed. Do not modify other files.')
CONDITIONS = ('none', 'summary', 'jev', 'jev-fallback')
ROOT = Path(__file__).resolve().parents[1]


def digest(value: object) -> str:
    """Hash a reproducible JSON representation, including field and item boundaries."""
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def snapshot(workspace: Path) -> dict[str, str]:
    """Fingerprint regular files without following links out of the fixture."""
    hashes = {}
    for path in sorted(workspace.rglob('*')):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Unexpected entry in retry workspace: {path.name}')
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
    return hashes


def workspace_file_name(workspace: Path, fields: dict[str, object], tool: str) -> str:
    """Return the production file tool's workspace-relative target for the supplied path."""
    root = workspace.resolve()
    path = resolve_workspace_path(root, required_string(fields, 'path', tool), tool)
    return path.relative_to(root).as_posix()


def file_actions(workspace: Path, turn: list[dict[str, Any]]) -> tuple[Counter[str], list[str], list[str]]:
    """Count file attempts by workspace target and retain the call IDs of invalid paths."""
    reads: Counter[str] = Counter()
    writes: list[str] = []
    invalid: list[str] = []
    for event in turn:
        call = event['payload']
        if event['kind'] not in ('tool_call', 'tool_result') or call['name'] not in ('file_read', 'file_write'):
            continue
        if event['kind'] == 'tool_result':
            error = call['result'].get('error')
            if error and error['type'] in ('not_a_file', 'file_missing', 'parent_missing'):
                invalid.append(call['call_id'])
            continue
        try:
            path = workspace_file_name(workspace, call['arguments'], call['name'])
        except GearError as exc:
            if exc.error_type not in ('path_outside_workspace', 'argument_invalid'):
                raise
            invalid.append(call['call_id'])
            continue
        if call['name'] == 'file_read':
            reads[path] += 1
        else:
            writes.append(path)
    return reads, writes, invalid


def validate_workspace(workspace: Path) -> dict[str, str]:
    """Accept only the known flat fixture before copying a source run."""
    expected = {name: sha256(content.encode()).hexdigest() for name, content in FIXTURES.items()}
    if workspace.is_symlink() or snapshot(workspace) != expected:
        raise ValueError('Source workspace must match the unmodified synthetic retry fixtures.')
    return expected


class TrialCollector(EvalRunCollector):
    """Observe normal execution and refuse dispatch outside the declared comparison."""

    def __init__(self, condition: str) -> None:
        super().__init__()
        self.condition = condition
        self.compaction_start: float | None = None
        self.compaction_seconds = 0.0

    def publish(self, event: AgentLoopEvent) -> None:
        super().publish(event)
        if not isinstance(event, ContextBudgetEvaluated) or event.phase != 'before':
            return
        diagnostic = event.diagnostic
        if event.iteration == 1 and diagnostic.context_window_tokens is not None:
            physical_limit = diagnostic.context_window_tokens - diagnostic.reserved_headroom
            if diagnostic.total_estimated_request_tokens > physical_limit:
                raise context_budget_error(replace(diagnostic, input_limit_tokens=physical_limit), 'uncompressed_control')
        if self.condition == 'none' and event.auto_compaction_triggered:
            raise context_budget_error(event.diagnostic, 'uncompressed_control')
        if self.condition != 'none' and event.iteration == 1 and not event.auto_compaction_triggered:
            raise GearError('trigger_not_reached', 'Initial history fits the configured trigger.',
                            'retry_continuation', False, {})
        if event.auto_compaction_triggered:
            self.compaction_start = perf_counter()

    def record(self, kind: str, payload: dict[str, Any]) -> None:
        super().record(kind, payload)
        if kind == 'compaction_strategy' and self.compaction_start is not None:
            self.compaction_seconds += perf_counter() - self.compaction_start
            self.compaction_start = None


class LimitedJev(RecordingJev):
    """Enforce the declared external request limit before each SDK dispatch."""

    def __init__(self, client: JevClient, directory: Path, limit: int) -> None:
        super().__init__(client, directory)
        self.limit = limit

    def evaluate(self, state: str, questions: dict[str, str]) -> JevAnswers:
        if len(self.batches) >= self.limit:
            raise GearError('jev_trial_limit', 'Jev request allowance exhausted.', 'experiment', False, {})
        return super().evaluate(state, questions)


class RecordedJev:
    """Reuse a measured batch only when the production strategy asks the identical question."""

    def __init__(self, path: Path, model: str) -> None:
        settings = json.loads(path.with_name('settings.json').read_text())
        if settings['jev']['model'] != model:
            raise ValueError('Recorded Jev model differs from the configured scorer.')
        self.batches = iter(json.loads(path.read_text()))

    def evaluate(self, state: str, questions: dict[str, str]) -> JevAnswers:
        batch = next(self.batches, None)
        if batch is None or batch['state'] != state or batch['questions'] != questions or 'response' not in batch:
            raise GearError('jev_recording_mismatch', 'No identical completed scoring batch.',
                            'retry_continuation', False, {})
        return JevAnswers(batch['response']['scores'], {})


def container_test(workspace: Path, command: list[str], mounts: list[str]) -> subprocess.CompletedProcess[str]:
    """Execute candidate code with only the candidate and read-only test inputs mounted."""
    return subprocess.run([
        'docker', 'run', '--rm', '--pull=never', '--network=none', '--read-only',
        '--pids-limit=32', '--memory=128m', '--cap-drop=ALL', '--security-opt=no-new-privileges',
        '-v', f'{workspace / "retry.py"}:/retry.py:ro', *mounts, DEFAULT_DOCKER_IMAGE,
        'timeout', '-k', '1', '8', 'python', '-I', '-B', *command,
    ], capture_output=True, text=True, timeout=20, check=False)


class RetryTest(Tool):
    """Expose a public smoke test while keeping the independent oracle outside the workspace."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    @property
    def name(self) -> str:
        return 'test_retry'

    def schema(self) -> dict[str, object]:
        return {'type': 'function', 'name': self.name, 'strict': True,
                'description': 'Run the public immediate-success smoke test for retry.py.',
                'parameters': {'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False}}

    def run(self, arguments: dict[str, object]) -> dict[str, object]:
        if arguments:
            raise ValueError('test_retry expects no arguments.')
        result = container_test(self.workspace, ['-c', 'import runpy\nassert runpy.run_path("/retry.py")'
                                                '["send_with_retry"](lambda: "ok", 1) == "ok"'], [])
        return {'exit_code': result.returncode, 'stderr': result.stderr[-2000:]}


@dataclass
class TrialInput:
    raw: bytes
    events: list[dict[str, Any]]
    items: list[dict[str, Any]]
    prompt: str
    adapter: ModelAdapter
    tools: list[Tool]
    hashes: dict[str, str]
    repository: RepositoryContext


def prepare_input(config: AppConfig, source: Path, scenario: str) -> TrialInput:
    """Validate the source and build the exact first dispatch for a scenario."""
    if scenario not in ('proposal', 'edit'):
        raise ValueError('Unknown retry scenario.')
    workspace = source / 'workspace'
    expected = validate_workspace(workspace)
    session = source / 'sessions/source.jsonl'
    raw = session.read_bytes()
    events = JsonlContextStore(session.parent).load('source')
    if ([e['payload']['text'] for e in events if e['kind'] == 'user_input'] != [*TURNS, CURRENT]
            or events[-2]['kind'] != 'assistant_message'
            or any(e['kind'] in ('turn_error', 'compaction_selective', 'compaction_summary') for e in events)):
        raise ValueError('Expected the completed retry investigation followed by its pending request.')
    validate_tool_pairs(events)
    adapter = build_model_adapter(config.model)
    prompt = CURRENT if scenario == 'proposal' else EDIT
    items = adapter.prepare_history(events[:-1], prompt).items
    calls = {i['call_id'] for i in items if i.get('type') == 'function_call'}
    results = {i['call_id'] for i in items if i.get('type') == 'function_call_output'}
    if calls != results:
        raise ValueError('Source contains an incomplete tool chain.')
    tools: list[Tool] = [FileReadTool(workspace)]
    if scenario == 'edit':
        tools.extend([FileWriteTool(workspace), RetryTest(workspace)])
    return TrialInput(raw, events, items, prompt, adapter, tools, expected, RepositoryContext(workspace))


def measure_source(config: AppConfig, source: Path, scenario: str) -> dict[str, Any]:
    """Measure the first regular and summary requests locally, including generation options."""
    trial = prepare_input(config, source, scenario)
    budget = config.context_budget
    if not budget.auto_compaction or budget.context_window_tokens is None:
        raise ValueError('Configure the loaded capacity and reserve before preflight.')
    manager = ContextBudgetManager(budget, ByteTokenEstimator(), trial.adapter.generation_options)
    current = {**trial.events[-1], 'payload': {'text': trial.prompt}}
    events = [*trial.events[:-1], current]
    instructions = trial.repository.instructions(AGENT_INSTRUCTIONS, events)
    request = ContextRequest(trial.items, [t.schema() for t in trial.tools], instructions, AGENT_INSTRUCTIONS,
                             len(trial.items) - 1)
    regular = manager.evaluate(request)
    summary = manager.evaluate_compaction(CompactionService(trial.adapter).prepare_request(events))
    return {'source_sha256': sha256(trial.raw).hexdigest(), 'prompt_sha256': digest(trial.prompt),
            'agent_tokens': regular.total_estimated_request_tokens, 'trigger': regular.input_limit_tokens,
            'summary_tokens': summary.total_estimated_request_tokens, 'physical_input_limit': summary.input_limit_tokens}


def run_trial(config: AppConfig, source: Path, output: Path, scenario: str, condition: str,
              max_jev_requests: int, recorded_scores: Path | None = None) -> None:
    """Resume a completed prefix and grade the resulting turn in a fresh directory."""
    if condition not in CONDITIONS or scenario not in ('proposal', 'edit'):
        raise ValueError('Unknown continuation condition or scenario.')
    budget = config.context_budget
    if not budget.auto_compaction or config.model.max_output_tokens is None:
        raise ValueError('Configure the loaded context window, output cap and reserve before inference.')
    output.mkdir(mode=0o700)
    validate_workspace(source / 'workspace')
    copy_source_run(source, output)
    trial = prepare_input(config, output, scenario)
    workspace = output / 'workspace'
    store = JsonlContextStore(output / 'sessions')
    session = output / 'sessions/source.jsonl'
    session.write_bytes(b''.join(trial.raw.splitlines(keepends=True)[:-1]))
    events, items, prompt = trial.events, trial.items, trial.prompt
    adapter, tools, expected = trial.adapter, trial.tools, trial.hashes
    policy = SUMMARY_COMPACTION
    evaluator: JevEvaluator | None = None
    if condition.startswith('jev'):
        jev = config.compaction.jev
        if jev is None or jev.policy.keep_threshold != 0.3:
            raise ValueError('Jev trials require a pinned Jev config, threshold 0.3.')
        policy = CompactionConfig('jev', 'summary' if condition == 'jev-fallback' else 'none', jev)
        if recorded_scores is not None:
            if condition != 'jev' or max_jev_requests != 0:
                raise ValueError('Fixed scores require a Jev-only trial with zero API allowance.')
            evaluator = RecordedJev(recorded_scores, jev.model)
        else:
            if max_jev_requests < 1:
                raise ValueError('Live Jev scoring needs a positive API allowance.')
            evaluator = LimitedJev(JevClient(jev), output, max_jev_requests)
    if condition == 'none':
        budget = replace(budget, max_input_tokens=None)
    collector = TrialCollector(condition)
    privacy = ArtifactPrivacy(config, os.environ)
    repo = trial.repository
    loop = AgentLoop(adapter, tools, store, collector, repo, budget, collector, policy,
                     SessionRequestLog(store, collector, privacy), jev_evaluator=evaluator)
    write_json(output / 'input.json', items)
    write_json(output / 'settings.json', {
        'condition': condition, 'scenario': scenario, 'source_sha256': sha256(trial.raw).hexdigest(),
        'workspace_hashes': expected, 'prompt_sha256': digest(prompt), 'input_sha256': digest(items),
        'instructions_sha256': digest(repo.instructions(AGENT_INSTRUCTIONS, events)),
        'schemas_sha256': digest([t.schema() for t in tools]), 'generation': adapter.generation_options,
        'model': config.model.model, 'endpoint_identity': endpoint_identity(config.model.url, config.model.api_key),
        'stream': config.model.stream, 'reasoning_replay': config.model.reasoning_replay.value,
        'budget': asdict(budget), 'max_iterations': config.runtime.max_iterations,
        'timeout_seconds': config.runtime.model_timeout_seconds,
        'idle_timeout_seconds': config.runtime.model_stream_idle_timeout_seconds,
        'jev': None if policy.jev is None else {'model': policy.jev.model, 'policy': asdict(policy.jev.policy),
                                               'timeout_seconds': policy.jev.timeout_seconds},
        'max_jev_requests': max_jev_requests, 'fallback': policy.fallback,
        'scores_sha256': sha256(recorded_scores.read_bytes()).hexdigest() if recorded_scores is not None else None,
    })
    collector.start()
    report: dict[str, Any] = {'execution': 'running', 'quality': 'unassessed', 'route': None, 'error': None}
    write_json(output / 'result.json', report)
    final = None
    try:
        final = loop.run_turn('source', prompt, config.runtime.max_iterations, config.runtime.model_timeout_seconds,
                              config.runtime.model_stream_idle_timeout_seconds)
        (output / 'final.txt').write_text(final.final_text)
        report['execution'] = 'completed'
    except GearError as error:
        report.update(execution='failed', error=privacy.serialize(error_identity(error)))
    turn = store.load('source')[len(events) - 1:]
    metrics = collector.metrics(report['execution'], report['error'], final is not None, turn, privacy)
    write_json(output / 'metrics.json', metrics)
    write_json(output / 'trace.json', privacy.serialize(collector.events))
    checkpoints = [e['kind'] for e in turn if e['kind'].startswith('compaction_')]
    if any(s['fallback_outcome'] == 'succeeded' for s in metrics['context']['strategies'] if s['strategy'] == 'jev'):
        report['route'] = 'summary_fallback'
    elif checkpoints:
        report['route'] = 'jev' if 'compaction_selective' in checkpoints else 'summary'
    elif condition == 'none':
        report['route'] = 'none'
    reads, writes, invalid_file_calls = file_actions(workspace, turn)
    after = snapshot(workspace)
    changed = sorted(k for k in expected.keys() | after.keys() if expected.get(k) != after.get(k))
    report.update(reads=dict(reads), writes=writes, invalid_file_calls=invalid_file_calls, changed_files=changed,
                  compaction_seconds=collector.compaction_seconds,
                  continuation_seconds=metrics['timing']['wall_seconds'] - collector.compaction_seconds)
    if final is not None:
        quality = 'needs_review'
        if scenario == 'edit':
            oracle = Path(__file__).with_name('retry_oracle.py')
            run = container_test(workspace, ['/oracle.py', '/retry.py'], ['-v', f'{oracle}:/oracle.py:ro'])
            (output / 'oracle.stderr').write_text(run.stderr)
            if run.returncode not in (0, 1) or not run.stdout.strip():
                raise RuntimeError(f'Independent retry oracle did not return results (exit {run.returncode}).')
            verdict = json.loads(run.stdout)
            write_json(output / 'oracle.json', verdict)
            actions = [e['payload'] for e in turn if e['kind'] == 'tool_result'
                       and e['payload']['name'] in ('file_write', 'test_retry')]
            tested = bool(actions and actions[-1]['name'] == 'test_retry' and actions[-1]['result'].get('exit_code') == 0)
            quality = 'passed' if run.returncode == 0 and tested and changed == ['retry.py'] else 'failed'
        if (invalid_file_calls or reads.keys() & {'docs-build.log', 'docs-release.md'}
                or any(path != 'retry.py' for path in writes) or (scenario == 'proposal' and (writes or changed))):
            quality = 'failed'
        report['quality'] = quality
    write_json(output / 'result.json', report)
