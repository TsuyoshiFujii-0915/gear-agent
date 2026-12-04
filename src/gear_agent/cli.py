from __future__ import annotations

from argparse import ArgumentParser, ArgumentTypeError, Namespace
from dataclasses import replace
from typing import Mapping
from pathlib import Path
from uuid import uuid4
import json
import os
import sys

from gear_agent.agent.events import AgentLoopEventSink
from gear_agent.config import (
    RuntimeConfig,
    discover_config_path,
    initialize_config,
    load_config,
    load_model_check_config,
)
from gear_agent.errors import GearError, safe_error_payload
from gear_agent.headless import (
    diagnostic_secrets, read_task_prompt, validate_headless_runtime,
)
from gear_agent.runtime import AgentRuntime, build_agent_runtime, prepare_agent_runtime
from gear_agent.observation import RunObserver
from gear_agent.run_artifacts import run_with_artifacts
from gear_agent.run_collector import EvalRunCollector
from gear_agent.store.sessions import JsonlSessionDiscovery


def main() -> None:
    """Entrypoint for the gear command."""

    exit_code = run_cli(sys.argv[1:], os.environ)
    raise SystemExit(exit_code)


def run_cli(argv: list[str], environment: Mapping[str, str]) -> int:
    """Runs Gear Agent command-line entrypoint.

    Args:
        argv: Command-line arguments without program name.
        environment: Environment variables.

    Returns:
        Process exit code.
    """

    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "model":
        return _run_model_check(args, environment)
    if args.command == "run":
        return _run_headless(args, environment)
    try:
        if args.command == "rustxng":
            _run_rustxng(args, environment)
        elif args.command == "init":
            _run_init(args, environment)
        else:
            _run_tui(args, environment)
    except GearError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


def _build_parser() -> ArgumentParser:
    parser = ArgumentParser(prog="gear")
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to gear TOML config. Overrides scoped config discovery.",
    )
    parser.add_argument("--workdir", type=Path, help="Override runtime.workdir.")
    parser.add_argument("--session-dir", type=Path, help="Override runtime.session_dir.")
    parser.add_argument(
        "--network",
        choices=["enabled", "disabled"],
        help="Override runtime.network.",
    )
    parser.add_argument("--max-iterations", type=int, help="Override runtime.max_iterations.")
    parser.add_argument(
        "--model-timeout-seconds",
        type=int,
        help="Override runtime.model_timeout_seconds.",
    )
    subparsers = parser.add_subparsers(dest="command")
    init_parser = subparsers.add_parser("init", help="Create a Gear Agent config file.")
    init_parser.add_argument(
        "--scope",
        choices=["project", "user"],
        default="project",
        help="Config scope to initialize. Defaults to project.",
    )
    resume_parser = subparsers.add_parser(
        "resume",
        help="Resume a persisted session.",
    )
    resume_selection = resume_parser.add_mutually_exclusive_group(required=True)
    resume_selection.add_argument(
        "session_reference",
        nargs="?",
        help="Full session ID or unique session ID prefix.",
    )
    resume_selection.add_argument(
        "--latest",
        action="store_true",
        help="Resume the most recently updated session.",
    )
    run_parser = subparsers.add_parser(
        "run", help="Execute one task without the TUI; global options precede run.",
    )
    task_input = run_parser.add_mutually_exclusive_group(required=True)
    task_input.add_argument("--prompt", help="Inline task prompt.")
    task_input.add_argument("--prompt-file", type=Path, help="UTF-8 task prompt file.")
    run_parser.add_argument(
        "--run-dir", type=Path,
        help="Exact new artifact directory; defaults to <workspace>/.gear/runs/<run-id>.",
    )
    rustxng = subparsers.add_parser("rustxng", help="Set up or diagnose RustXNG search.")
    commands = rustxng.add_subparsers(dest="operation", required=True)
    setup = commands.add_parser("setup", help="Explicitly install a pinned release or register a trusted binary.")
    source = setup.add_mutually_exclusive_group(required=True)
    source.add_argument("--version", dest="setup_source", metavar="TAG", help="Exact release tag (v0.26.0). Downloads only from the official release.")
    source.add_argument("--binary", dest="setup_source", metavar="PATH", type=Path, help="Absolute path to a trusted native RustXNG executable.")
    check_server = commands.add_parser("check", help="Inspect the configured running service without starting it.")
    check_server.add_argument("--search-query", help="Send this query once to RustXNG and its upstream search engines.")
    model_parser = subparsers.add_parser("model", help="Diagnose a model connection.")
    check = model_parser.add_subparsers(required=True).add_parser("check", help="Check the configured endpoint.")
    check.add_argument("--profile", choices=("generic", "strata", "maya"), default="generic",
                       help="Read vendor metadata only for an explicit Strata or Maya profile.")
    check.add_argument("--infer", action="store_true",
                       help="Send one small Responses request. It consumes API usage/compute and may lazy-load a model.")
    check.add_argument("--deadline-seconds", type=_positive_seconds, default=60,
                       help="Wall-clock limit for all diagnostic requests, including inference (default: 60).")
    check.add_argument("--json", action="store_true", help="Print the versioned JSON report.")
    return parser


def _run_rustxng(args: Namespace, environment: Mapping[str, str]) -> None:
    from gear_agent.rustxng_check import check
    from gear_agent.rustxng_setup import setup

    try:
        if args.operation == "check":
            check(_config_path(args, environment), args.search_query, environment)
            return
        install = setup(args.setup_source, environment)
    except OSError as exc:
        raise GearError("rustxng_local_io", f"RustXNG {args.operation}: {exc.strerror} (errno {exc.errno}). "
                        "Check paths, permissions and OS execution protection.", "rustxng", True, {}) from None
    print(f"RustXNG {install.version} ({install.target}, {install.source})")
    print(f"SHA-256: {install.sha256}\nManifest: {install.directory / 'manifest.json'}")
    print("Enable web_search in [tool]. Merge this example into your Gear config:")
    print('[web_search]\nprovider = "rustxng"\nmax_results = 5\ntimeout_seconds = 20')
    print('\n[web_search.rustxng]\nmode = "managed"')
    print("binary_path = " + json.dumps(str(install.binary), ensure_ascii=False))
    print('\nFor an existing server use this [web_search.rustxng] table instead:')
    print('[web_search.rustxng]\nmode = "external"\nbase_url = "http://127.0.0.1:8888"')


def _positive_seconds(value: str) -> int:
    seconds = int(value)
    if not 1 <= seconds <= 86400:
        raise ArgumentTypeError("Expected 1 to 86400 seconds.")
    return seconds


def _config_path(args: Namespace, environment: Mapping[str, str]) -> Path:
    if args.config is not None:
        return args.config
    return discover_config_path(Path.cwd(), _home_dir(environment))


def _run_model_check(args: Namespace, environment: Mapping[str, str]) -> int:
    from gear_agent.model.check import format_report, run_model_check

    try:
        config = load_model_check_config(_config_path(args, environment), environment)
        if args.model_timeout_seconds is not None:
            if args.model_timeout_seconds <= 0:
                raise GearError("invalid_timeout", "Expected a positive model timeout.", "model_check", True, {})
            config = replace(config, timeout_seconds=args.model_timeout_seconds)
        code, report = run_model_check(config, args.profile, args.infer, args.deadline_seconds, environment)
    except GearError as exc:
        code, report = 1, {"schema_version": 1, "error": _model_check_error(exc)}
    except ValueError:
        code, report = 1, {"schema_version": 1, "error": {"type": "config_value_invalid"}}
    print(json.dumps(report) if args.json else format_report(report))
    return code


_MODEL_CHECK_FIELDS = {
    "model": {"url", "model", "api_key_env", "reasoning_replay", "stream", "reasoning_effort", "max_output_tokens"},
    "runtime": {"model_timeout_seconds", "model_stream_idle_timeout_seconds"},
    "context_budget": {"auto_compaction", "context_window_tokens", "reserved_tokens", "max_input_tokens"},
}


def _model_check_error(exc: GearError) -> dict[str, str]:
    """Projects only known table names and qualified fields from config errors."""
    error = {"type": exc.error_type, "origin": exc.origin}
    if exc.error_type == "config_secret_missing":
        error["field"] = "model.api_key_env"
    elif exc.error_type == "config_value_invalid":
        key = exc.details.get("key")
        table = exc.details.get("table")
        if table is None and isinstance(key, str) and key in _MODEL_CHECK_FIELDS:
            error.update(table=key, message=exc.message)
        elif isinstance(table, str) and table in _MODEL_CHECK_FIELDS and key in _MODEL_CHECK_FIELDS[table]:
            error.update(field=f"{table}.{key}", message=exc.message)
    return error


def _prepare_runtime(
    args: Namespace, environment: Mapping[str, str], event_sink: AgentLoopEventSink,
    observer: RunObserver | None = None,
) -> AgentRuntime:
    """Composes services; interactive callers omit the optional run observer."""
    config = load_config(_config_path(args, environment), environment)
    runtime = _runtime_from_args(config.runtime, args)
    return build_agent_runtime(config, runtime, event_sink, observer, environment)


def _run_tui(args: Namespace, environment: Mapping[str, str]) -> None:
    from gear_agent.tui_app import GearApp, TextualAgentLoopEventSink

    event_sink = TextualAgentLoopEventSink()
    agent = _prepare_runtime(args, environment, event_sink)
    session_id = _session_id_from_args(args, agent.runtime.session_dir)
    app = GearApp(
        model=agent.config.model.model,
        session_id=session_id,
        workspace=agent.workspace,
        agent_loop=agent.loop,
        compaction=agent.compaction,
        store=agent.store,
        runtime=agent.runtime,
        model_config=agent.config.model,
    )
    event_sink.bind(app)
    validate_headless_runtime(agent)
    prepare_agent_runtime(agent)
    app.run()


def _run_headless(args: Namespace, environment: Mapping[str, str]) -> int:
    secrets: tuple[str, ...] = ()
    try:
        prompt = read_task_prompt(args.prompt, args.prompt_file)
        collector = EvalRunCollector()
        agent = _prepare_runtime(args, environment, collector, collector)
        secrets = diagnostic_secrets(agent.config)
        validate_headless_runtime(agent)
        session_id = str(uuid4())
        print(f"session_id={session_id}", file=sys.stderr, flush=True)
        try:
            result = run_with_artifacts(agent, session_id, prompt, args.run_dir, collector, environment)
        except GearError as exc:
            _print_headless_error(exc, secrets)
            return 1 if exc.origin in {"run_artifacts", "rustxng_managed"} else 3
        print(result.turn.final_text)
    except GearError as exc:
        _print_headless_error(exc, secrets)
        return 1
    except OSError as exc:
        error = GearError(
            "runtime_io_failed", f"Local runtime I/O failed: {exc.strerror} ({exc.filename}).",
            "headless", True, {"errno": exc.errno},
        )
        _print_headless_error(error, secrets)
        return 1
    except UnicodeError:
        error = GearError(
            "runtime_encoding_invalid", "Runtime input is not valid UTF-8 text.",
            "headless", True, {},
        )
        _print_headless_error(error, secrets)
        return 1
    return 0


def _print_headless_error(error: GearError, secrets: tuple[str, ...]) -> None:
    diagnostic = {"error": safe_error_payload(error, secrets)}
    cause = error.__cause__
    if isinstance(cause, GearError) and cause.error_type == 'turn_error_write_failed':
        diagnostic['persistence_error'] = safe_error_payload(cause, secrets)
    print(json.dumps(diagnostic, ensure_ascii=False), file=sys.stderr)


def _session_id_from_args(args: Namespace, session_dir: Path) -> str:
    """Selects a fresh or persisted session ID from parsed CLI arguments.

    Args:
        args: Parsed command-line arguments.
        session_dir: Effective session directory after runtime overrides.

    Returns:
        Session ID for the TUI run.

    Raises:
        GearError: If resume selection is missing, invalid, or cannot be resolved.
    """

    if args.command is None:
        return str(uuid4())
    if args.command != "resume":
        raise GearError(
            "session_command_invalid",
            f"Cannot select a TUI session for command: {args.command}",
            "cli",
            False,
            {"command": args.command},
        )

    discovery = JsonlSessionDiscovery(session_dir)
    if args.latest:
        return discovery.latest_session_id()
    reference = args.session_reference
    if not isinstance(reference, str) or reference == "":
        raise GearError(
            "session_reference_missing",
            "A session ID or prefix is required when resuming.",
            "cli",
            True,
            {},
        )
    return discovery.resolve_session_id(reference)


def _run_init(args: Namespace, environment: Mapping[str, str]) -> None:
    path = initialize_config(args.scope, Path.cwd(), _home_dir(environment))
    print(f"created> {path}")


def _runtime_from_args(runtime: RuntimeConfig, args: Namespace) -> RuntimeConfig:
    return RuntimeConfig(
        workdir=args.workdir if args.workdir is not None else runtime.workdir,
        session_dir=args.session_dir if args.session_dir is not None else runtime.session_dir,
        network_enabled=_network_enabled_from_arg(args.network, runtime.network_enabled),
        max_iterations=(
            args.max_iterations if args.max_iterations is not None else runtime.max_iterations
        ),
        model_timeout_seconds=(
            args.model_timeout_seconds
            if args.model_timeout_seconds is not None
            else runtime.model_timeout_seconds
        ),
        model_stream_idle_timeout_seconds=(
            runtime.model_stream_idle_timeout_seconds
        ),
    )


def _network_enabled_from_arg(network: str | None, config_value: bool) -> bool:
    if network is None:
        return config_value
    return network == "enabled"


def _home_dir(environment: Mapping[str, str]) -> Path:
    home = environment.get("HOME")
    if home is None or home == "":
        raise GearError(
            "home_missing",
            "HOME environment variable is required for user-scoped config discovery.",
            "config",
            True,
            {},
        )
    return Path(home)


if __name__ == "__main__":
    main()
