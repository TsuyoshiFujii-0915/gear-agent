# Project Maya v1.1.56 wire fixtures

The fixture generator uses release `v1.1.56` at commit
`22fc101f2c109b7e7174c975ff3c2d8e9ce0a867`. Inputs, IDs, time, engine events
and token counts are synthetic. The pinned protocol code compiles the tool
schemas, normalizes requests, buffers strict output, validates final calls and
serializes responses. The local HTTP tests consume the saved bytes. They need
only Gear's locked development environment. No live model was run.
[Request normalization and response events](https://github.com/mw00/project-maya/blob/22fc101f2c109b7e7174c975ff3c2d8e9ce0a867/serve/responses.py) · [Strict validation](https://github.com/mw00/project-maya/blob/22fc101f2c109b7e7174c975ff3c2d8e9ce0a867/serve/response_schema.py) · [HTTP framing and status](https://github.com/mw00/project-maya/blob/22fc101f2c109b7e7174c975ff3c2d8e9ce0a867/serve/server.py#L6312-L6332)

| Fixture | Generation condition |
| --- | --- |
| `tools.json` | Unique production definitions passed through Maya's `normalize_request` in their configured groups. Covers Tavily, treg, Exa, Firecrawl, DeepSeek and RustXNG search. Each definition retains its original strict flag, description and parameters. |
| `single.sse` | One strict file write. A ping while the generated call is held precedes the first argument delta. |
| `pair.sse`, `pair-opaque.sse` | Plain reasoning, a read and a write. The write uses two argument deltas. Only the second fixture requests `reasoning.encrypted_content`. |
| `answer.sse`, `answer.json` | Normal answer with strict tools declared and no tool call. JSON comes from a separate `response_collect` run with deterministic identities. Other JSON replay cases use the terminal response snapshot. |
| `summary.sse` | String input without tools. |
| `invalid-schema.sse`, `unfinished-call.sse` | A strict write lacks its required content or the engine marks a call unfinished at a stop. Maya reports validation failure. |
| `undeclared.sse` | A declared call precedes an undeclared one. Maya can publish completed items before reporting the terminal failure. Gear must wait for the terminal. |
| `length.sse` | Strict validation receives the length limit. Held arguments are discarded and the terminal is incomplete. |

Maya's foreground JSON handler returns HTTP 500 for failed generation and HTTP
200 for incomplete generation. SSE reports these conditions in terminal events.
The disconnect tests also deliberately cut a valid response before its terminal
or send fewer bytes than the declared length. The heartbeat test controls the
inter-byte delays and applies a 12-second outer deadline to the Gear subprocess.

## Reproduce

Run the offline integration tests from the Gear root.

```sh
uv run --locked pytest -q tests/test_maya_responses.py tests/test_maya_stream.py
```

To regenerate, clone the release into a separate directory. The helper checks the
checkout commit and uses only the Python protocol modules. The two transient
packages provide Maya's schema validation and the frontend event types.

```sh
maya_checkout="$(mktemp -d)"
git clone --depth 1 --branch v1.1.56 https://github.com/mw00/project-maya.git "$maya_checkout"
PYTHONPATH=".:$maya_checkout" uv run --locked --with jsonschema==4.26.0 --with jinja2==3.1.6 python tests/fixtures/maya/generate.py
git diff -- tests/fixtures/maya
```

## Ownership and regression coverage

- **Maya request boundary.** `normalize_request` accepts string input or full
  history, including parallel results matched by ID. Empty or repeated call IDs,
  incomplete call/result groups and orphan results cannot be continued. An
  invalid strict schema fails admission. With an admitted schema, invalid
  model-generated arguments or undeclared tools fail generation.
- **Gear response boundary.** The regression uses a completed response with two
  file writes and either an empty or reused ID on the second call. A second
  variant reuses an ID from an earlier completed request. Gear rejects the whole
  new batch before dispatch. Missing IDs and truncated argument JSON also
  prevent dispatch. These malformed-success cases are injected client robustness
  checks. Valid calls that encounter local execution errors still receive
  correlated tool results and the next request can proceed.
- **Gear history boundary.** Corrupt persisted call/result groups fail explicitly
  before HTTP. After a valid turn, the production loop reopens the JSONL session
  and compares its emitted input items with the original response items and
  matched tool outputs. Checkpoints are checked separately.
- **Model and deployment.** Quality, actual load capacity, engine-specific effort
  behavior in a live model, and performance require a deployment with a loaded
  model. The JSON/SSE tests deliberately carry no timing fields. Request-local
  cache reads are 3 of 8 input tokens and the raw cache-write count is Maya's
  fixed zero. The shared diagnostics profile has separate
  [version-pinned metadata](../model_check/README.md).

Shared suites cover the adapter/assembler in isolation
(`test_responses_stream.py`), terminals (`test_response_completion.py`),
generation options and automatic/Jev summary fallback (`test_generation_config.py`),
scoped replay (`test_history.py`), diagnostics (`test_model_check.py`),
statistics/log/TUI (`test_response_statistics.py`, `test_request_telemetry.py`,
`test_performance_status.py`) and the Strata wire contract
(`test_strata_compatibility.py`).

