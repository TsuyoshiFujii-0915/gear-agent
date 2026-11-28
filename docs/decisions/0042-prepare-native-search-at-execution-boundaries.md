# Title

Prepare managed search explicitly and retry only provably unsent connections

# Status

accepted

# Context

ADRs 0023, 0024 and 0039 define independent web providers and external RustXNG.
Issue #51 adds an opt-in native lifecycle without starting servers during config
loading, provider construction, help/init, invalid resume or model diagnostics.
An idle server may exit between a readiness check and the intended search.

# Decision

Extend 0039 with explicit managed mode; its external connection-only contract and
result normalization remain unchanged. Compose one inert, injectable manager in
the shared runtime. Prepare it after session/local validation before TUI start,
and after artifact reservation before a headless task. Use that same manager
before each search. Failed initial preparation prevents the task; failed search
preparation is a recoverable tool error. No model-visible lifecycle tool exists.

Readiness calls only health/config, never a trial search. Native idle timeout
defaults to 600 seconds, 0 disables it; nonzero values must be at least twice the
configured search timeout plus one second. HTTPX timeout is per transport phase,
not an absolute server execution limit: long-running custom engines should use
an appropriately larger idle timeout or explicit 0. Native graceful shutdown
remains responsible for draining in-flight requests.

Preserve safe connect failure classifications in the shared HTTP adapter. Only
managed RustXNG may re-prepare and retry once after ConnectError/ConnectTimeout,
which establish that HTTP submission did not occur. Read/write timeouts, partial
responses, unknown submission state, HTTP errors, CAPTCHA, empty results and
upstream engine failures never trigger automatic re-search or restart. External
RustXNG and every other provider retain their no-retry policy.

# Consequences

Closing one Gear leaves the service available to others. Native idle expiry or
crash is followed by locked preparation on the next real use. No periodic health
poll prevents idle expiry. No change is made to model Responses, Jev, Web Fetch,
shell networking or performance-status UI. Contract CI uses native fixture
processes on macOS and Linux; real binary installation and search validation
remain an explicit follow-up under #52.
