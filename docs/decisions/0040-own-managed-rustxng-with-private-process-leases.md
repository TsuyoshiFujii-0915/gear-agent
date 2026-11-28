# Title

Prove native RustXNG ownership with a private supervisor and kernel leases

# Status

accepted

# Context

Issue #51 requires sharing across independent Gear processes on macOS and Linux.
A persisted PID, a listening port or RustXNG branding cannot establish ownership.
The initiating terminal can disappear during startup, and stdout must remain
bounded without coupling the native process to a Gear task's lifetime.

# Decision

Use one detached Python supervisor per effective native service. It owns a live,
unreaped Popen child, drains its output to two private 1 MiB files and exits when
the child exits. A private preparation flock serializes state inspection,
startup, readiness and atomic state publication. Transfer that lock to the
supervisor during startup so killing the initiating Gear cannot release it early.
A separate lifetime flock is intentionally inherited by both supervisor and
native child. All other descriptors are closed; stdin is /dev/null. Both child
and supervisor start independent process sessions.

Reuse requires a fresh nonce response authenticated with HMAC-SHA256 over a
bounded loopback control channel, using a random key kept in user-only state.
The owner verifies its live child and bounded /healthz plus /config identity on
request. Those HTTP fields are corroboration, not authentication. State records
schema, generation, binary identity/path, settings identity, PIDs, endpoint,
version and log path; PIDs are diagnostic only and never used to signal/adopt a
process. Only the owner can clean up its own unreaped child after startup failure.

A released lifetime lease permits replacing stale state. Corrupt state fails
explicitly. If the supervisor disappears while the native child retains the
lease, fail closed until the child exits; never spawn a duplicate or kill an
unverified PID. No external service is adopted. This is a same-user coordination
boundary, not protection from a malicious process running as the same user.

# Consequences

No /proc, systemd, launchd, lsof, pkill or architecture-specific process API is
needed. Startup, lock acquisition, control messages and HTTP health have finite
monotonic deadlines. A supervisor uses small local control polling to notice
child exit, but sends no periodic health traffic. SIGKILL of a supervisor may
require native idle expiry (manual investigation when idle=0). Logs and all
comparison material stay under a 0700 state directory with 0600 files. Shared
services persist when an individual Gear exits.
