# Title

Verify the native child's listening socket using psutil

# Status

accepted

# Context

ADR 0040 authenticates the supervisor, but a live child plus HTTP branding does
not prove that the child owns the selected TCP listener. An external process can
win the bind race while the child is still initializing or reporting failure.
Changing the user's instance_name to a random HTTP marker would alter settings
and still would not authenticate socket ownership.

# Decision

Use psutil's per-process net_connections API through the same code on macOS and
Linux to require that the supervisor's live, unreaped child owns the exact
127.0.0.1 TCP LISTEN socket. Check before and after health/config verification.
Do not enumerate system-wide processes or unrelated ports. Permission denial or
inability to verify ownership is an explicit failure, never an HTTP-only
fallback. Keep the Popen handle and lifetime lease as the process identity basis;
never look up and signal the persisted PID.

# Consequences

psutil 7.x is an installed dependency, imported only by the managed supervisor.
Native fixture tests include a live child whose different descendant serves
valid RustXNG HTTP; this must fail readiness. No OS command, direct /proc parsing,
privilege escalation or modification of native settings is required.
The previous ADR's statement about platform-specific process APIs applies to
Gear's implementation: psutil supplies the cross-platform OS abstraction.
