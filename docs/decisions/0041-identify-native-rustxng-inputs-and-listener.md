# Title

Bind each shared native service to explicit inputs and a loopback listener

# Status

accepted

# Context

A settings path or executable path can change without its name changing. Default
ports differ across RustXNG versions, and v0.26.0 CLI port overrides do not update
the settings passed to the searcher. Project cwd and inherited environment could
otherwise change server behavior without changing the sharing key.

# Decision

Identify a service by canonical absolute executable path and byte digest, exact
settings bytes, selected port policy, native idle timeout and the explicitly
forwarded server environment (including proxy and CA contents). Keep the digest
and secret-bearing inputs private. Read inputs at each prepare, snapshot TOML
before launch, and verify the executable digest before and after Popen. Do not
reload an existing service after an input changes; use another identity.

Use a fixed private working directory per identity, never a project directory.
Forward only documented server configuration and HTTP proxy/CA variables; engine
credentials belong in the explicit TOML snapshot. Do not inherit project
PYTHONPATH, shell configuration or unrelated model credentials. Settings must use
absolute paths for external resources, which operators keep immutable during use.
The binary must likewise not be modified in place while running.

Bind native and control listeners only to 127.0.0.1. Pass --bind/--port and
SEARXNG_BIND_ADDRESS/SEARXNG_PORT together, and RUSTXNG_IDLE_TIMEOUT explicitly.
An omitted native port uses the OS ephemeral allocator, with at most three
attempts for positively classified bind races. An explicit occupied port fails;
never stop its occupant. The discovered URL belongs only to runtime state.

# Consequences

Different settings, versions, credentials or proxy/CA contents cannot silently
reuse each other's service. The two bounded log files are reused across restarts
of one identity. Old inactive identities are retained for inspection; users may
remove them after confirming they are inactive. No discovery, download, install,
update, sudo, Docker or remote startup occurs. The private binary digest is an
identity check and does not assert macOS signing, notarization or provenance.
