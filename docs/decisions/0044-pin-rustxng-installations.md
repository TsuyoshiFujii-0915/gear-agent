# Title

Publish verified RustXNG releases into immutable per-user installations

# Status

accepted

# Context

The managed service in ADR 0041 identifies a binary by path and digest. Updating
that path in place could change what another Gear process starts. Upstream
availability, target coverage and provenance can differ between a release tag,
a container image and source built from main.

# Decision

Only an explicit setup invocation may fetch a release. Pin the upstream tag,
source commit, executable and notice digests in Gear. Consult the exact release
listing and require its named checksum, binary, LICENSE and NOTICE. Verify every
input before the version probe. Serialize setup in the private data directory
and publish a complete version/target directory with one rename. Validate an
existing installation before reuse and surface conflicts as errors.

An explicitly supplied native executable stays at its canonical location.
Record its path, digest, version and host target in a separate user-supplied
manifest. The operator selects the desired path in Gear's configuration.

# Consequences

A missing upstream release blocks new official downloads. Existing matching
installations can be revalidated offline. Registration and external mode remain
available independently. Changing the selected installation requires editing
the managed configuration. Running services retain their own inputs.
