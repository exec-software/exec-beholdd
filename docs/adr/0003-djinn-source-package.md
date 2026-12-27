# ADR 0003 — Package Beholdd sources with Djinn

Status — Proposed

## Context

Reviewers need a repeatable selection of the locked Rust workspace and runtime
interfaces, leaving model weights and machine profiles on the host. Copying an
entire worktree can include files that do not belong in a distributable archive.

## Decision

Use the Execute project driver and an explicit selection in
`djinn.beholdd.nildata`. Keep the existing project structure and native tooling.
Verify the external kit revision before invoking it.

The video test builds its own single-use marker and checks the submission
response as well as the stored job. This keeps the redaction assertions active
without embedding a reusable bearer string in the source package.

## Tradeoffs

The kit can be shared across checkouts. Offline development requires a
preloaded copy. Adding a new source directory may require a manifest update.
A reproducible source archive alone gives no runtime compatibility guarantee.

## Verification

Follow the [Djinn guide](../djinn.md) in a fresh checkout. Run the package
command twice and compare the archive hashes. Check the member list and
confirm that changing a selected file without staging it fails packaging.

Keep the workspace on one lockfile and qualify optional hardware providers on
supported hosts.
