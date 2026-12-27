# Package Beholdd with Djinn

The package contains the locked Rust workspace and runtime interfaces, leaving
model weights and machine profiles on the host.

Use Git, Python 3.9 or later and an x86-64 Linux host. From the project root,
fetch the [pinned Execute kit](https://github.com/exec-software/exec/tree/54c51426e142d6ed16c78431bb234ad0d2e1320d)
once into the user cache. For offline use, set `DJINN_KIT` to the absolute path
of a clean checkout at that revision and skip setup.

```sh
sh scripts/djinn.sh setup
sh scripts/djinn.sh inspect
sh scripts/djinn.sh check
sh scripts/djinn.sh package
```

The launcher verifies the kit before each action. Inspection and validation
scan the checkout. Packaging compares selected files with the Git index,
so stage intentional changes to those files first. Review the selection in
[`djinn.beholdd.nildata`](../djinn.beholdd.nildata). No application code runs during these steps.

Find the local archive at
`.execute/djinn-void/packages/beholdd-v6.tar.gz`.
Its top directory is `beholdd-v6/`. The command does not publish a release.

## Run project checks

Run these actions separately after provisioning the project dependencies.

- `sh scripts/djinn.sh build` runs `cargo build --workspace --locked --offline`.
- `sh scripts/djinn.sh test` runs `cargo test --workspace --locked --offline`.

Cargo needs a populated local dependency cache. Djinn keeps its build output
under `.execute/djinn-void/cargo-target/`.

## Before distribution

Keep the workspace on one lockfile and qualify optional hardware providers on
supported hosts.

See the [packaging decision](adr/0003-djinn-source-package.md).
