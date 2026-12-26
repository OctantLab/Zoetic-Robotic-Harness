# Zoetic Robotic Harness v0.6.1

ZRH connects language models to dual-arm RoboDojo simulations. It publishes observations, executes tool calls, and records each task run. [HARNESS_VERSION](HARNESS_VERSION) identifies the release.

## Source map

| Module | Entry points |
| --- | --- |
| M01 Run management | [Launcher](ora-task-compat/robodojo_generic/launch_formal.py) |
| M02 Model access | [Policy driver](ora-task-compat/robodojo_generic/formal_cli.py), [Codex](ora-codex-cli/runtime/), [Antigravity](ora-agy-cli/runtime/) |
| M05 Tools and M06 Action channel | [Tools](ora-task-compat/robodojo_generic/formal_tools.py), [execution](ora-task-compat/robodojo_generic/formal_execution.py) |
| M09 Robot integration and M10 Simulation | [B601 adapter](ora-b601-pickup/), [RoboDojo backend](ora-task-compat/robodojo_generic/) |
| M13 Storage and M14 Replay | [Storage guide](STORAGE_AND_REPORTING_GUIDE.md), [viewer export](ora-task-compat/tools/README-viewer.md) |

## Inspect the launcher

Keep the `work/` directory in place. The combined release also places v2 under `work/zoetic-v2/`. From the repository root, run the following command to see the options.

```bash
python3 -B work/ora-task-compat/robodojo_generic/launch_formal.py --help
```

A simulation requires an ORA checkout, Isaac Sim, the RoboDojo runtime, scene and robot assets, and a dedicated experiment volume. For model runs, configure host credentials, check paths and sandbox isolation, and generate new qualification records on your machine. Credentials, previous proofs, and experiment data are excluded.

## Provenance

The v0.6.1 snapshot includes revisions and tests made after `ce11d06`. See the [changelog](CHANGELOG.md), [known limitations](KNOWN_LIMITATIONS.md), [ORA revision](ora-local/ORA_HEAD), [integration patch](ora-local/ora-local-edits.patch), [upstream license](ora-local/UPSTREAM_LICENSE), and [notice](ora-local/UPSTREAM_NOTICE).
