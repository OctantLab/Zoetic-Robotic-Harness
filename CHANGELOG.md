# 排演场 (Rehearsal Stage) harness — changelog

## v0.2.0 — 2026-11-09 (baseline snapshot)
First commit. Snapshot of the harness as it stood after the seven comparison batches
(①–⑦, 2026-11-03 … 11-07) plus the unreleased "harness v2" tool surface written on 11-08.
- The seven batches were run from unversioned working copies between 11-03 and 11-07; the code
  changed between and (once) during batches. Exact per-run source cannot be reconstructed;
  each run's `source-fingerprint.json` and `config.json` are the only record.
- `ora-task-compat/tools/legacy-session-scripts/` holds the queue / video / report / scoring
  scripts that previously existed only in a session scratch directory (unchanged copies).
- `ora-local/` holds the uncommitted local edits to the ORA checkout (patch against ORA_HEAD)
  and the untracked `ora/extensions` directory.
- B601 robot bundle (URDF, cuRobo config, USD) lives in the data container; its hashes are in
  `ora-b601-pickup/robot.manifest.json`.
