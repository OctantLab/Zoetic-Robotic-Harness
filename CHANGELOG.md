# 排演场 (Rehearsal Stage) harness — changelog

## v0.3.3 — 2026-11-10 (B601 collision model fitted to the manufacturer meshes; fingertip definition; contact log)

Trigger: Codex's direct-control study (`.isaac-test-data/work/codex-direct-six/study-20261110-ed60b0fe`) completed 5 of the 6 scenes with
the same B601, physics and assets while bypassing this harness's planner. Replaying its 1819 executed joint targets through `move_pose`
admission (`calibration_bench.py` plan `codex_replay`, cases in `_ops/codex-replay-20261110/cases.json`) showed v0.3.2 refusing 1022 of
them as `ik_failed` (run `generic/deposit_coin/calibration-60ba1361`).

Changed (B601 only; ARX unchanged)
- Arm-link and palm collision spheres are fitted to the manufacturer collision STL files (`tools/build_link_spheres.py`,
  `robot_refined/link-spheres.json`, 1174 spheres of 10-16 mm radius covering every surface sample) instead of 583 spheres of 25 mm that
  filled each link's bounding box. `robots/b601.json` `refined_link_spheres: true`; `--coarse-link-spheres` restores the old set.
  Measured: of 4047 joint states the arm physically occupied in the Codex runs, the old model called 2054 self-colliding (1938 of them
  link3/link6), the new one 7. Replay admission 766 -> 1747 of 1819; `ik_failed` 1022 -> 18 (run `calibration-402f54c0`). The 18 are 14
  low horizontal-wrist poses 8-24 mm above the table and 4 poses where Codex's run recorded a real palm/table contact (294 N).
  The 54 remaining `self_collision_path` refusals come from the existing link3/link5 convex-hull guard, which is unchanged.
- `fingertip_offset_m` 0.0075 -> 0. The manufacturer finger mesh ends at gripper_end local X = 0; the old value put the reported
  fingertip 7.5 mm beyond the real one, so fingertip targets ended up to 7.5 mm higher than asked. Policy-visible text
  (`FINGERTIP_CLAUSE`, press-on-table calibration note) updated; press re-measured in `generic/push_T/calibration-4149ed5b`
  (stops with the reported fingertip 2-3 mm above the table in the tilted bench pose).
- PhysX contact processing is switched on at session start (IsaacLab leaves it off without a ContactSensor, so the host contact log was
  empty under CPU PhysX). Recorded per run in `contact-processing-setting.json`; notification only. Checked: 380k contact entries in
  `calibration-4149ed5b` versus none before.
- Host-only timing of every tool call in `private-tool-timing.jsonl` (wall, simulated and project seconds; never shown to the policy).
- B601 self- and inter-arm path screens prune link pairs by bounding spheres (identical minimum, checked on random poses); one
  admission solve takes 0.064 s median with the new spheres versus 0.057 s with the old ones.

Not done: no LLM run on v0.3.3 yet; the six-scene B601 truth batch has not been rerun (user decision 2026-11-10).

## v0.3.2 — 2026-11-09 (stalled-close false "holding")

Found in the first LLM pilot of v0.3.1 (`generic/arrange_largest_number/formal-9e137b46`, rounds 16 and 20): `grasp_and_verify` reported
`holding` with width estimates 13.3 and 22.9 mm while the object stayed on the table (host physics log: height change 0.0 mm).
Cause: a close that stalls leaves the finger drive target part-way open; when the object escapes during the lift the fingers travel to that
target and stop there. The calibration bench never produced this case (every stalled close there lifted its test piece).

Changed (policy-visible, B601 with the composite tool set only)
- `grasp_and_verify` compares the measured opening with the finger drive target. When the profile has `gripper.unresisted_margin_normalized`
  (B601: 0.01 = 1 mm of finger sum) and the excess is below it, `grip_state` is `empty` with a `grip_state_basis`; the result always carries
  `fingers_resisted` and `finger_excess_over_drive_target_m`. Basis: 154 lifted test pieces (2-75 mm) kept >= 3.2 mm of excess; the two false
  readings had 0.02-0.04 mm; a real hold in the same run had 19.7 mm.
- The `grasp_and_verify` description mentions this case.

Added
- `tools/launch_with_vram_override.py`, `tools/run_lane.sh` (host tools; a lane admitted with a lower VRAM figure records `gpu-admission-override.json`).

Not changed
- `--robot arx_x5` (no margin in its profile: same executor behaviour, so the false reading is possible there), `--toolset classic`.
- Unit tests 17/17.


### v0.3.2 additions — 2026-11-10 (finger/table margin removed, CPU PhysX for B601, RGB-only switch)

Changed (B601 only)
- Planning: the finger collision spheres are no longer checked against the table (`robots/b601.json` `planning.finger_table_radius_m`,
  user decision "no margin"). Before, every fingertip target lower than about 1 cm above the table was refused (`ik_failed:local`).
  All other links and pairs are unchanged. `finger-sphere-calibration.json` records the pair (`finger_table_pair`).
- Physics device: B601 runs use CPU PhysX (`robots/b601.json` `physics.device`). With GPU PhysX the left arm's fingers passed through the
  table with no contact (finger contact point 17 mm below the surface, status `reached`), the right arm was stopped; stage settings of the
  two robots are identical and the result does not depend on test order (calibration-a221b409, -32c944a4, -d85e42bc). With CPU PhysX both
  arms stop at the surface (calibration-a9c25995, -db6b442c). Wall time is the same (150 s vs 146 s for the same plan).
  Garment and fluid layouts still need GPU physics; such runs record that finger/table contact is not reliable.
- `calibration_notes` (policy-visible): the sentence about the 1 cm floor is replaced by the measured press-on-table behaviour.
- Removed dead profile keys `motion.arrival_tolerance_m`, `motion.min_fingertip_above_support_m` (no code read them).

Added
- `--no-depth` (needs `--model-backends disabled`): RGB-only run. No `depth.npz` is published, the packet lists depth under
  `missing_sensors`, the tools `mark_point`, `geometry_query`, `align_plan` are withdrawn, `NO_DEPTH_MANUAL.txt` is appended to the system
  text. The host still records depth privately.
- `--physics-device` (host diagnostic), bench plans `table_contact`, `table_sweep`, `robot_diff` (host diagnostics, no policy).

Validation (no LLM, CPU PhysX, with the changes above): width scan 2-75 mm 48/48 lifted and `holding` (both arms), empty close 40/40
`empty`, pick-and-place 12/12 (xy error 2.3-3.5 mm), wrong-support placement 16/16 released, table press stops at -3.1..-4.0 mm reported
fingertip height on both arms. Numbers equal the GPU calibration of 2026-11-09 within 0.1 mm, so no threshold changed.

## v0.3.1 — 2026-11-09 (B601 calibration release)

Source of every number: `ora-task-compat/robodojo_generic/robots/calibration/b601-sim-20261109.json`
(9 no-LLM bench runs, simulated B601 only; ARX X5 was not calibrated, by user decision, and is unchanged).

Added
- Calibration bench: `launch_formal.py --mode calibration --calibration-plans ... --calibration-arms ...`
  (`calibration_gauges.py`, `calibration_bench.py`, `tools/calibration_summary.py`); `queue_runner.py` job lines may carry `--mode`.

Changed (policy-visible, B601 with the composite tool set only)
- `robots/b601.json`: empty threshold 3.0 -> 1.8 mm, holding threshold 6.0 -> 3.0 mm, `calibrated: true`.
- `grasp_and_verify` waits at least `gripper.read_settle_ticks` (B601: 5) before reading the fingers.
- `grasp_and_verify` / retreat lifts use absolute heights from the start pose (v0.3.0 reached 43 of 50 mm and 61 of 80 mm).
  `lift_achieved_m` is now measured after the hold.
- `grasp_and_verify` returns `object_width_estimate` (finger reading minus 1.2 mm, valid 2-40 mm) when the profile has a width calibration.
- The system text gains the profile's `calibration_notes` (finger reading vs width; fingertip cannot be planned lower than about 1 cm above a support).

Not changed
- `contact_lag_m` (4 mm) was never reached in the bench; contact detection by position lag is unvalidated on B601 (see KNOWN_LIMITATIONS).
- `--toolset classic` text and tools, and everything for `--robot arx_x5`.

## v0.3.0 — 2026-11-09
Defaults changed: `--toolset composite` and protocol notes on. `--toolset classic --no-protocol-notes`
reproduces the v0.2 policy-facing behaviour (manuals and tool list are byte-identical for both robots; verified).

### Fixes that affect results
- **Composite tools rewritten** (`composite_tools.py`, replaces the `harness_v2.py` prototype):
  - `grasp_and_verify` no longer releases a held thin object: it reports `grip_state`
    (holding / thin_or_uncertain / empty) from per-robot thresholds and reopens only on request and only when fully closed.
  - `place_and_release` never opens unless it got above the target and descended to contact or clearance; any other
    failure returns `released=false` with the object still held. Contact = controller stall or a height lag that persists
    after settling (not "any failed step"). Target is the fingertip by default. Release height is measured, not derived.
  - Composites call the underlying tools directly (no retry wrapper inside composites).
  - IK retry is limited to single-arm world translations ≤ 12 cm; a failed or shortened move skips the rest of that round.
  - Gripper no-op only after a command that actually executed; reach_map quota counts successes only.
  - `action_query` / `action_cancel` removed from the composite surface; notes are generated from the real tool list.
- **Run loop** (`formal_worker.py`): a crash still reads the original evaluation; the tool calls of a model call that was
  in flight when the 3600 s budget ended are executed (they were discarded); host/provider waits (capacity back-off,
  voided CLI attempts, model-load lock, GPU-memory waits) are logged in `budget-credits.jsonl` and not charged to the
  policy's time; a failed CLI start is retried once; the recorder is flushed every round; tool errors report whether
  physics advanced.
- **scene_truth**: functional points with a `base_link` (buttons, toaster lever, laptop hinge) are expressed in that
  link's frame, as the original evaluator does; fixed geometry objects have poses (USD fallback).
- **ARX X5 + SAM3 / Contact-GraspNet** now works: the grasp backend is chosen by the robot profile (X5 fused top-down
  family for ARX, B601 oblique family for B601).
- **GPU-memory admission** in the launcher (per-robot need from the profile; waits, then refuses with exit code 3).

### Structure
- **Version control**: `work/` is a git repository (whitelist `.gitignore`); every run records `harness_release` and
  `harness_commit` (+dirty flag) in `config.json` and the trial report.
- **Robot profiles** (`robot_profile.py`, `robots/*.json`): controlled frame, fingertip/pad offsets, gripper thresholds,
  resources, public design bundle, manual sentences. Cross-checked against ORA's embodiment descriptor at start
  (`robot-profile.json`). Manuals are templates with `{{TOKENS}}`; the string-replacement hack is gone.
- **Toolset flag**: `--toolset classic|composite` (`--harness v1|v2` kept as an alias).
- **Operations tools** in `ora-task-compat/tools/` (state in the data container `_ops/`, not /tmp): `queue_runner.py`
  (profile-driven lanes, VRAM gate, re-queue on refusal, circuit breaker), `finalize_runs.sh`, `render_review_video.py`,
  `delete_motion_frames.py`, `slim_run.py` (lossless / lean retention tiers), `run_replay.py`, `ora_viewer_export.py`.
- **B601 adaptation checklist** rewritten from the code (`ora-b601-pickup/ADAPTATION_CHECKLIST.md`).
- Acceptance (no LLM): `--mode acceptance`; CPU unit tests `test_composite.py` (13).

### Acceptance evidence (no LLM, 2026-11-09)
- CPU unit tests: `test_composite.py` 14/14.
- ARX X5 `arrange_largest_number` s29 with SAM3 + Contact-GraspNet isolated: all checks pass; both arms get grasp candidates
  from the X5 fused backend; pick-and-place 8.8 mm (`generic/arrange_largest_number/acceptance-55a59c64`).
- ARX X5 `play_tic_tac_toe` s23: ring placed 0.2 mm from the cell centre with the gentle carry; end_turn makes the opponent move
  (285 mm) (`generic/play_tic_tac_toe/acceptance-5d9f03d2`). The same script with one long move_to dropped the ring in transit.
- B601 `plug_in_charger` s41: all checks pass with a 20° tilted reach-map orientation; empty-close reads 1.2 mm
  (`generic/plug_in_charger/acceptance-915aeedd`).
- Not yet exercised with an LLM policy: every v0.3 change. First formal batch should start with a 2–3 run pilot.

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
