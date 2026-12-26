# Zoetic Robotic Harness changelog

Historical entries describe the settings in effect at each release. References to internal reviews and experiment archives are provenance notes. Those materials are outside this source distribution. Project decisions quoted below have been translated into English.

## ZRH v0.6.1 workspace update — 2026-12-01

### Action attribution, calibration notes, and evaluation labels

- **M05 Tools, M06 Action channel, M13 Audit.** `ActionChannel.track_invocation` follows nested calls. The host records every issued `action_id` for top-level tools and `run_program` subcalls in `private-tool-lineage.json` and `program-runs/<pid>/record.json`. `collection_run.action_origins()` merges this ledger with public receipts. This retains intermediate IDs through multi-window `recover_pose`, `clear_way_home` detours, and fallback retries. Atomic motion and model responses stay unchanged. The changes span `formal_execution.py`, `formal_tools.py`, `program_tools.py`, `formal_worker.py`, `composite_tools.py`, and `collection_run.py`.
- Legacy `Composite.carry_to`, `Composite.place_and_release`, and `run_end_turn` now record missing `stages`.
- **M02 Model access.** `formal_cli.py` preserves `robots/b601.json` calibration notes by default and suppresses them under `--clean`.
- **M11 Host evaluation and M14 Reporting.** `robodojo_generic/collection_v1.py` matched the v2.0.0 implementation byte for byte. Reports retain the measurements and identify AI or automated assessments separately from human video review.

## ZRH v0.6.1 workspace update — 2026-11-30

### Egg tray contact capture and review

- M10 fixed B601 CUDA joint limits and coordinate readback. CPU and CUDA use the same shell, tray, and finger corrections.
- M11 writes native contacts in bounded batches and separates source steps from callback delivery. It checks same-step visible geometry, distinct slots, support, release, withdrawal, and lid position. Noise calibration is specific to the device and finger configuration.
- M13 chunks and verifies three-camera action frames, supports interrupted transfers, and preserves the original bytes of attachments hashed by the observation contract.
- M14 provides a separate host review CLI. Each event ID resolves to a seven-step numerical window, verified camera references, and timing differences.
- The internal November 30 egg-tray handoff recorded review scope, version timings, CPU/CUDA compression differences, and supporting evidence.

## v0.6.1 — 2026-11-30

### Contact deduplication across 22 tasks and shared motion primitives

These changes cover sensor-only, spatial-coordinate, full-feasibility, and clean configurations at run, round, and request level.

- **M01 Run management.** `HARNESS_VERSION` now distinguishes 0.6.1 from 0.6.0 (`06643ef`). The earlier version lacked non-arm contact records and triggers a specific rejection in `stack_evaluation.py`.
- **M09 Robot integration, M10 Simulation, M11 Host evaluation.** `drive_diagnostics.py`, `stack_evaluation.py`, `backend_isaac.py`, and `formal_execution.py` retain the per-step `get_contact_report()` archive (`source-contacts.jsonl.gz`) and callback clock. Flush object and gripper streams before scoring. Prefer the complete source-step archive.
  - `SUBJECT_PATHS` adds `stack_blocks_random`, `stack_blocks_by_language`, `stack_bowls_random`, `classify_objects`, `insert_tubes`, `hang_mugs`, `hang_mugs_random`, and `push_T` alongside `stack_blocks`, `stack_bowls`, `deposit_coin`, and `play_Xylophone`.
  - For other tasks and multi-mesh scenes such as `fasten_screws`, filter unlabeled background and distractor contacts against the static table. Keep every arm contact and non-arm pairs with nonzero impulse or minimum separation ≤ 0.0015 m. Discard distant speculative zero-impulse pairs. The host diagnostics and `contact-coverage.json` track `filtered`, `dropped_speculative_zero_impulse`, and `deduped_to_source_buffer` under `contact_filter`.
  - Avoid duplicate 250 Hz serialization. With an active source buffer, `physics.jsonl.gz` retains only arm contacts for stop diagnostics, `summarize.py`, `press_replay.py`, and `private_marker.py`. Other contacts go to the source archive once. Fall back to the physics stream when `sample_buffer` is unavailable.
- **M03 Coordination and M05 Tools.** `PrimitiveDispatch` unifies shared behavior across `atomic` and `legacy_composite`. Atomic mode removes `grasp_and_verify`, `carry_to`, `place_and_release`, and `surface_pinch` from the host interface and mounts `/public/lib/skills.py` read-only.
  1. An identical `set_gripper` command without intervening movement reports measured `no_op`. Incomplete opening can still retry.
  2. `reach_map` caches queries per state and enforces `REACH_PER_STATE_FAST` or `REACH_PER_STATE`.
  3. `recover_pose` supports forearm roll detours (`clear_way_home`), `RECOVER_WINDOWS = 3`, and `recover_cost` estimates.
  4. `move_pose` and `move_to` set `interrupt_round` after partial or blocked `line_*` motion or planning failure. Shorter retries use `DEGRADE_FRACTIONS` where applicable.
  5. `formal_worker.py` and `program_tools.py` use the composite or primitive dispatcher to skip later open-loop motions and premature `finish_episode` calls. A `run_program` script controls its own continuation and clears the flag on exit.
  6. Inside `run_program`, `end_turn` flushes deferred observations before reading `observation_id` when `_lazy_publish_depth == 1`, matching `Composite.end_turn`.
- Atomic definitions in `program_tools.py` now say “check execution_status before continuing”. Its status summary lists `ok`, `execution_status`, `failure_code`, and `action_state`. The advice registry was synchronized. `composite_tools.py` adds “Repeating an identical gripper command with no motion in between is a no_op.” Legacy wording stays unchanged.
- **M12 Bench checks and M13 Audit.** `private_marker.py` and `formal_worker.py` close diagnostic compression streams before scanning, verify archives in chunks, and fail if the host-private positive control cannot be read.

Source fingerprints changed. Regenerate formal CLI, mechanism, and acceptance proofs with the native CLI and simulator.

## v0.6.0 — 2026-11-29

The original harness gained separate atomic and composite skill modes. The independent v2 rewrite was developed under `work/zoetic-v2/` as `zoetic-v2.0.0`.

### Performance

- M04/M06/M09 added `capture_rgb_only_steps(render=True)` and in-memory lossless WebP verification in `camera_adapter.py` and `formal_execution.py`. This avoids repeated depth, normal, and segmentation renders and synchronous verification through `fuse2fs`.
- M10 disabled 20 Hz `idle_pump` rendering during headless model waits. GUI refresh remains enabled. The RoboDojo session reuses a journal stream per action and flushes at the end instead of reopening it at 250 Hz.
- M09/M10 filtered non-arm contacts early in zero-threshold reporting, reduced repeated `fasten_screws` collider warnings, and added `process_exit_fast_teardown` after flushing evidence, evaluation, and video streams. Kernel cleanup avoided a 45-second hang unloading `omni.syntheticdata.plugin` while `SimulationApp.close()` held the GIL.
- M14 parallelized decoding and resizing in `render_review_video.py` and used one `ffmpeg -f image2pipe` pipeline without temporary PNG files.
- M13 keeps `prev_hash` in memory after reading the audit tail once and batches `fsync`. M09/M01 reuse `shared-cache/start_gate` and `graphics-readback` probes and cache `fingerprint()` per robot and process.

### Storage, accounting, and evaluation

- `isaac_storage.py`, `memory_modes.py`, `adapter.py`, and `queue_runner.py` use temporary files and `os.replace` to prevent stale JSON tails when `fuse2fs 1.47.2` ignores `O_TRUNC`.
- M02/M03 count elapsed model time with `time.monotonic()` even on script OOM (exit 137 or an increased cgroup `oom_kill` count) or `session_budget_exhausted`. Restore `public/work/` and `public/memory/` from the round-start snapshot before retrying.
- M05/M06 use `selectors` for concurrent nonblocking pipe I/O to prevent deadlocks beyond 64 KiB of output. Programs and composite steps publish frames on explicit observation requests or at sequence end.
- M12 host acceptance with `--model-backends disabled` no longer triggers `tool_disabled`.
- M11/M14 fixed the missing `not crossed` check for basket-wall crossings in `classify_objects` and added physical evaluation columns for five tasks in `comparison_table.py`.
- M01/M08 extended fingerprint coverage, reject missing URDFs in `robot_design`, and corrected the import path in `verify_against_ora()`.

### Skill modes and archive

- `--skill-mode` defaults to `atomic` on the CLI. Older tests without the field use `legacy_composite`. Both `config.json` and `manifest.json` record the setting.
- The original atomic split replaced five host tools (`grasp_and_lift`, `place_and_release`, `align_above`, `push_linear`, `press_and_retract`) with a read-only `/public/lib/skills.py`. Models can inspect and adapt the functions or call primitives through `run_python`.
- Legacy mode retained those tools for comparisons. For `place_and_release`, a descending stall only permits release when link3/link5 `_hull_clearance > 0.0005 m`. The `lost()` monitor checks `state0 != 'empty'` and `finger_excess_over_drive_target_m` for thin and wide objects.
- M01–M14 moved `run_access.py` and `executor.py` into `ora-codex-cli/runtime/`, retaining `b601-vision-control/HARNESS_RULES.txt` and `ora-b601-pickup/robot/`. Removing the unused `vial-model-env/` freed 1.16 GB. Historical scripts and directories went to `.isaac-test-data/work/_legacy-code-archive-20261129/`.
- Offline tests passed for `robodojo_generic` (624 passed, one skipped), `ora-codex-cli` (9), and `zoetic-v2` (30). Regenerate acceptance, mechanism, and qualification proofs for the new fingerprint.

## v0.5.3 — 2026-11-29 (xylophone repair back to its tested layouts)

Simulation and robot integration (M10) `xylophone_contact_physics.py`, `contact_repairs.py`. First simulator check of the v0.5.1 asset-based
selection (host checks without a model, `_ops/retest14-20261129/shortcheck-*.log`):

- arrange_largest_number seed 0 layout 17, fill_egg_holder seed 0 layout 3, sweep_blocks seed 0 layout 10 (all newly
  covered, never tested before): repair applied (1, 6, 2 corrections), scene started. fill_egg_holder has no settle gate.
- play_Xylophone seed 0 layout 5: with the repair the mallet turned 44.6 deg on its stand in the settle window and the
  start check refused the layout (acceptance-a3955bc1). Same layout with the repair switched off for one host check:
  5.2 deg, start accepted (acceptance-fa1ba13a). Tested pair seed 1 layout 10 with the repair: 10.1 deg, accepted.
- So the xylophone repair applies again only on the tested pairs (seed 0 layout 11, seed 1 layout 10), with the asset
  check of v0.5.1 kept; other layouts run unrepaired and `task-contact-physics.json` says why. The other five tasks
  keep the asset-based selection.
- The acceptance scenario itself ends with `tool_disabled` when started with `--model-backends disabled`; not fixed,
  the checks above only used scene start, settle readings and the repair record.

Tests 605 passed, 1 skipped. Source fingerprint changed: proofs redone on this version.

## v0.5.2 — 2026-11-29 (B601 session starts without the early vial asset)

Simulation and robot integration (M09/M10) `ora-b601-pickup/session.py`. The 2026-11-29 cleanup (user instruction) removed
`ora-b601-pickup/scene-assets/` from the data container; the B601 session still hashed
`production-vial-v3.usdc` for the source manifest at every start and failed (mechanism-e1b97806). RoboDojo scenes never
load that file. The manifest now records `sha256: null, present: false` when it is absent. Source fingerprint changed:
proofs made on v0.5.1 are stale; redone on this version (see COORDINATION 2026-11-29).

## v0.5.1 — 2026-11-29 (contact repairs are selected by the assets in the scene, not by layout number)

The project switched from checking layout numbers to identifying the object actually present in the scene. Simulation and robot integration (M10)
`contact_repairs.py`, `xylophone_contact_physics.py`, `digit_contact_physics.py`; `adapter.py` passes the reason on.
Still B601 and CPU physics only. Tests only; not run on the simulator. Proofs made on v0.5.0 are stale.

- A repair now applies when the loaded scene holds the asset it was made for: same model of the category, same USD
  file (SHA-256), unit scale; for the egg scene also the checked masses, materials, labels and holder
  (`_cross_layout_egg_holder`, now used for every layout except 26, which keeps its tested holder path); for the
  buttons two SpringButton model 2 and one model 3 with the checked files; for the xylophone the checked mallet and
  instrument at their layout masses. The table of layout numbers (`LAYOUTS`) is gone as a switch.
- The layouts a repair was tested on are kept (`TESTED_LAYOUTS`, `TESTED_PAIRS`, xylophone `LAYOUTS`) only for the record:
  `task-contact-physics.json` has `tested_on_this_eval_seed_and_layout` and, when it applied elsewhere, the note
  "applied; the repair was not tested on this evaluation seed and layout". A scene that is not the checked one is left
  as it is, with the reason in the note, instead of the run failing.
- The digit repair follows the asset (category "number", model 13), whatever its instance number; before it matched
  the one name `number_13_3`.
- What this changes, counted offline over all published layouts of the three evaluation seeds (asset files hashed,
  nothing simulated): arrange_largest_number 9 of 90 layouts hold the digit 3 asset (1 tested before); fill_egg_holder
  195 of 195 (5 tested); sweep_blocks 165 of 165 (6 tested); play_Xylophone 165 of 165 (2 tested); insert_tubes 165
  and press_by_number 195 were already all covered. Runs on the newly covered layouts get different physics than the
  same layouts had in v0.5.0 and earlier: do not pair them across this version.
- `test_contact_repairs.py` rewritten (11 tests), including one that checks the hashes in the tables against the asset
  library. Suite: 605 passed, 1 skipped.

## v0.5.0 — 2026-11-29 (the uncommitted work of 19–20 November reviewed, fixed and committed)

On November 29 the user requested a complete repair starting with the first item, followed by testing. Everything Codex wrote in the working tree while running the
22-task physics experiments (14 changed files, 31 new) and the 11-09 local-policy prototype is now in the repository.
Source fingerprints changed: every qualification, models and mechanism proof made before this version is stale.
Not run on the simulator in this version; tests only.

- Simulation and robot integration (M10) contact repairs, new: `contact_repairs.py` (entry `for_config`, table `LAYOUTS`), `task_visible_solids.py`,
  `button_press_physics.py`, `digit_contact_physics.py`, `egg_contact_physics.py`, `egg_finger_contact.py`,
  `egg_tray_contact.py` (+ two profile JSON files), `sweep_contact_physics.py`, `tube_contact_physics.py`,
  `xylophone_contact_physics.py`, `bottle_cavity.py`, `liquid_cuda_runtime.py`, `opponent_trajectory.py`.
  B601 on CPU physics only, and only for the listed layouts.
- Simulation and robot integration (M10), fix from the review: `task-contact-physics.json` is now written at every reset of a task that has a
  repair entry, also when nothing was repaired (`contact_repairs.status`, `reset_record`; `adapter.py`). It says
  `applied`, the reason, the evaluation seed and the loaded layout. Before, a skipped repair left no record: e.g.
  `arrange_largest_number` layout 29 at evaluation seeds 1 and 2 holds no `number_13_3`, the wrapper was installed and
  nothing said that nothing was repaired. The xylophone gate treats a missing `robot` key as B601, like the other gate.
- Scheduling (M01) `launch_formal.py`: `--eval-seed 0|1|2` (published evaluation layout folder), `layout_sha256` in `config.json`;
  the free-space floor comes from `ISAAC_TEST_FREE_FLOOR_GIB` (default 8, never below 3) (`isaac_storage.py`).
- Observations and tools (M04/M05): `organize_table_scope.py` (task scope = four placements, user 2026-11-20; the instruction the
  model reads for `organize_table` is the one recorded in `task-instruction.json`); `truth_tools.py` publishes the
  full-information export by temp file + rename and marks an unspecified centre of mass; `workstation.py` reports no
  table plane for the conveyor task.
- Execution (M06) `formal_execution.py`: raw action frames are stored as lossless WebP and decoded back before the timeline
  refers to them. `mechanism_checks.py`: the 25 mm probe goes down when up does not fit the workspace; only labelled
  `block_N` bodies are probed; free-space moves are marked as such.
- Recording and checks (M11) host physical readouts, new: `mug_evaluation.py`, `tube_evaluation.py`, `liquid_evaluation.py`,
  `stacking_toy_evaluation.py`, `pen_holder_evaluation.py`, `classify_evaluation.py`, `stack_evaluation.py`; called from
  `backend_isaac_scoring.py` into `private-offline-evaluation.json` (`physical_task_readout`), never shown to the model.
  A failing evaluator is recorded as `available: False`, not as a pass.
- Recording and checks (M14) `tools/comparison_table.py` (analysis sub-agent, checked and merged): rows carry `eval_seed`; the layout
  cell reads e.g. "10 (eval seed 1)". Before, the same layout number at two evaluation seeds looked like one scene.
- Recording and checks (M13) `storage_maintenance.py`: never walks into `private-cli-home*`.
- Model (M02) `local_policy/` (prototype of 11-09, analysis sub-agent, checked and merged): ported to the backend interface
  (`session.backend`), `policy_call` takes the two newer arguments (a real run would have raised TypeError), `place`
  reads `gripper_opened` (it read `released`, gone since v0.4.22, so every place would have been reported as failed).
  7 offline tests pass. Still never run on the simulator or with a real model; see KNOWN_LIMITATIONS.
- `physics_device_bench/` (bench scripts of another session) committed as they are; not reviewed, not run.
- Tests: `test_backend_step2.py` allows the one clock read of `stack_evaluation.py` (host-private, backend side);
  `test_backend_step7.py` pin of the scoring class updated for the physical readouts; `test_v0432.py` follows
  `ensure_storage()`. New: `test_contact_repairs.py` (+2), six `test_*_evaluation.py`, `test_comparison_table.py` (+1).
- ORA (separate repository, committed there): Codex's nine patched files (evaluation seed 0–2, `hang_mugs_random`,
  WebP frames, public gripper feedback) plus the fixes of this review: `RobodojoSession.public_feedback_contract()`
  now exists on the base class (three closure tests refused the undeclared helper), tests follow the configurable
  evaluation seed and the one admitted task without a reviewed contract.

## v0.4.51 — 2026-11-17 (receipts give the numbers; the host does not pronounce on them)

On November 17 the user requested precise measurements or estimates in receipts instead of threshold labels such as
“within 10 mm”. The model decides whether to accept or adjust. Existing keys and status values stay. What is executed, retried
or refused is unchanged. Only the robot's own readings and the host's own plan are used.

- Execution (M06, M07) `line_motion.py`: the 10 mm comparison of v0.4.50 is gone (`OFF_SEGMENT_TOLERANCE_M`,
  `off_segment_tolerance_m`, "stayed within 10 mm"). The measured half of the note is the number
  ("measured largest distance of the hand from the requested segment: 14.087 mm", or "... : not measured"), with
  `measured_max_off_segment_source`. The receipt's numbers are no longer rounded (off-segment distance, stream
  fraction, tracking lag, joint margins, planned fraction, dip).
- Observations and tools (M05) `composite_tools.py`, `pinch_tools.py`, `program_tools.py` (analysis sub-agent, checked and merged):
  carry_to, grasp_and_verify, place_and_release, recover, set_gripper and surface_pinch report the measured or
  estimated number wherever they gave a verdict alone (distance left, travelled distance, orientation change, finger
  sums, lift requested minus achieved, computed width even when outside the valid range, measured point and finger gap
  on every abort, the thresholds the host uses as plain numbers), each with a `_source` key (measured from which
  reading / estimated / planned) or 'unknown'. Lengths that were rounded to 0.1 mm carry 1 µm. Sentences state numbers
  ("carry_to finished its move X mm from position_m (accept_error_m Y mm)" instead of "... outside the accepted Y mm").
  The reach_map remark "a margin under about 0.3 rad leaves little room ..." is removed. The one-line summary of an
  in-program call (`_brief`) carries these numbers and, for primitive moves, each arm's position and rotation error.
- Sentences and keys the model reads changed; the full list is in the reply to the user of 2026-11-17 and in the
  sub-agent report kept in internal review 20261117-claude-v0.4.51.
- Left: `reached` / `not_reached` of primitive receipts come from thresholds inside ORA that are not in the receipt
  (the errors are); align_plan / reach_map `admitted` have no margin to report (the IK call returns success or failure).
- Tests: `test_v0451_s4.py` (21); deliberate changes in `test_v0450_s2.py`, `test_v0429.py`, `test_v0450_s1.py`.

## v0.4.50 — 2026-11-17 (the Codex review of v0.4.49: eight findings kept open, three new ones; default model)

Codex reviewed main c90bed9 in two internal reports on 2026-11-17 (v0.4.49). Of the fourteen findings of the review before, six
were closed (04, 09, 10, 12, 13, 14) and eight kept open; three more were found. All eleven are changed here. Items 05,
06, 07, 08, 11, 03 and the comparison table were worked out by three analysis sub-agents in private copies and checked
and merged by the main session. No task run with a model was made on this version when this was written.

- Recording and checks (M13) `tools/run_ledger.py` — **02, two more ways to lose a ledger, and the folder regression of v0.4.46.**
  (a) `event_lines`: an audit stream whose last line was cut off was read as no events (jsonl() gives [] on one bad
  line), so 2 requests became 0; complete lines are kept now, the bad ones counted (`audit_stream_unreadable_lines`,
  check `every_audit_line_readable`). (b) `audit_source` also asks the calls that were started (`model-attempts.json`)
  and the ledger already there: a run whose only call never returned and whose audit folder was archived used to be
  rebuilt as 0 calls, exit 0; it is refused with exit 3 now. A fresh run whose first call wrote nothing still gets its
  empty ledger. (c) `WouldLoseRecords`: a build that holds fewer model calls or requests than the existing ledger is not
  put in place (exit 3; `--replace-smaller` says otherwise). (d) `publish`/`owned`: v0.4.46 moved the whole target
  folder aside and removed it, with any file somebody else had put there; only `index.json`, `round-NNNN.json` and
  `texts/` are replaced now and a failure half-way puts them back. (e) `summary_tokens`: usage that the call's own
  summary marks incomplete (`complete_by_field`) is a lower bound, in calls outside the rounds too.
- Recording and checks (M13, M14) `tools/run_ledger.py` (`summary_from_call_records`), `tools/run_replay.py` (`token_cost`) —
  **03.** The recovery summary says per field the known sum and whether it is a lower bound (five slimmed runs, six
  calls, eight requests without input numbers). The replay page shows the whole-run total when the ledger has it and
  says which scope it shows (sweep_blocks/formal-04027fb9 on a rebuilt ledger: 10,592,627 against 9,587,220 for the
  returned rounds; the ledger on disk is the old one and was not rebuilt).
- Scheduling (M03) `formal_worker.py` — **05.** An error on the way out (the offline evaluation failing to save, before or
  after it closed) left both pass fields true with exit 1 and `run_error`. The error branch clears `passed`, and only a
  run that reached the end with code 0 and no error can be written as passed.
- Observations and tools (M05) `composite_tools.py` (`moved`), `formal_tools.py`; Recording and checks (M12, M13) `calibration_bench.py`,
  `tools/experience_extract.py` — **06.** A step count of 'unknown' (physics clock unreadable) was compared with 0 and
  raised, so the model lost the failed action's id and state through the composite gripper tools; five places use
  `moved()` now. A clock that cannot be read inside the tool audit no longer loses the audit line (`sim_s: unknown`);
  a clock that cannot be read when a tool call starts no longer stops the tool before the action channel.
  One sentence the model can read is new: "<tool> failed planning (<code>); a shorter retry failed and whether it
  moved is unknown".
- Recording and checks (M11) `backend_isaac_scoring.py` (`without_arms_home`) — **07.** The second reading evaluated members the
  original rules skip by short-circuit (and an `update_object_state` among them rewrote the stored pose a later
  `is_lift` reads): a 40 mm lift read as not met. It follows `check_once` order now, reads no member the original would
  skip, never evaluates a condition that writes stored state, and stops at the first group that does not hold (later
  groups: `not_reached`). The original score is untouched. Class-text pin in `test_backend_step7.py` updated on purpose.
- Execution (M06, M07) `line_motion.py` (`off_segment_m`, `measured_note`, `OFF_SEGMENT_TOLERANCE_M`) — **08.** The receipt
  said "hand kept on the straight segment" from the plan alone; on the GPU bench 16 of 67 such receipts had a measured
  hand position more than 10 mm from the requested segment. The receipt now has `planned_path`,
  `measured_max_off_segment_m` (from the robot's own end-effector reading on every tick, or 'unknown') and
  `off_segment_tolerance_m`; the note says the plan and the measurement apart. **Sentences the model reads changed**
  (listed in the reply to the user of 2026-11-17).
- Recording and checks (M13) `tools/experience_records.py`, `tools/experience_cards.py` — **11.** Whether the model was given a
  value is decided from what was sent afterwards (`to_model`: sent / not_sent / not_known, with where it was found): a
  field the program returned in its own result counts as given (35 sub-calls, 68 fields in the nine runs of
  v0.4.38/v0.4.39), and results of a last round after which no model input was sent are labelled
  `after_last_model_input` (11 top-level calls, 18 sub-calls). Reads `ledger/`, `public/history`, `model-attempts.json`;
  no `private-*` file. Records already on disk were not rebuilt.
- Recording and checks (M14) `tools/comparison_table.py` — reads are counted when they returned with success, `scene_read` and
  `scene_read_all` apart, refused or failed attempts apart, calls inside programs included; a `model` column, and a
  group name carries ", model <name>" for every model other than gpt-6-astra (older group names unchanged).
- Scheduling (M01, M12) `qualify_formal.py`, `qualify_models.py`, `launch_formal.py` — **01.** The native proof reads the
  public design of the robot it was asked for (it read B601's whatever `--robot` said) and records it (`robot_design`);
  a strict start refuses a proof that read another robot's design. The SAM3 and Contact-GraspNet proof records
  `grasp_candidates_compiled_for: b601`; a strict ARX X5 start with those two models on is refused as not verified.
- Recording and checks (M13) `storage_maintenance.py` (`resolve`) — a packed member is a find only when the archive is there and
  holds it (`readable`, `archive_exists`, `member_in_archive`); exit 1 otherwise.
- Scheduling (M01) `launch_formal.py` — **the default of `--model` is `gpt-6.2-astra`** (user 2026-11-17: "approved"); it was
  `gpt-6-astra` until v0.4.49; name it to pair with older runs.
- Tests: `test_v0450_ledger.py` (9), `test_v0450_host.py` (7), `test_v0450_s1.py` (10), `test_v0450_s2.py` (11),
  `test_v0450_s3.py` (10); deliberate changes in `test_v0446.py`, `test_v0448.py`, `test_v0422.py`,
  `test_backend_step7.py`. Fingerprinted sources changed: the proofs of v0.4.49 are stale.

## v0.4.49 — 2026-11-17 (the interface self-test could not see a move that reached)

Found by the first strict self-test with a model (`push_T/smoke-875a9575`, v0.4.48, gpt-6.2-astra, no admission
waiver): the start was admitted on the two new proofs and all tools were called, but the run was written as not passed
(`a_move_returned_with_success_and_its_own_result_says_reached` false) although its `move_pose` had reached
(`action-results/action-773dcee6…json`: `execution_status: reached`).

- Scheduling (M03) `round_rules.py` (`execution_status`): the check added in v0.4.46 read the status at the top level and
  under `result`. A tool that goes through the action channel in a task run returns it under
  `action_result` -> `result`. All three shapes are read now. The v0.4.46 tests had used made-up rows; `test_v0449.py`
  (3) uses the keys of the real result. No strict self-test could have passed on v0.4.46 to v0.4.48.
- Fingerprinted source changed: the proofs made on v0.4.48 (`push_T/qualification-feec69ea`, `push_T/models-afb4738e`)
  are stale and were made again on this version.

## v0.4.48 — 2026-11-17 (policy model gpt-6.2-astra)

User 2026-11-17: "use the new model gpt-astra-6.2" for the requalification and the strict short interface check. The name the
Codex CLI (0.169.0-alpha.11.1) lists is `gpt-6.2-astra`.

- Model (M02) `ora-codex-cli/runtime/native_codex.py` (`MODELS`), `providers.py`, `model_catalog.json`;
  Scheduling (M01) `robodojo_generic/formal_cli.py`, `launch_formal.py` (`--model`): `gpt-6.2-astra` is an allowed policy
  model. Its catalog entry is the one in the CLI's own model list of this machine (`~/.codex/models_cache.json`, fetched
  2026-11-17), copied unchanged: shell `unified_exec` like `gpt-6.1-sol`, efforts low to ultra, context window 272,000.
  **The default of `--model` is still `gpt-6-astra`**; whether the new model becomes the default is the user's decision.
- Scheduling (M01) / Recording and checks (M12) `qualify_formal.py`, `launch_formal.py`: the native-tool proof wrote
  `model: gpt-6-astra` whatever model made it. It now writes the model of its own request, and a strict start refuses a
  proof made with another model ("qualification was made with model X; this run uses Y"). The SAM3 and Contact-GraspNet
  proof has no policy model and is not compared. Runs started with `--waive-admission` are not affected.
- Tests: `test_v0448.py` (4), one pin in `test_v0446.py`. Fingerprinted sources changed: earlier proofs are stale.

## v0.4.47 — 2026-11-17 (a run that opens spatial information always carries spatial guidance)

The November 17 comparison was designed to measure the benefit of spatial information. The user approved automatic
first-level guidance when spatial information is open.

- Scheduling (M01) `launch_formal.py`, Observations and tools (M05) `spatial_guidance.py` (`level_for_launch`, `OPEN_COORDINATES_DEFAULT`):
  a task run with a model (`--mode smoke|formal`) started with `--privileged-scene-info` (coordinates-open mode; the
  full-information feasibility test needs the same switch) and no `--spatial-guidance` now gets level `first`. A named
  level stands (`--spatial-guidance pointer`). Sensors-only runs are unchanged (off unless named); checks without a model
  are unchanged. `config.json` gains `spatial_guidance_set_by`: `command_line` or `default_with_open_coordinates`.
- The paragraph the model reads is the one of v0.4.40 (the user's wording), unchanged. Nothing is held and no tool is
  added: the host still does not make the model call `scene_read`; the comparison table lists how often it did.
- There is no switch that turns the guidance off in a coordinates-open run. Coordinates-open task runs of v0.4.40 to
  v0.4.46 started without `--spatial-guidance` had none; the nine runs of batch space3-r2 (v0.4.38/v0.4.39) had none
  either. Name this when such runs are put next to later ones.
- Tests: `test_v0447.py` (6), one pin in `test_v0440.py`. No task run with a model was made on this version.

## v0.4.46 — 2026-11-17 (the fourteen findings of the Codex review of v0.4.45)

Codex review of main d902c30 (internal review 20261117-codex-Zoetic-v0.4.45): 2 findings that block a
strict start or can damage an existing ledger, 11 that change what a task run is read as, 1 about test fixtures. All
fourteen were reproduced and are changed here. No task run with a model was made on this version.

- Scheduling (M01) / Recording and checks (M12) `formal_cli.py` (`proof_covers`, `fingerprint_scope`), `launch_formal.py`,
  `qualify_formal.py`, `qualify_models.py`, `formal_worker.py` — **01**: the admission proofs carry the fingerprint of
  every robot (885 files here), the launcher compared it for equality with the selected robot's (B601 882, ARX X5 852),
  so both strict entries refused their own proofs. A proof is now valid for a robot when every file of that robot's set
  is in it with the same hash, the rest belongs to the all-robot set, and the proof does not name another single robot.
  Proofs and reports write `fingerprint_scope` (format, robot, number of files). Checked on the real file sets: an
  all-robot proof is accepted for both robots, an ARX X5 proof is refused for B601, a changed B601 asset refuses B601
  and not ARX X5. Not done: a new qualification of both robots through the real entry (it calls the model).
- Recording and checks (M13) `tools/run_ledger.py` — **02**: building the ledger of a run whose audit stream is gone (lean tier)
  raises `SourceMissing` before anything is written; an existing ledger is kept; the command leaves with 3. A build is
  written into a folder beside the target and put in place only when complete. `--summary-from-calls` gives what
  `calls/NNN.json` still say (rounds, requests, tokens) as `recovered-summary.json`, request detail "unknown". The
  command leaves with 2 when a check of a built ledger is false (was always 0). Checked on
  `sweep_blocks/formal-925c5f0b` (slimmed, ledger with 41 requests): exit 3, file hash unchanged, summary 4 rounds and
  41 requests.
- Recording and checks (M13, M14) `tools/run_ledger.py`, `tools/comparison_table.py` — **03**: `totals.whole_task_run` adds the
  model calls that never became a round to the rounds that returned; the comparison table uses it (`cost.scope`,
  `cost.returned_rounds_only`). `sweep_blocks/formal-04027fb9` rebuilt into a check folder: 81 requests, 10,548,238
  input and 44,389 output tokens (returned rounds: 77, 9,549,044, 38,176). Existing ledgers are not rewritten; a row
  from an older ledger says its cost covers the returned rounds only.
- Scheduling (M03) `round_rules.py` (`smoke_checks`), `formal_worker.py` — **04**: the interface self-test (`--mode smoke`)
  needs observe, compute and finish_episode each returned with success, a move returned with success whose own result
  says reached, the declaration file written, and the run stopped by it (was: the names of the tools called, and any
  reached action). **05**: both pass fields and the exit code are settled after the closing checks; a private-marker
  check that fails or raises gives `harness_checks_passed` false and exit 2 (was true and 0).
- Execution (M06) `formal_execution.py` — **06**: the first read of the physics clock and the schema lookup are inside the
  guarded part; when they fail the action ends as `failed` with a terminal state and the channel is free again.
- Recording and checks (M11) `backend_isaac_scoring.py` — **07**: the second reading (`task_sentence_readout`) no longer
  evaluates a movement condition (`is_moved`, `is_not_moved`, `is_functional_point_moved`, `is_joint_position_change`)
  a second time: those compare with a pose stored at their previous evaluation, which the last tick had already moved.
  The manager's own result from the newest tick is used; a condition it did not evaluate on that tick is "not known".
  Lists are read in three values with the manager's either-or / all-of rules. Arms-home as one side of an either-or
  whose other side does not hold is "not known" and no longer listed as not held; `not_known_because` is empty when
  the reading is "not held" (what could not be read is under `other_parts_not_known`). The original reward is not
  touched. Files written by v0.4.44/v0.4.45 keep their reading; no task run with a model was made on those versions.
- Execution (M06, M07) `line_motion.py` — **08**: the receipt sentence follows the path taken (`HAND_PATH`, new field
  `hand_path`). On the joint-space paths it used to say "hand kept on the straight segment between start and target";
  it now says the hand did not stay on that segment. **This is text a model reads**; the sentences are in the report to
  the user of 2026-11-17. **09**: a wrist detour refused for the other arm records the two arms' links and their
  distance (`collision_evidence`), as the straight path does since v0.4.45.
- Recording and checks (M13) `tools/experience_extract.py` (`nested_outcome`) — **10**: a call made inside a program is read
  like a direct call: a placing whose line says the gripper did not open is `partial`, a call refused for its
  arguments is `refused`. On the nine task runs of v0.4.38/v0.4.39: 43 placings inside programs, 36 ok and 7 partial
  (was 43 ok), 2 refused. `tools/experience_records.py`, `tools/experience_cards.py` — **11**: the full result of a
  call inside a program is filed as `seen_by_program`; `model_received` holds the one line the model was given;
  `effect.measured_on_the_spot` holds only what the model was given, `effect.measured_inside_programs` the rest. All
  1,139 calls inside programs of the nine runs have their model line. Stored experience records are not rebuilt.
- Recording and checks (M14) `tools/comparison_table.py` (`information`), `tools/run_replay.py` — **12**: information mode,
  depth and SAM3/Contact-GraspNet are separate fields; the group name puts the mode first ("sensors only, depth off",
  "coordinates open, depth off", "full information, depth off"; a sensors-only run with depth off was "depth off").
  `switches` carries `scene_truth_todos` and `clean_prompts`. The replay page shows mode and depth.
- Recording and checks (M13) `storage_maintenance.py` (`resolve`, `resolve_manifests`) — **13**: the lookup reads the manifests
  named in the run's own `storage-finalize.json`, then every other batch, newest first; `--tag` names one batch. It
  says what it read and leaves with 1 when neither the path nor a replacement exists. The PNG of Codex's example is
  found as its WebP.
- Tests — **14**: `test_v0443.py` replaces the evaluation file instead of rewriting it in place; the two skill tests
  of `test_formal.py` build the session the action channel reads since the backend interface (they had failed since
  then). New `test_v0446.py` (49 tests). Deliberate pin changes: class text hash in `test_backend_step7.py`, group
  name in `test_comparison_table.py` and `test_v0440.py`, evaluator calls in `test_v0422.py`.
- Simulator check, no model, GPU physics named explicitly (added after the tag): `push_T/calibration-e03e8161` and
  `calibration-71c3180d`, layout 36, `--physics-device cuda:0` (worker log and rigid-body view both say cuda:0), plans
  `first_moves` and `line_motion`, both arms: 16 first moves and 52 line moves each, none stalled, every status and
  chosen path as in the CPU bench of v0.4.45 (`calibration-42c3a29f`). Receipts carry `hand_path`: 67 straight, 13 on
  joint-space paths or detours saying the hand did not stay on the segment. The first run ended `passed` false, exit 2:
  a test file was committed while it ran, so the closing source check differed (item 05 at work); the second passed.
  Main tests 483 passed, 1 skipped, also with the temporary folder on the data mount. The two bench runs of v0.4.45
  were both on CPU physics (the B601 profile's default), not one on each device as written then.

## v0.4.45 — 2026-11-17 (forearm-wrist self-collision guard refuses at touch, not 0.5 mm before; two reporting fixes)

The user requested less conservative conditions and visible collision feedback. Checked first on the nine model runs of batch
space3-r2 (read-only, by a subagent): 44 planner refusals, 38 same-arm and 6 arm-versus-arm. All 38 same-arm ones name
link3/link5 (forearm against wrist); the sphere model caused none. 29 of the 38 were hulls still 0 to 0.5 mm apart, 9
were overlapping by 0.03 to 1.57 mm. In 21 further moves the straight line was refused and the target was reached by
the joint-space or wrist-detour fallback.

- Simulation and robot integration (M08) `ora-b601-pickup/self_collision_guard.py`, `kinematics_adapter.py`: `ELBOW_HULL_ALLOWANCE_M` 0 (was
  -0.0005): the link3/link5 hull guard refuses when the hulls touch. The fallback without hpp-fcl keeps its 0.5 mm.
  The rule for a start already resting on the contact (it must leave it) is unchanged.
  **What is given up, said plainly**: the 0.5 mm came from v0.4.1/v0.4.2, where every line move planned through a hull
  distance of 0 to -0.6 mm stalled at about -0.3 mm with 700 to 1900 N on this pair, and joint tracking is worth about
  0.35 mm here. A move admitted at a gap near 0 can therefore press the pair together. The model then reads
  `controller_stalled` (and the joint efforts in the observation); no body pair is named in a stall.
- Not changed: the arm-versus-arm screen (5 mm between the arms' spheres, which themselves stand 5 to 8 mm outside the
  meshes; 6 refusals in the nine runs). Its number is written into two messages the model reads; left for the user.
  Not built: a mode that does not refuse at all and only warns.
- Execution (M06) `robodojo_generic/line_motion.py`: an arm-versus-arm refusal reported the same-arm pair (`link3`, `link5`)
  and its positive distance as `collision_pair` / `min_clearance_m`; it now reports the two arms' links and their
  distance (`collision_evidence`). Candidates beyond the nearest two were never checked but were counted under
  `self_collision_path` in `candidate_rejections` (so a hop could show 22 self-collisions); they are counted as
  `not_screened`. Both are fields of results the model reads; no sentence is changed.
- Tests: `test_v0445.py`.
- Simulator check, no model (added after the tag): `push_T/calibration-3701d683` and `calibration-42c3a29f`, layout 36,
  plans `first_moves` and `line_motion`, both arms, 64 moves each. No move stalled. The eight first moves that hit
  link3/link5 in v0.4.1 end exactly as in the baseline `push_T/calibration-ffebe4dd` (v0.4.21). The deliberately
  unreachable move is still stopped by the link3/link5 guard (hull overlap 0.04 to 0.07 mm at the next hop) and the arm
  did not stall on the way there (4 cases). That is the only move of the bench that runs along this pair: a small sample.
  The bench runs have no motion timeline, so no review video could be made; their frames are kept.

## v0.4.44 — 2026-11-17 (scene read tools renamed; a second reading of the result without arms-home)

User decisions 2026-11-17. Not used by any model run yet.

- Observations and tools (M05) `truth_tools.py`, `formal_cli.py`, `PRIVILEGED_MANUAL.txt`, `composite_tools.py`, `spatial_guidance.py`,
  `tool_registry.py` (user: "please change it"): the model now sees the two scene read tools as `scene_read` (was `scene_truth`)
  and `scene_read_all` (was `scene_truth_todos`), and the export folder as `/task/scene_read_all/`. The description of
  `scene_read_all` starts "The complete simulator description of the scene. Everything scene_read returns, plus ..."
  (was "PRIVILEGED SIMULATOR TRUTH, COMPLETE (oracle experiment). Everything scene_truth returns, plus ..."); its result
  says `source: simulator direct read, complete` (was "privileged simulator ground truth, complete (oracle experiment)").
  The rest of both descriptions, the manual paragraph and the note of the full-information mode are unchanged apart from
  the names. Launch switches (`--privileged-scene-info`, `--scene-truth-todos`), config keys, function names and the
  backend capability `scene_truth` keep their spelling. Renaming `scene_truth_todos` as well goes one step beyond the
  wording of the request (it asked for new wording there); it is in for one consistent name and is one constant to undo.
- **Comparing runs**: the tool list of coordinates-open and full-information runs differs between v0.4.43 and v0.4.44
  (names, one description). Say so when such runs are compared across this version. Sensor-only runs are not affected.
- Recording and checks (M13, M14) `tools/comparison_table.py`, `tools/experience_extract.py`, `tools/experience_records.py`,
  `tools/run_replay.py`: readers of task runs take the old and the new names (the table column is `scene_read` and counts
  both). The replay page no longer says "simulator state".
- Scheduling (M01) full-information feasibility test (`--scene-truth-todos`): the user confirmed that in this mode the model is
  given the original success conditions (they are in the task definition source the tool exports, in both text modes).
  This settles the conflict between the 2026-11-12 definition of the mode and the 2026-11-13 rule "no scoring conditions
  to the model": the rule holds in the two other modes. No code change.
- Recording and checks (M11) `backend_isaac_scoring.py` (user: "approved"): `OfflineEvaluation.without_arms_home()` reads every
  original condition still listed at the end once more on the final state with `all_robot_back_to_origin` left out, and
  writes it as `task_sentence_readout` (held True / False / None, the conditions not held, counters, why it is not
  known). It runs after the original reward and score were read, with the listener off: the original result and the
  rows of `explained` do not change (tested with the original RewardManager). Limits written into the result: all
  remaining sequential groups are read on the final state (the manager goes through them in order); triggered groups
  still listed are not evaluated (not known); arms-home inside an either-or cannot be left out (not known).
- Recording and checks (M14) `tools/comparison_table.py`, `tools/run_replay.py`: the table has `task_sentence` and the column
  "done without arms home" beside the original reward; the replay page has the row "exclude return to home (host assessment)". For a
  file written before v0.4.44 the table derives it from the last result of each condition and says so in `basis`.
  The model is shown neither reading.
- Tests: `test_v0444.py`; the tool-list pin of the full-information set (`b601_direct`) and the class-text pin follow.

## v0.4.43 — 2026-11-17 (two points of the Codex re-review of v0.4.42: cross-clause excuse in the position check, triggered counters)

Codex report internal review 20261117-codex-v0.4.42. Both points were reproduced on main before the
change. Nothing the experiment model reads is changed. The third point of that report (the model is not told when the CLI
compacts the conversation) is left as it is: user 2026-11-17, "defer the notice".

- Recording and checks (M13) `tools/experience_library.py` (R03, a regression of the v0.4.35 fix): a word of the robot's own readings
  ("gripper", "lift", "error" ...) excused a length when it stood anywhere in the 28 characters before the number, so
  "Gripper open; table height 0.765 m", "Lift complete; table height 0.765 m" and "Error cleared. Table at 0.765 m" were
  called clean and passed the card check. The word must now describe the number (`excused()`): same clause (nothing
  before the last `; . , ! ?` or line break counts) and only filler words between the last such word and the number.
  "descend", "lower", the Chinese equivalent of descend join the words for a relative move (not used for a destination: "gripper lowered to 0.84 m"
  is marked). Measured on the 823 stored experience records of 34 task runs: 10 records newly marked needs_review (among
  them "Target1 lifts above 0.875 m", "tip height is 0.7835 m"), 1 no longer marked ("descend about 14 mm"). Stored
  records are not rewritten. Known limit, unchanged: "gripper at 0.84 m" passes as the robot's own.
- Recording and checks (M11) `robodojo_generic/backend_isaac_scoring.py` (R05): the readout wrote the counters registered with `query`
  only. Counters registered with `trigger_query` (pour_by_language, fold_clothes, fold_clothes_random) are now written as
  `explained.triggered_counters` (when, conditions, mode, allowed, counted); a part that cannot be read is written as
  `counters_error` / `triggered_counters_error` instead of being left out silently. The original reward was always right;
  the wrong part was the explanation of what was still missing.
- Recording and checks (M14) `tools/scoring_explained.py`, `tools/comparison_table.py` (R05): the reader takes both kinds of counter.
  `counters_ok` is False when one counter is known to be off its number, True only when both kinds are written and at
  their number, and None (not known, with `counters_unknown_reason`) when a kind is not written - unless the snapshot at
  the original tick limit shows the task registers none of that kind. `only_arms_home_missing` is None in that case
  instead of True. Of the 53 stored model-run evaluations that carry the per-condition readout, 38 show no triggered
  counter and 15 have no snapshot to tell (they now read not known); of the tasks run so far only fold_clothes registers one.
- Tests: `test_v0443.py` (the review's probes; the original RewardManager class end to end for a triggered counter short
  of and over its number); `test_v0435.py`, `test_comparison_table.py`, `test_backend_step7.py` follow the new reading.

## v0.4.42 — 2026-11-16 (the time limit of a model run is the model's own time; simulated time is not limited by default)

On November 16 the user limited the task budget to model time and excluded simulation time. This replaces the
default of 2026-11-13 (4x the original tick budget in model runs). Not used by any model run yet.

- Scheduling (M01) `launch_formal.py`, `limits.py`: in the modes that call a policy model (formal, smoke) `--task-time-limit`
  now defaults to `none` (`limits.MODEL_RUN_DEFAULT`); v0.4.22-v0.4.41 defaulted to `4x`. The total time limit of such a
  run is `--policy-time-limit-s` (default 3600 s), which since v0.4.29 counts only the time the host waits for the
  model's replies (`--policy-time-counts model`). Host modes (no model) keep the original RoboDojo budget.
- What the model reads: the existing sentence for `none` ("Task budget: none (the original RoboDojo limit for this task,
  N ticks, is not applied in this run).") - the same sentence the `--run-all-rounds` runs of batch space3-r2 got. No new
  wording. The thinking time is still not shown to the model.
- Unchanged: simulated time and ticks are still recorded; the private readout still records whether the task was done
  within the original limit; the deadline of one action, `run_program` limits and the 40-round limit stay.
  `--run-all-rounds` still removes the thinking-time limit as well.
- To pair a run with v0.4.22-v0.4.41 runs that used the old default, give `--task-time-limit 4x`.
- Test: `test_v0422.py::test_model_runs_have_no_simulated_time_limit_unless_told_otherwise` replaces the 4x pin.

## v0.4.41 — 2026-11-16 (comparison table reads runs with a request whose usage is unknown)

- Recording and checks (M13) `tools/comparison_table.py`: a run in which one request returned no usage has `'unknown'` token totals
  in its ledger; the table tool divided that string and raised. It now takes the ledger's sum of the known requests,
  marks it as a lower bound (`tokens_are_lower_bound`, `requests_without_usage`; `>=` in the markdown). Found on batch
  space3-r2 (`fill_egg_holder/formal-2e41dce0`, `formal-094497f9`).

## v0.4.40 — 2026-11-16 (spatial guidance added; required reading removed; scene read text reworded)

User decisions 2026-11-16. Not used by any model run yet.

- Scheduling (M01) `launch_formal.py`, Model (M02) `formal_cli.py`, new `spatial_guidance.py`: start option **spatial guidance**
  `--spatial-guidance first|pointer` (default off). It adds one paragraph to the opening text and nothing else: no call is
  held, no tool is added. `first` asks the model to start every analysis from the spatial facts and to say in its report
  which values it used and where they came from; `pointer` only says where positions, sizes, geometry and coordinates are.
  The source list follows the run: no depth line with `--no-depth`, the `scene_truth` line only with
  `--privileged-scene-info`, only the depth tools that are offered. The wording is the user's; paths are those of the
  policy workspace. Sent with `--clean` too (it is its own comparison axis).
- **Removed: required reading** (`--require-read depth|scene`, v0.4.36-v0.4.39; `required_read.py` deleted, wiring taken out
  of `formal_tools.py`, `formal_worker.py`, `formal_cli.py`, `launch_formal.py`). In batch space3-r2 it never held a call:
  the model read once at the end of each reply and moved inside `run_program`, which the rule did not cover. Runs of
  v0.4.36-v0.4.39 keep ", depth/scene reading required" in their group name (`tools/comparison_table.py`).
- Observations and tools (M05) `truth_tools.py`, `PRIVILEGED_MANUAL.txt`: the `scene_truth` description, the manual paragraph and the
  `source` field of its result no longer say "privileged / truth / oracle / ground truth" and no longer promise "handles,
  slots"; they say that an asset may define no marked points and that a container may have none for its compartments
  (found on `fill_egg_holder`). Tool name and returned data are unchanged. `scene_truth_todos` text is unchanged.
- Recording and checks (M13) `tools/comparison_table.py`: group name and switches carry `spatial_guidance`.
  `tools/handwritten_advice.json`: the passage of item hw-06 follows the new manual wording.
- Tests: `test_v0440.py`; `test_v0436.py` keeps the two tests that still apply; `test_v0422.py` no longer pins
  `PRIVILEGED_MANUAL.txt` to its v0.4.21 text. Pair runs of v0.4.39 and earlier in the coordinates-open mode with care:
  the scene read text differs.

## v0.4.39 — 2026-11-16 (model runs ended on an error while writing their report since v0.4.35)

- Scheduling (M03), `formal_worker.py`: the dict of closing functions added in v0.4.35 was named `late`, the name the round loop
  uses for a boolean, so a model run that completed a round raised `TypeError: 'bool' object is not subscriptable` when the
  report was written: termination `run_error`, no timing fields, exit code 1. The task itself had run to its end and the
  offline evaluation, ledger and records are complete. No model run was made on v0.4.35-v0.4.37; found on the first run of
  batch space3-r2 (`fill_egg_holder/formal-2e41dce0`, v0.4.38). The dict is now `closing`; a test checks the two names.

## v0.4.38 — 2026-11-16 (fill_egg_holder: the accepted unsettled layout is no longer marked ended)

- Simulation and robot integration (M10), `adapter.py`: the original stability check also sets the episode to failed and ended; with
  `accept_unsettled_layout` both marks are cleared, otherwise every action was refused ("officially terminated episode",
  check `fill_egg_holder/acceptance-5e559e1d`, layout 64). `test_v0423.py` text pin follows v0.4.37.

## v0.4.37 — 2026-11-16 (batch preparation: run all rounds, fluid on CPU physics, fill_egg_holder starts unsettled)

User 2026-11-16. New tests: `robodojo_generic/test_v0437.py`.

- Scheduling (M01/M03), `launch_formal.py`, `formal_worker.py`, new switch `--run-all-rounds`
  (continue until the round limit unless the model claims completion). Task time limit `none`
  (existing rule and wording), no thinking-time limit, and a reply without tool calls is followed by the next round instead
  of ending the run. This departs from the 4x default of 2026-11-13 for runs that use the switch; the offline evaluation
  still records whether the original limit was met. A simulator fault still ends a run.
- Scheduling / Simulation and robot integration (M01/M10), `launch_formal.py`: a layout with fluid runs on CPU physics. RoboDojo creates fluid
  objects only there (`scene_manager.py`); the launcher used to keep such layouts on the GPU, the liquid was never
  created and the first scoring read ended the episode (`pour_liquid_into_cup`, checks of 11-16). `truth_tools._usd_pose`
  reports an object that was not created instead of passing no path.
- Simulation and robot integration (M10), `adapter.py`, `launch_formal.NO_SETTLE_GATE_TASKS = ('fill_egg_holder',)`: for these tasks the
  original "layout must come to rest" check no longer stops the start; its measured result stays in
  `layout-stability-diagnostic.json` (`accepted_although_not_settled`) and the run config has `accept_unsettled_layout`.
- `make_kong` is not run on the B601 (user: dropped): its third robot (the opponent's 7-joint arm) is replaced by a B601
  in `ora-b601-pickup/robot_adapter.py`; not fixed. `play_tic_tac_toe` uses the same three-robot set-up.

## v0.4.36 — 2026-11-16 (required reading switch; conversation-file limit doubled)

User 2026-11-16, for the 14-task, two-layout, three-group batch. New tests: `robodojo_generic/test_v0436.py` (10).

- Scheduling / Observations and tools (M03/M05), new `robodojo_generic/required_read.py`, switch `--require-read depth|scene`
  (required reading; off by default): a tool call that moves the robot is run only when a reading made after the robot last
  moved has reached the model. `depth`: a successful `mark_point`, `geometry_query` or `align_plan` call (not with
  `--no-depth`). `scene`: a successful `scene_truth` call (needs `--privileged-scene-info`). The state is read once at
  the start of each reply (`formal_worker.py`), updated in `TaskTools.invoke` (`formal_tools.py`), so a reading in one
  reply opens the moving calls of the next round; calls made inside `run_program` are not held back. A held call comes
  back as skipped with code `depth_reading_required` / `scene_reading_required`. The host checks that the reading was
  made, not that it was used. `trial-report.json` gets `required_read` (readings made, moving calls not run);
  `tools/comparison_table.py` puts the rule in the group name. MODEL-VISIBLE when the switch is on: one paragraph in the
  system text (`required_read.Gate.text`) and the skipped result. Not run with a model or the simulator yet.
- Model (M02), `ora-codex-cli/runtime/native_codex.py`: with single-run memory the largest file the CLI may write is
  512 MiB (was 256 MiB since v0.4.34; 16 MiB without memory, unchanged).

## v0.4.35 — 2026-11-16 (fixes for the Codex review of v0.4.34: eight findings, each checked independently first)

Review: internal review 20261116-codex-v0.4.34 (R01-R08). Before anything was changed, four
read-only subagents reproduced each finding from the code and the records; all eight hold, some wider than written
(noted below). No simulator, GPU or model was used. New tests: `robodojo_generic/test_v0435.py` (45).

- Execution (M05/M07), R01, new `robodojo_generic/signed_turn.py`, installed in `ora_tool_runtime.build`: a signed half turn
  keeps its direction. `rotate_wrist`, `rotate_pitch` and `move_pose`'s `axis_angle_delta` at exactly +180 or -180 were
  compiled to the same absolute orientation and the executors took "the shortest way", which at a half turn is decided by
  rounding (about half the start poses go each way, for either sign; the review called it "the opposite direction").
  `arrange_largest_number/formal-fad88439` round 19 asked for -180, the wrist turned +124 degrees into its joint limit.
  A request above 179 degrees in magnitude is now compiled as 179 with its own sign, before ORA's compiler; the code in
  `ORA/` is not changed. MODEL-VISIBLE: the compiled result of such a move reports the commanded rotation (about 3.1241
  rad instead of 3.1416); no wording changed. Each adjusted request is logged in `<run>/private-signed-turn-adjustments.jsonl`.
  Not checked: that a full negative half turn is reachable from that pose (no IK or collision run), and ORA's own
  two-arm path. `line_motion`'s open-jaw "turned by 180" shortcut is unchanged.
- Execution (M05), R07, `pinch_tools.py` (only offered with `--thin-object-tools`; not used in the comparison batch):
  `surface_pinch` goes on after a `press_*` step that ended `not_reached` only for `controller_stalled` (and not when the
  plan itself was cut short) and `endpoint_residual_exceeded`. Planner endings (`line_partial:*`), an exhausted action
  budget and an episode that ended during the press stop the sequence; the last one was not in the review. MODEL-VISIBLE
  when the switch is on: each stage of the result has `complete_plan`; fewer stages run after such a press.
- Scheduling / Recording and checks (M03/M13), R02: `tools/run_ledger.py` makes the ledger folder before writing (a task run whose first
  model call failed had no finished round and no ledger). `formal_worker.py` writes the timing fields, the tool list and
  `source_unchanged` on the error path too, closing the wait of the call that never returned
  (`round_rules.PolicyClock.close_open_wait`, reported as `call_without_reply_wait_s`); the interrupted
  `sweep_blocks/formal-04027fb9` has none of them (16 fields missing, more than the review listed).
  `shutdown-status.json` no longer says `experiment_completed_before_teardown: true` for a run that ended on an error.
- Model (M02), R08, `ora-codex-cli/runtime/native_codex.py`, new `collect_exit`: the exit code and a bounded bootstrap
  diagnostic are recorded before the logs; each log is read once and on its own; one over 16 MiB (possible since
  v0.4.34 raised the process limit to 256 MiB with single-run memory - a regression of that release) is recorded with its
  size and the reason as `native_log_not_collected` and the others are still collected. A symlink is recorded as not
  collected instead of being skipped silently. The audit now has `native_process_exit` before the log events.
- Recording and checks (M13), R03, `tools/experience_library.py`: position hints (records marked `needs_review`, nothing removed) now
  cover ranges ("0.75–0.76 m", "0.75 to 0.76 m"), cm / mm / the Chinese unit for meters, whole numbers, longer connectives, destinations in metres
  ("to 0.84 m"), "0.8 m high" and lengths relative to the robot. The robot's own readings (finger opening, joint value,
  position error, how far an arm moved) are excused when such a word stands right before the number; "finger_sum 0.034 m"
  was itself marked for review until now. On the 443 records of the comparison batch: 149 need review (131 before).
  Relative distances between objects ("64 mm above the opening") are still kept; whether they count is the user's call.
- Recording and checks (M13), R04, `tools/experience_cards.py`: the review state of a record is carried into the material for the
  summariser (`position review:` line, pending ones marked), and `check` / `check_new` hold back a statement that cites a
  record whose state is not `clean` or `scrubbed` (`pending review - cites ...`); the card text itself is read with the
  hints too. CONSEQUENCE: records written before v0.4.32 carry no state, so the six cards and the 19 other ways whose
  wording the user released on 2026-11-15 now check as pending review until their records are rebuilt (rebuild shelved
  by the user). Their texts were scanned by the verifier and hold no absolute scene height. Nothing is delivered to a
  model either way (`--todos-run-memory-hindsight` is still refused).
- Recording and checks (M11/M14), R05, new `tools/scoring_explained.py`, used by `tools/comparison_table.py` (and by the result-page
  script): one reader for the remaining conditions of the original scoring, by the real shape of each part (triggered
  when/then, end-only lists of lists, nested either-or / all-of, counters). A lone condition holds at 1 or more, an
  either-or member above 0; never-evaluated is "not known"; a missing or unreadable evaluation gives "not known" instead of
  "none left"; a counter off its allowed number is reported (`counters_ok`) and such a run is not "only arms home missing";
  results older than the newest evaluation tick are marked `stale`. The counts of the comparison batch do not change.
- Recording and checks (M11), R06, `tools/spatial_measure.py` (schema `spatial-measure.v2`): rows are physics steps (0.004 s). A path
  grows when the object is 0.5 mm from the last counted point, so slow motion adds up (push_T T block: 0.217 m, was
  0.066 m; net 0.177 m). New `objects_that_rose_with_gripper_m` / `closes_after_which_an_object_rose_with_the_gripper`
  need the gripper end itself to have risen; "rose" alone is a coincidence in time, as the notes now say.

Not changed: the two uncommitted prototype folders of other sessions (review items S01, S02).
Offline tests: see the release note in COORDINATION.md.

## v0.4.34 — 2026-11-16 (single-run memory: the CLI was killed when its conversation file passed 16 MiB)

Found in round one of the six-scene comparison (queue `space-ladder-r1`, harness-v0.4.33): `sweep_blocks/formal-04027fb9`
(depth off, single-run memory) ended with `run_error` / `native_cli_failed` in round 37 of 40, twice in a row.

- Model (M02), `ora-codex-cli/runtime/native_codex.py`: with `--single-run-memory-hindsight` the CLI keeps one
  conversation file for the whole task run and appends to it every round. Each time the CLI shortens its own context
  (seen at about 250,000 input tokens: round 19 and again round 37 of that run) it appends the kept history once more,
  about 3.9 MB a time. The sandbox set a 16 MiB limit on every file the CLI writes (`RLIMIT_FSIZE`), so the second
  shortening passed the limit and the kernel killed the CLI (SIGXFSZ; the host saw exit code 231 = -25 mod 256 and an
  empty error output). Now `file_size_limit(job)`: 256 MiB when the run keeps its conversation, 16 MiB otherwise
  (unchanged). When the CLI is killed by a signal the inner runner writes `native_cli_killed_by_signal <n>` to
  `bootstrap.log` (host side; recorded in the audit as `native_bootstrap_error`). Nothing the model receives changed.
- Recording and checks (M11), new host-only tools, written for the comparison:
  `tools/spatial_measure.py` (where the gripper end was each time it was told to close, which object centre was nearest,
  whether an object then rose; per object the net displacement and the path length near a closed gripper and elsewhere;
  writes `<run>/private-spatial-measure.json`) and `tools/comparison_table.py` (one row per task run: switches, original
  scoring with "arms back at the origin" apart from the conditions about the objects, either-or conditions read as one,
  conditions never evaluated, rounds, requests, tokens, control ticks, model seconds, tool counts, the first word of the
  model's `previous_step_check`, the spatial-measure summary). Neither is mounted for a model or read by the experience
  tools; neither is a score.
- Checked: offline tests (`test_v0434.py`, `test_spatial_measure.py`, `test_comparison_table.py`); the exit code was
  reproduced with a child process writing past `RLIMIT_FSIZE`; sizes of the kept conversation files of two 40-round runs
  (12.4 and 12.7 MB, one 3.9 MB shortening entry each). Not checked before the merge: a model run that passes 16 MiB.

## v0.4.33 — 2026-11-15 (review videos are H.264)

User, 2026-11-15, on the post-run steps of the six-scene comparison: "encode the videos as H.264". Recording and checks (M14).

- `tools/render_review_video.py`: the three review videos of a run are encoded with libx264 (CRF 18, preset fast, 25 fps,
  1280x960 with the time bar, motion_only at 1x simulation time: all unchanged). `REVIEW_VIDEO_CODEC=hevc` gives the
  libx265 / hvc1 files of v0.4.32 and earlier. `video-report.json` carries `codec`.
- `tools/delete_motion_frames.py`: the deletion record names the codec actually used.
- Rule this replaces, told to the user: AGENTS.md "use H.265/MP4 for all videos" and the saved review-video format (libx265). Files
  of earlier runs are not re-encoded.
- Nothing a task run executes was changed; the harness code is that of v0.4.32.
- Checked: offline test (`test_v0433.py`), and one real run re-rendered into a scratch copy (see COORDINATION.md).

## v0.4.32 — 2026-11-15 (fixes for the Codex review of v0.4.31)

User, 2026-11-15: "Check the Codex findings and fix confirmed issues." Review:
internal review 20261115-codex-v0.4.31 (F01-F11 and four boundary notes). Every finding was checked
against the code before it was changed; all eleven were found true. Not every one had happened in a recorded task run
(the review says so too).

- Observations and tools (M05), F01, `pinch_tools.py`: `surface_pinch` (only offered with `--thin-object-tools`) let any ending of
  a press step through, so a press that was cancelled or failed was followed by close and lift and the result said
  `completed_all_stages: true`. Now a press step goes on only after `reached`, `completed` or a contact stop
  (`not_reached`); every other ending stops the sequence. `completed_all_stages` needs every stage to have ended in a way
  that lets the sequence go on; a stopped sequence carries `stopped_at_stage` and `stages_not_run`.
  `program_tools.py`, `status()` inside `run_program`: `executed: false` and `completed_all_stages: false` make `ok`
  false (they were not read), and the three fields are copied to the summary. Re-run of the review's own probe on the
  real action channel: cancelled / failed press 7 actions, completed, ok -> 4 actions, not completed, not ok; contact
  stop unchanged (7 actions, completed, ok); failed first stage ok -> not ok.
- Recording and checks (M13), F05, `formal_worker.py`: a model call is counted when it is started (`asked`), not when its reply
  returns. Every task run in which a call was started gets `model-attempts.json` (calls started and returned, the round
  without a reply, stop reason), and the ledger and experience-record steps run for it too; their status files carry
  the same counts. Until now a run whose first call failed had raw audit files and no summary entry. With no completed
  round the two builders usually cannot build anything; the status file then says `built: false` with the reason.
  Report field `model_calls_started`.
- Recording and checks (M12) / Scheduling (M03), F07, `calibration_bench.py`, `formal_worker.py`, `launch_formal.py`: the calibration
  report was written with `passed: true` whatever happened. `calibration_bench.outcome`: passed only when every
  requested plan was run and returned without raising (`plan_errors`, `plans_not_run`, `passed_means`); a refusal or a
  miss measured inside a plan is still a result. An unknown plan name is refused by the launcher before storage is
  touched or a run folder is made, and by the bench itself.
- Model (M02) / Scheduling (M03), F08, `budget.py`, `round_rules.py`: two wait ledgers. `reply` = waits logged while a model
  reply is awaited (provider back-off, voided or retried CLI starts); `host` = waits logged at any other time (model
  load queue, GPU memory during tool execution). Each has its own 3600 s allowance for `--policy-time-counts model`;
  before, tool waits could use up the single allowance and a later 60 s provider wait inside a 65 s reply counted as 65 s
  of model time (now 5 s). `--policy-time-counts wall` subtracts exactly what it did (one total of at most 3600 s).
  `budget-credits.jsonl` rows carry `ledger`; the report carries `budget_credit_reply_s` and
  `budget_wait_uncredited_s`. Reply waits beyond their allowance still count as policy time (this bounds a run against
  a provider that never answers) and the report says how many seconds that was.
- Scheduling (M03), F09, `formal_worker.py`: whether a further round can start is read again at every call of a reply.
  Under `--policy-time-counts wall` the time moves during tool execution; a reply that came back at 59 s of 60 and whose
  tools ran to 61 s had its `finish_episode` refused with "re-plan" although no round could follow.
- Simulation and robot integration (M10), F10, `backend_fake.py`: `run_control` does not move after `abort`, on entry or on a later tick.
  The Isaac backend already checked this; the fake backend is the one used by offline tests.
- Model (M02), F11, `formal_cli.py`: the interface smoke check (`--mode smoke`) with `--no-depth` asked the model to read
  "all three full depth arrays". **Model-visible text of that check, depth off only:** "Use real CLI Python to read all
  three RGB images and their calibration files and the robot URDF." With depth on the sentence is unchanged. Task runs
  (`--mode formal`) never carried this sentence.
- Recording and checks (M13), F02, `tools/experience_library.py`, `tools/experience_records.py`: coordinates written in plain
  words ("table z approximately 0.7655 m", "slot y near -0.188 m"), with scientific notation or as three bare decimals
  stayed in experience records that said `contains_scene_coordinates: false`. One shared pattern now removes them;
  structured arguments are cleaned by field name (position, pose, point, pixel, x/y/z ...); the robot's own readings
  (finger, joint, gripper, control steps) and relative values (lift, offset, error) are kept. What the script cannot
  judge (a number next to "position", "rim", "height", or a metre value to the millimetre) is not removed and not called
  clean: the record gets `coordinate_scrub: needs_review` with what was found, and `contains_scene_coordinates: null`.
  New record fields: `coordinate_scrub` (clean | scrubbed | needs_review | not_applied), `coordinate_scrub_found`.
  Raw evidence is not touched. Rebuild of formal-82be6815 in a scratch folder: the quoted numbers are gone; 6 of its 14
  rounds are marked needs_review.
- Recording and checks (M13), F03, `tools/experience_records.py`: the source of a refused `run_program` (no program id) and of
  `compute` stayed in the record. Code is now left out by tool name and field whatever the outcome; a pointer to the
  raw file and the failure reason stay. Call field `code_left_out`.
- Recording and checks (M13, M14), F04, `tools/experience_cards.py`: `check` did not look at titles, at the Chinese text or at
  the counts in the header. It now checks every output field in both languages for coordinates, scoring words and
  advice words (Chinese list added: equivalents of should, must, and preferably and others), and compares the header counts with the counts of the
  records of that kind. The six cards whose wording the user released and the 19 other ways pass unchanged.
- Recording and checks (M13), F06, `tools/experience_extract.py`, `tools/experience_library.py`: a file that exists but cannot
  be read or parsed was treated as empty (a corrupt candidate file meant "nothing to add"; a corrupt `lessons.json` was
  overwritten with an empty list). A missing file still means a new library; an unreadable one raises `UnreadableFile`
  and nothing is written. `ingest` reads every candidate file before it writes. Writes of these tools were already
  atomic (temp file, fsync, replace); the truncated file the review saw came from a test writing directly.
- Recording and checks (M13), review section 3, `tools/experience_records.py`: receipts are joined to tool calls by the
  `action_id` the result names; the control-step count is a fallback and a cross-check (a refused action that used no
  step could be taken by the call before it). Round numbers come from the history file names; a missing number is
  listed under `gaps.history` instead of being renumbered away. Fields `receipts_joined_by`, summary counts.
- **Existing derived records are now out of date** (not rebuilt, not edited): of the 222 records under
  `experience/records` 10 hold coordinates the new pattern removes and 93 would be marked needs_review; of the 79 records
  of the six deposit_coin runs, 2 and 25. They still say `contains_scene_coordinates: false`. No experience reaches a
  model (`--todos-run-memory-hindsight` is still refused at start).
- Not fixed, by decision: tool execution still blocks the main loop (no UI refresh while a long tool runs; review
  section 3) - needs work-thread design around Kit. A fake backend handed to the whole tool layer still fails for a
  missing method; the backend interface is not yet an "any backend" guarantee. M08/M09 known limits unchanged.
- Checked: offline tests (`test_v0432.py` 16, `test_v0432_experience.py` 12; counts for the main copy in
  COORDINATION.md); the review's pinch probe re-run on the real action channel; no-model simulator checks listed in
  COORDINATION.md. The round-loop changes (F05, F08, F09) have offline tests only. Not run with a model.

## v0.4.31 — 2026-11-15 (the thinking-time limit is not shown to the model)

On November 15 the user requested host-only timing with no time-management advice to the model. The
other four v0.4.29 wordings (carry_to skip reason, finish_episode not accepted, place_and_release refusal, the three new
fields) were answered "approved" and stay as they are. Scheduling (M01, M03).

- Scheduling, what a prompt says about the budgets (`round_rules.run_status`, `round_rules.manual_text`, new;
  `formal_worker.py`, `formal_cli.py`): the host applies `--policy-time-limit-s` and `--policy-time-counts` exactly as
  before and records the same numbers in `trial-status.json` and the report. The model no longer sees them:
  - `run_status` in every prompt: `policy_seconds_used` and `policy_seconds_allowed` are left out;
  - its `note`: "no new round starts after the round limit; one tick is 0.04 s of simulation"
    (was "no new round starts after the time or round limit; policy_seconds_used counts the time of your own replies,
    not the time the host takes to run tool calls; one tick is 0.04 s of simulation");
  - the manual sentence: "Model calls have no hard timeout; no new call after 40 rounds." (was "... after 40 rounds or
    3600s."; the manual files are unchanged, the words are removed when the system text is put together). This also
    ends the mismatch noted under v0.4.29 (the fixed "3600s" in runs with another limit);
  - the lead-in: "Each prompt carries run_status (round and simulation ticks used and allowed)" (was "(round, time and
    simulation ticks used and allowed)").
  Still shown: the round count, the control ticks used and allowed, the limits sentence (task budget in ticks, action
  and move limits), "physics is paused while you think", "Model calls have no hard timeout".
- Scheduling, launcher (`launch_formal.py`): `--tell-policy-time` restores the four texts of v0.4.29-v0.4.30 word for word
  (keys, order and note pinned by `test_v0431.py`). Config key `tell_policy_time`; the run report carries
  `policy_time_told`. To pair a run with v0.4.30 or earlier add `--tell-policy-time` (and, as before,
  `--no-self-check-report` for v0.4.29 or earlier, `--policy-time-counts wall` for v0.4.24-v0.4.28).
- Rule this replaces, told to the user: `limits.py` / AGENTS.md (user 2026-11-13) "the limits in force are written to
  the model". From this version that holds for the task budget and the motion limits, not for the thinking time.
- Known effect, not measured: a model can no longer see that the thinking time is nearly used up, so a task run that
  reaches the limit ends with `new_call_time_budget` without a last round in which the model knew it was the last.
  Rounds left are still shown.
- Checked: offline tests only (`test_v0431.py`, 4 tests; main copy counts in COORDINATION.md). No simulator check was
  run: no-model checks do not run the round loop and do not build the model's prompt. Not run with a model.
- Not changed: `formal_tools.py` writes `remaining_budget.wall_time_s` into the host-side ORA policy-state record
  (`policy-state/steps/`, not among the model's files; no occurrence in the model traffic of formal-63847329).

## v0.4.30 — 2026-11-15 (report with three more fields is the default; experience cards, "ways no card mentions" and the hand-written advice register join main)

On November 15 the user approved enabling three report fields by default, merging 19 additional approaches and including handwritten advice. The user understood the card tool branch to have already been merged. Scheduling / Model (launcher, reply format); Recording and checks (experience library tools). Results and
wording: internal review 20261115-claude, sections 9 to 12.

- Scheduling / Model, reply format (`launch_formal.py`, `formal_cli.py`): the report with three more fields (`target`,
  `target_state`, `previous_step_check`; wording unchanged since v0.4.27) is now the default. `--no-self-check-report`
  gives the seven-field report of v0.4.26 (the default of v0.4.27-v0.4.29); `--self-check-report` is still accepted.
  **A model run started without either flag now differs from one of v0.4.29 by this**: to pair with earlier runs name
  the flag. A config without the key still means off. Measured before the change (deposit_coin 33, three runs each,
  v0.4.27/v0.4.28): no visible effect on rounds, tokens, time or the task outcome; 38 of 38 rounds filled the fields.
  Only run with gpt-6-astra so far; not run with the other models, and it stays on in clean mode (`--clean`)
  because it describes the reply format and is not advice (told to the user).
- Recording and checks, experience cards (`tools/experience_cards.py`, `tools/experience_card_brief.md`, new): `extract` (one text
  file per kind of step from the eight-part records), `check` (every statement names records of that kind; no
  coordinates, scoring words or advice words; counts; 1500 characters), `render` (English as a model would read it,
  Chinese for the user, `index.md`). A card's status is `candidate`, `wording_approved` (carries the user's words) or
  `retired`; none of them means delivered. Brief rule 8 (user 2026-11-15): a count is how often something was seen, not
  how good it is; rarely seen ways stay; no ranking.
- Recording and checks, ways no card mentions (`experience_cards.py extract --all / check-new / render-new`,
  `tools/experience_new_ways_brief.md`, new): after a batch a summarising model lists what was done in a way no card
  mentions, even if seen once, and how each task run did its main steps. `render --other-ways … --other-records …`
  puts released ways next to the cards as `<kind>.other-ways.md` / `other.md` and names them in `index.md`.
- Recording and checks, pointer paragraph (`experience_cards.POINTER`, 791 characters): the wording the user agreed on 2026-11-15,
  including "A way of doing a step that is not in these records has not been tried here; it is not ruled out." Pinned
  by a test. Not wired.
- Recording and checks, hand-written advice register (`tools/handwritten_advice.json`, `tools/handwritten_advice.py`, new; user
  2026-11-14): the 38 marked advice passages of the manuals and tools as 27 items, all `unverified`, plus the 8 ORA
  phrases. Brought up to the v0.4.29 code (one passage moved to `round_rules.py`, one now names the tools the run
  offers); the tool reads f-string passages. It registers only: no manual, tool text or `prompt_mode.py` line changed.
- Not changed: nothing reads `/experience` in a task run; `--todos-run-memory-hindsight` is still refused at start.
- Tests: `test_experience_cards.py` (17), `test_handwritten_advice.py` (8), `test_experience_records.py` (9, launcher
  default pinned).

## v0.4.29 — 2026-11-15 (policy time counts the model's own time; reply-check and tool fixes from the 11-13 acceptance batch)

On November 15 the user requested timing only model work and fixing reply validation and tools.
Scheduling (time limit and reply check) and observation tools (composite calls and program status). Findings:
internal review 20261113-claude-v0.4.24, section 3.

- Scheduling, policy time (`round_rules.py` new, `formal_worker.py`, `launch_formal.py`): `--policy-time-limit-s` now counts the
  model's own time: the seconds the host waits for each reply, minus the host/provider waits logged during that wait.
  Until v0.4.28 it was all wall time since the first round, so the host running tool calls used up the limit (acceptance
  batch, four lanes: the model's own time was 31-66% of what was counted; one run 515 s of 1535 s). New switch
  `--policy-time-counts model|wall` (default `model`; `wall` is the rule of v0.4.24-v0.4.28, and with it the text below is
  unchanged). Waits logged while a tool runs (model-load queue, GPU memory) are outside the count already and are no
  longer subtracted from it. The report and `trial-status.json` carry `elapsed_model_s` and `policy_time_counts`; each
  entry of `idle_waits` carries `reply_wait_s` and `model_s`. A call in flight is still never cut short.
- Scheduling, reply check (`round_rules.skip_reason`, `formal_worker.py`): after a call of a reply did not finish as asked, the
  calls written after it are still not run, with two changes. `observe` is run (it moves nothing and is what the model
  needs next; it used to be skipped). `finish_episode` is held back like the rest, because it was written before that
  result was known; it used to be accepted in the same reply (`play_Xylophone/formal-16c62a15` round 12). When no further
  round can start (time limit reached during the reply, round 40, or the tick budget is used up) it is accepted as before.
- Observations and tools, `carry_to` (`composite_tools.py`): the reason given for the skipped calls says which of two things happened.
  A move that finished normally 2.1 mm from the target with 2 mm accepted was reported as "stopped before its target"
  (`deposit_coin/formal-63847329` round 5). The accepted error itself is unchanged: it is the model's own number.
- Observations and tools, `place_and_release` (`composite_tools.py`): only a finger reading that went from holding to empty stops the
  tool. Until v0.4.28 fingers that had closed further (by 3 mm or 20%) but still read holding also did, with "the object is
  probably no longer held" next to `grip_state_now: holding` (arrange_largest_number twice: 45 to 25 mm, 45 to 36 mm; the
  images showed the digit still held, and one model stopped using the tool). The result now has `finger_gap_at_start_m`
  next to `finger_gap_before_open_m`. The refusal names `scene_truth` only in runs that offer it (spatial mode).
- Observations and tools, program status line (`program_tools._brief`): next to `retreated: false` the line now has
  `retreat_move_status` and `retreat_measured_m`; before, the only reason on the line was `stop_reason`, which for
  `place_and_release` is how the descent ended. The round digest uses the same line.
- **What the model reads, changed** (tool definitions and the manual are unchanged):
  1. `run_status.note`, default rule only: "no new round starts after the time or round limit; policy_seconds_used counts
     the time of your own replies, not the time the host takes to run tool calls; one tick is 0.04 s of simulation"
     (the middle clause is new).
  2. Skipped-call reason after `carry_to`: "not executed: carry_to finished its move 2.1 mm from the target, outside the
     accepted 2.0 mm" (numbers measured) when the move finished; "carry_to stopped before its target" only when it stopped.
  3. Held-back `finish_episode`: "not executed: <cause>; this finish_episode was written before that result was known and
     was not accepted" (plus "; re-plan from the measured state" unless clean mode `--clean`).
  4. `place_and_release` refusal: "the fingers read holding when this tool started and read empty now. Nothing was opened."
     (was "the fingers closed further than when this tool started, so the object is probably no longer held. Nothing was
     opened."), then, unless `--clean`, " Locate the object (observe) before doing anything else." with "observe /
     scene_truth" only when the run has that tool.
  5. New result fields: `finger_gap_at_start_m` (place_and_release); `retreat_move_status`, `retreat_measured_m` on the
     status line when `retreated` is false.
- Tests: `test_v0429.py` (11), `test_composite.py` updated (the refusal case now uses an empty reading).
- No-model checks on the simulator (queue `v0429-check`, compared with the v0.4.28 runs by `tools/baseline_compare.py`,
  results in `_ops/v0429-check-compare/`): B601 acceptance arrange_largest_number 29 (`acceptance-ba084fc7`, 7/7) and
  plug_in_charger 41 (`acceptance-ef55ce55`, 7/7), B601 line-motion bench (`calibration-a23addda`), ARX X5 acceptance
  (`acceptance-c3675762`, 7/7). 181 receipts and 667,911 numbers compared, 0 different. These checks do not run the round
  loop and did not reach the two changed branches of the tools (fingers closing further while still holding; a carry that
  ends outside the accepted error), so the coordinator changes and those branches are covered by offline tests only.
  Not run with a model.
- Not changed, found on the way: the manual line "no new call after 40 rounds or 3600s" is fixed text; a run with another
  `--policy-time-limit-s` still reads 3600 s there while `run_status` gives the real number.

## v0.4.28 — 2026-11-15 (backend interface steps 9-15: the harness layers no longer reach into the simulator)

User, 2026-11-15: "finish the backend interface". Simulation and robot integration (backend); Observations and tools (tool layer); Execution (executor);
Scheduling (coordinator). Design: internal review 20261111-claude-T2, steps 9-15.

- Step 9, declared motion options (`motion_options.py`, `session.backend.motion`): the table plane, the half-speed request
  and the stored joint goal were loose attributes on the session (`line_table_z`, `table_plane`, `line_speed_scale`,
  `line_goal_joints`). Same rules, one object. `line_motion.dip_refused` takes the table height as a parameter. The stored
  start state, the pose-target bookkeeping and the gripper directive are backend methods (`home`, `record_pose_target`,
  `gripper_directive`).
- Step 10, kinematics handle (`backend_isaac_kinematics.py`, `session.backend.kinematics()`): forwards the ORA `ik` /
  cuRobo / `fk_link6` calls that `line_motion.py`, `pinch_tools.py`, `composite_tools.py` and `align_plan` made
  themselves. Robot only, no scene objects, no rule changed. The executor's two uses of the stock executor's helpers go
  through `backend.pose_list` / `backend.remember_backtrack`.
- Step 11, task events (`backend.task_events()`): the scripted opponent's counters for `end_turn`; whether `end_turn` is
  offered is asked with `backend.has('scripted_task_events')`. On the policy face, not the host face as the design note
  had it, because the tool needs it.
- Step 12, scene gate (`backend.scene_access()`): `truth_tools.py` gets the simulator's scene only through it; refused
  outside spatial mode (`--privileged-scene-info`) and host benches. Its own `SceneTruthNotAllowed` check stays in front.
- Step 13, tool registry (`tool_registry.py`) and ORA runtime adapter (`ora_tool_runtime.py`): every offered tool is a
  row (definition, source, group, required capability, handler); `formal_tools.py` dispatches by the row and no longer
  imports ORA's tool modules. ORA's runtime still reads its tool surface through a module function with no parameter
  for a filtered one, so that function is still replaced while the runtime is built; the replacement is now in the
  adapter only. Host file `tool-registry.json` per run. The grouped switches (T6) are not part of this.
- Coordinator (`formal_worker.py`): start-gate cache, episode length, task text, the wait pump and the drive diagnostics
  go through the backend (`prepare_process`, host `set_episode_ticks` / `episode_limits`, `task_instruction`,
  `idle_pump`, host `flush_diagnostics` / `close_diagnostics`).
- Step 14, static check (`test_backend_steps9_15.py`, ast based): twelve modules (tool layer, execution channel,
  executor, coordinator, observation publisher) use none of 26 simulator / session internals and import no simulator
  module. Two ORA imports remain in `formal_execution.py` (the action executor and a schema constant).
- Step 15, a backend without a simulator (`backend_fake.py`): a gantry robot, numpy and scipy only. The line executor
  reaches a target, goes slower inside a slowed block, stops at an obstruction and holds there, stops at a keep-out box,
  ends when the stop rule or the episode budget says so; composites read through it. With the capability set a real
  robot would report, the scene gate, the scripted opponent and scoring are refused by name. It is not a physics model.
- **Behaviour change (RGB-only runs only):** a tool whose capability the backend lacks is withdrawn. On the simulator
  this affects `--no-depth` alone: `align_plan` reads depth and was still offered there in v0.3.2-v0.4.27 although the
  text the model gets said it was not. No task run with a model has used `--no-depth`.
- Unchanged for the model otherwise: tool definitions and the rendered manual are byte-identical to v0.4.27 in eight
  configurations (B601 default, with SAM3 and Contact-GraspNet, clean mode, spatial and full information, thin-object tools,
  classic tool set; ARX interactive, ARX classic); pinned by sha256 in the tests.
- Tests: 26 new (`test_backend_steps9_15.py`); six existing tests follow the new interfaces.
- Check in the simulator, no model (queue `_ops/t2s15b-check`, 2026-11-15, nine task runs, all passed). Seven compared
  field by field with the same job at v0.4.24 / v0.4.26 (`tools/baseline_compare.py`, results in
  `_ops/t2s15b-check-compare/`): B601 acceptance arrange_largest_number 29 and plug_in_charger 41, benches line_motion,
  first_moves and stop_conditions, B601 acceptance with `--no-depth`, ARX X5 acceptance. 370 receipts, 1,038,433 numbers
  compared, 0 different; the one non-numeric difference per run is the random observation id inside the table-plane record.
  Tool definitions of the default acceptance run equal those of the v0.4.24 run. The `--no-depth` run offers 19 tools
  (20 before), without `align_plan`, and stores no depth file. Also run and passed, without a same-version baseline:
  codex_replay (1819 recorded targets evaluated) and ARX play_tic_tac_toe 23 acceptance (`end_turn` offered).
  A first attempt at 13:04 was merged while another session's two model runs were using main and was taken back within
  a minute (COORDINATION.md); those runs ended with their source fingerprint unchanged.
- Still reaching into the session (not policy-facing, listed so nobody assumes otherwise): the bench and check scripts
  (`calibration_bench.py`, `cloth_bench.py`, `mechanism_checks.py`, `acceptance_checks.py`), `adapter.py` and the B601
  adapter (simulator start-up patches by nature), the stock executor's action object inside `line_motion.execute`
  (design note A22), the host recorder. `physics_step()` is still read for `executed_physics_steps` and the
  paused-while-thinking check; a real-robot backend has to supply a cycle counter or those fields have to be renamed
  (user decision, design note 3.6). A real-robot backend itself is not written.

## v0.4.27 — 2026-11-15 (experience records in eight parts; three more report fields behind a switch)

On November 15 the user requested eight experience fields covering context, task, subtask, target state, constraints,
motion, execution, and outcome. Mark missing information as unknown. The user also approved three report fields,
optional coordinates, integration on the main branch, and an on/off switch.
Recording and checks (experience library); Scheduling / Model for the report switch.

- New `tools/experience_records.py`: joins what a finished task run already recorded into one record per analysis round,
  in eight parts (situation, task, subtask, target state, constraints, motion, execution, effect), as JSON lines and as a
  Chinese text file. What was not recorded is written as a gap with the reason, never filled in; what does not fit goes
  under `unplaced`. Every part says whether the model saw it or the robot recorded it without the model looking.
- Reads an allow-list only (`config.json`, `task-instruction.json`, `public/history`, `public/observations/*/packet.json`,
  `receipts`, `program-runs/*/record.json`, token and request counts from `ledger`). No `private-*` file and not
  `trial-report.json` (it carries the offline evaluation).
- Coordinates are left out by default (user: the experience is to guide how another model thinks and solves a step):
  poses, positions and pixel lists become a mark, coordinate tuples in the model's own sentences too. Relative and scalar
  values stay (distance moved, how much of it upward, finger opening, steps, outcomes). `--keep-coordinates` keeps all.
- Primitive actions are tied to the tool call that caused them through the control-step count of the observation each
  tool result names; on the 18 acceptance task runs of 2026-11-13 all 768 action receipts were tied.
- Switch `--no-experience-records` (`launch_formal.py`, config `experience_records`, default on): after a model run the
  worker writes `<run>/experience-records/records.jsonl` and `records.zh.md` and a status file
  (`formal_worker.py`, next to the ledger step). The folder is a host file, not in the model's sandbox; a failure there
  never changes the run's result.
- Switch `--self-check-report` (`launch_formal.py`, config `self_check_report`, default off; `formal_cli.envelope`,
  `formal_cli.self_check_note`): the report gets three more fields, `target`, `target_state`, `previous_step_check`
  (whether the criterion the model itself wrote last round was met, with the IDs it bases that on). Wording approved by
  the user on 2026-11-15. It is no scoring or completion condition. With the switch off the reply format and the system
  text are byte-for-byte those of v0.4.26 (a test pins this). The records carry the three fields when present.
- Tests: `robodojo_generic/test_experience_records.py` (9).
- Not run with a model: no task run has used `--self-check-report` yet; whether it changes what the model does is not
  known and needs paired task runs. The experience start gate (`--todos-run-memory-hindsight`) is unchanged.

## v0.4.26 — 2026-11-14 (depth off: the host no longer stores depth either)

On November 14 the user requested a depth switch that also disables depth capture when off.
The option already existed as `--no-depth` (v0.3.2), but only withheld depth from the model; the host kept saving it.
Observations and tools / Simulation and robot integration.

- `--no-depth` (config `depth_camera: false`): the host-side sensor read no longer inspects the depth buffer
  (`ora-b601-pickup/sensor_diagnostics.py`, no `depth-validation.jsonl`, no private depth evidence), and the simulator-side
  observation writer no longer writes `depth-m.npy` or lists a depth file (`ORA/.../robodojo/observation.py`, edited in
  place outside this repository; original kept in the session scratchpad and visible in ORA's own `git diff`).
  With the option absent, behaviour is unchanged.
- Not changed: the simulator still renders depth together with colour (RoboDojo's camera pipeline); it is discarded
  in memory. What the model is told (`NO_DEPTH_MANUAL.txt`), the withdrawn tools (`mark_point`, `geometry_query`,
  `align_plan`) and the requirement `--model-backends disabled` (SAM3 and Contact-GraspNet off) are as in v0.3.2.
- This is an explicit, user-requested exception to the rule that full metric depth is provided and kept; such runs
  have no depth for later replay, scoring diagnostics or training data, and are labelled separately.
- Test: `test_v0426.py`.

Validation (no model, B601, standard acceptance check `arrange_largest_number 29 --privileged-scene-info --reach-map
--scene-truth-todos`): with `--no-depth` 7/7 checks passed, 28 observations, 0 depth files anywhere in the run
(`acceptance-15ab6624`); without it 7/7 passed, 28 observations, 169 depth files (`acceptance-71ffe509`). Offline tests
216 passed, 1 skipped, 2 known failures. Not run with a model.

## v0.4.25 — 2026-11-14 (experience library: four levels, written lessons, a summary after every batch)

On November 14 the user requested an experience library and a plan for extracting general planning and action details after each batch.
Recording and checks only (`tools/experience_extract.py`, new `tools/experience_library.py`, `tools/experience_summariser_brief.md`,
`robodojo_generic/test_experience.py`). No launcher, worker, tool or prompt code changed; `--todos-run-memory-hindsight`
is still refused at start, so nothing in this release can reach a model.

- Four levels, each category in exactly one: plan (planning: `task_procedure`, and the proposed `general_planning`), skill
  (method: `grasp`, `scene_recognition`), action (action details: `tool_use`), fact (robot facts: `robot_self`); `coordinates` stays
  a data level no sensor-only run receives. `general_planning` (planning habits that hold across tasks) is not one of
  the six categories the user decided on 2026-11-12; it is marked proposed and every lesson in it is flagged.
- The four defects found before any card reached a model (dataset schema `zoetic.experience.v2`):
  1. sources were almost all simulator-direct-read+source runs -> tool cards are counted separately for sensor-only runs
     and for simulator-direct-read runs, and `select` gives a run only the cards of its own kind;
  2. direct calls and calls inside a submitted program were added together -> headline numbers use direct calls only,
     calls inside programs are a line of their own;
  3. `select` kept cards about tools the run does not have -> cards about `scene_truth*` are held back from sensor-only
     runs even when no tool list is given;
  4. most cards came from old releases -> `TOOL_CHANGED` (`carry_to`, `place_and_release`: 0.4.22) leaves out calls
     recorded before a tool's result changed its meaning, and the card says how many.
  Also: a run driven through the file bridge (`claude-bridge/`, no isolation, no audit) is listed but never used.
- Written lessons (`experience_library.py`): `digest` writes one record per task run from `config.json`,
  `task-instruction.json` and `public/history` only; a summariser (brief in the repo) writes candidates; `ingest` checks
  them (evidence rounds exist, same robot and information mode, isolated and audited runs only, no scene coordinates in
  sensor-only text, task-procedure lessons cite their own task only; scoring wording is flagged, not refused), pools the
  evidence and writes `summary.zh.md` for the user. Status: candidate -> recurring (3 task runs; cross-task plan and skill
  lessons also need 2 tasks) -> approved (user, `decide`) -> verified; only approved or verified lessons pass `select`.
  `export` writes the folder one task run would receive, grouped by level (preview; `--include-unapproved` is for the
  user's reading only).
- First use, in the Test container under `work/ora-task-compat/experience/`: dataset `exp-20261114-5b342deb` (275 task
  runs scanned, 81 used, 22 counted cards) and `library/` with the two acceptance batches of 11-13 (`v0424-accept`,
  `v0424-accept-mem`, 18 task runs): 48 candidates from four summariser agents (Claude Opus, one per task), merged by
  the main session to 41 lessons (plan 8, skill 16, action 17); 22 recurring, 19 candidate, none approved.
- Tests: `test_experience.py` 13 pass (9 kept, 3 adjusted to the per-mode ids, 4 new).

Not done: mounting the selected files into the sandbox, the source list in the run manifest, the isolation check, the
paired model runs; a limit on how much one run is given (the preview for one task is 49 files, 42 kB).

## v0.4.24 — 2026-11-13 (per-run policy time limit as a switch)

User, 2026-11-13, on the acceptance batch: "90-minute limit". Scheduling `launch_formal.py`, `formal_worker.py`, `formal_tools.py`:
`--policy-time-limit-s` (60 to 3600, default 3600 = unchanged): the policy time after which no new round starts. It was
a constant. The value goes to the run config, to `request.json` and into the numbers the model already receives
(`policy_seconds_allowed`, `wall_time_s`). Host modes without a policy model do not read it.

Checks: offline tests in the main tree 214 pass, the 2 known `test_formal.py` failures unchanged. No-model simulator
checks (`_ops/v0424-check`, 6 task runs, all rc 0; run after the model batch below, on the same code): identical to the
v0.4.23 check runs in every compared file (343 receipts, 712,908 numbers, 0 different; only observation ids differ).

First task runs with a policy model on v0.4.22-v0.4.24: acceptance batch `_ops/v0424-accept` (9 runs, B601, sensor-only,
gpt-6-astra, standard speed, `--policy-time-limit-s 1320`, four lanes, 70 minutes in all): all nine ended with the
harness run checks passed and no worker traceback; clean-mode inputs carried none of the advice sentences and the same
19 tools; the limits paragraph carried the right budgets; the new result fields were returned and used. Findings for
the next release are in internal review 20261113-claude-v0.4.24 (among them: `place_and_release`
answers "held_object_lost" from a finger-gap change while the grip state still reads holding, and its advice names
`scene_truth` in sensor-only runs; the policy time counts tool execution, which was 31-66 % model time).

## v0.4.23 — 2026-11-13 (the seven defects of Codex's review of v0.4.22, and three protocol leftovers)

User, 2026-11-13, on Codex's review `codex-harness-review/audit-v0422-20261113-107335b6/REVIEW.md`: "fix confirmed issues".
Modules (plain groups): Scheduling, Observations and tools, Recording and checks.

Scheduling `tools/queue_runner.py`, `launch_formal.py`, `limits.py`:
- **R1** a queue restarted while a launcher was still waiting for the GPU lock or for free memory (up to 30 minutes, no
  status file with a pid and no worker yet) declared that living launcher dead after 180 s, freed its lane and could
  report STOP as finished; the launcher started its worker later anyway. Now the queue keeps the launcher's pid and
  kernel start time in its own state, the launcher writes a `starting` status (pid, start time) before it prints RUN,
  a reused pid is told apart by the start time, and a run with no recorded identity at all is never declared dead.
- **R7** the 4x default of `--task-time-limit` applies to every mode that calls a policy model (`formal`, `smoke`);
  until now `smoke` kept the original limit.
- **R3** `--clean --thin-object-tools` is accepted (it adds the tools `reach_map` and `surface_pinch`, so a
  "same tools, text differs" pair must be possible). `--clean` is still refused with `--protocol-notes` and
  `--grasp-journal`, which only add instructions.

Observations and tools `composite_tools.py`, `program_tools.py`, `pinch_tools.py`, `formal_cli.py`, `THIN_OBJECT_MANUAL.txt`:
- **R4** `place_and_release`: `retreated` is true only when the retreat move finished normally and the measured height
  gained is within `retreat_tolerance_m` of `retreat_m` (5 mm, or 10% of `retreat_m` if larger). v0.4.22 accepted a
  shortfall of max(1 cm, 20%) whatever the move's own outcome and did not say so (1.1 cm of 2 cm with `not_reached`
  came back as `retreated: true`). New result fields `retreat_shortfall_m`, `retreat_tolerance_m`,
  `retreat_move_status`. **Model-facing text changed** (tool description): "... the arm retreats only then. retreated
  is true only when the retreat move finished and the measured height gained is within retreat_tolerance_m of retreat_m
  (5 mm, or 10% of retreat_m if larger); retreat_measured_m, retreat_shortfall_m and retreat_move_status give the
  numbers."
- **R5** `carry_to`: the settle wait after the move is a stage of its own; a wait that fails or is cancelled gives
  `reached: false` with `failed_step.stage == "settle"`. Its result used to be dropped. `steps` still counts moves only.
- **R3 / R2 (text part)** the thin-object manual, the `surface_pinch` description and result note, and the note of the
  source mode (`scene_truth_todos`) carry guide marks: in clean mode their advice is left out, the interface facts stay.
  Without `--clean` these texts are unchanged byte for byte.
- Program protocol: a line that is valid JSON but not an object ends the program as `protocol_error` (it raised
  AttributeError and no program record was written); a `log` that is not a list no longer raises; a result that arrives
  after the total time limit is kept but reported as `stopped` / `wall_limit`, not `completed`.

Recording and checks `backend_isaac_scoring.py`:
- **R6** `met_within_original_tick_limit` was derived from the first tick with no sequential or triggered group left,
  which ignores counters that must stand at an exact number and end-only conditions; with the 4x default this field
  carries the comparison with the original rules. Now the host records the manager's state on the tick the original
  limit is reached (`state_at_original_tick_limit`: groups left, counters required / counted, environment failed flag;
  plain reads, no condition is evaluated) and the answer is three-valued: true, false, or null with the reason in
  `met_within_original_tick_limit_basis`. It is null for a run that goes beyond the original limit on a task with
  end-only conditions when everything else was satisfied at the limit: those conditions are evaluated once, at the end
  of the longer run. **So a 4x run answers the original-limit question for most outcomes, not for all.**
- `explained` keeps one row per registered condition (rows were shared by conditions with the same text).

Not changed, waiting for the user (rule conflict named by Codex and by Claude): the source mode
(`--scene-truth-todos`) still exports the task definition source, which contains the original success conditions. The
mode was defined that way on 2026-11-12 ("task source and success conditions"); the 2026-11-13 rule says scoring conditions do not go to
the experiment model outside long-term memory.

Corrections to the v0.4.22 check paragraph below (Codex): besides the renamed and added fields, the motion timeline of
the plug_in_charger acceptance run has 355 sampled rows against 354 (first and last time equal; the row count of that
file depends on wall-clock sampling and also differed between earlier releases). The comparison covers receipts,
observation packets, the main physics record, reports and calibration results; it does not cover
`private-drive-diagnostics` of the three bench runs, images, depth or video, and its 712,554 numbers include values that
reports repeat.

Checks: offline tests in the main tree 213 pass, the 2 known `test_formal.py` failures unchanged (`test_v0423.py` new,
16 tests, each reproducing one of Codex's cases). No-model simulator checks after the merge (`_ops/v0423-check`, 6 task
runs, all rc 0, compared with the v0.4.22 check runs in `_ops/v0423-check-compare/`): 343 receipts with the same status
and tick counts; receipts, observation packets and the main physics record identical number for number. Differences,
all intended: (1) `evaluations` of the first unmet condition in four runs now equals the number of ticks of the run
(279, 1480, 302, 1255 ...) where v0.4.22 showed the sum over all conditions with the same text (431, 2466 ...);
(2) new readout fields `state_at_original_tick_limit`, `met_within_original_tick_limit_basis`, `private_steps_at_end`,
`applied_tick_limit`; in the three bench runs that go past the original limit the state at that tick was recorded;
(3) the place sequence of the three acceptance runs lists the `settle` stage; (4) observation ids; (5) the sampled
motion timeline has 356 rows against 355 (plug_in_charger) and 143 against 146 (ARX), as between earlier releases.
Not covered by the comparison: `private-drive-diagnostics` of the bench runs, images, depth, video. Not checked with a
model: no task run with a policy model has used v0.4.22 or v0.4.23 yet. Not checked live: a queue restart while a
launcher waits for the GPU (unit test on the decision function only).

## v0.4.22 — 2026-11-13 (clean mode; task time limit switch; limits told to the model; measured tool results; Codex review 3)

On November 13 the user defined the goal as building a dataset and instruction set, with a clean baseline that disables all added advice. The task tick budget should be configurable,
including an option for the original RoboDojo limit. On the limits, tell the model which apply. On carry_to and the
gripper: report measured values and let the model judge; on Codex's three new gaps: "revise".
Modules (plain groups): Scheduling, Observations and tools, Execution, Recording and checks.

What the model is told (Scheduling, Observations and tools):
- **Clean mode** `--clean` (`prompt_mode.py`, new): leaves out every piece of advice we wrote — in the manuals
  (`[[guide]]` marks), the tool notes and descriptions (`guide()`), tool results, and two upstream field texts
  (`formal_tools.CLEAN_PHRASES`). Kept: the original task sentence, what is needed to call a tool and read its result,
  facts about robot, sensors and limits, the reply format. The tool set is a separate axis. `--clean` cannot be combined
  with `--protocol-notes`, `--grasp-journal`, `--thin-object-tools`. Without `--clean` the manuals, the primitive tool
  descriptions and the calibration notes are byte-identical to v0.4.21 (`test_v0422_text_pins.json`).
- **Completion hints removed in every mode**: "start the way home while enough ticks remain, because the episode ends
  with the arms where they are when the ticks run out" (`composite_tools.notes`, sent in all 111 rounds of batch
  sensor-memory-B although task notes were off); the turn rule in the `end_turn` description and its result note; the
  mention of `scene_truth` ("in oracle runs") in the `run_program` description of sensor-only runs.
- **Limits sentence** (`limits.py`, new; both modes): tick length, task budget and which rule sets it, action deadline,
  length and speed of a straight move, workspace box, gripper travel per tick, program limits, and which of these come
  from RoboDojo and which from the harness. The same table goes to `motion-options.json` (`limits_in_force`).
- "half speed" is now "reduced speed": the gentle moves run at 0.02 of 0.05 rad per tick (`round(2.5)` is 2).

Scheduling `launch_formal.py`, `formal_worker.py`, `limits.py`:
- `--task-time-limit robodojo | <N>x | <seconds> | none`. **Default (user 2026-11-13): `4x` the task's original tick
  budget in `--mode formal` (task runs with a policy model); `robodojo` in the host modes (acceptance, calibration, ...),
  so the no-model checks are unchanged.** The private scoring readout keeps reporting whether success came within the
  original limit (`met_within_original_tick_limit`), so one run answers both questions. Model runs from v0.4.22 on are
  therefore not comparable on time with earlier ones unless started with `--task-time-limit robodojo`.
  `--native-step-limit-scale` still works (and keeps its own value when given); the two cannot be combined.

Observations and tools `composite_tools.py`, `program_tools.py`:
- `carry_to`: result has `error_xyz_m` (target minus measured end point, per world axis); new argument `accept_error_m`
  (0.002-0.05, default 0.015) sets what counts as reached. The description no longer says "2 cm steps" (with line motion
  it is one streamed move).
- `place_and_release`: reports `gripper_opened` (measured: the finger opening grew by 4 mm or stands at the open end),
  `finger_gap_before_open_m` / `finger_gap_after_open_m` / `finger_opened_by_m`, `open_command_status`, and `retreated`
  with `retreat_measured_m` (Codex E1: `retreated: true` was unconditional). The arm retreats only when the fingers
  opened; a retreat that stops early interrupts the round. **`released` is gone**: the tool does not know where the
  object is. `status()` in programs reads `gripper_opened` / `retreated`. Host-side readers accept both field names.
- Codex E2: an open command that did not reach its target is no longer remembered as applied, so asking again is
  dispatched instead of answered with `no_op`. A close that stops on an object is remembered as before.
- Codex B1 `program_tools.py`: writes to the program are non-blocking with a deadline (`_write_line`); a program that
  does not read a large result ends as `program_not_reading` instead of holding the host past every limit.

Execution `formal_execution.py`:
- Codex E3: after a fault the arm is held first and the diagnostic is written second, each on its own; a failed
  diagnostic write is counted (`fault_handling_problems`) and no longer skips the hold.

Scheduling `tools/queue_runner.py`:
- Codex Q1: a restarted queue releases a run whose launcher and workers are gone (`ORPHANED`, after 180 s; the job is
  not restarted automatically).

Recording and checks `backend_isaac_scoring.py`:
- The private readout lists every remaining condition (`original_conditions_still_unmet.explained`): name and arguments,
  the evaluator's own last result, how often it was asked, first and last tick it held; either-or conditions with all
  alternatives; later groups marked as not being checked yet. It listens to the evaluator's own calls and asks nothing
  extra. `environment_success_flag` is described as the simulator's "not failed" flag.

Not changed, recorded in internal review 20261113-claude (user: leave for now): the recover-home tick
estimate without detours, recover from a pose next to a tool, rotate moves that do not interrupt the round, skipped
calls stored with string arguments. Not switchable yet: the gripper's 20%-per-tick rule (RoboDojo control code) and the
harness motion limits (speed, move length, action deadline); they are told to the model.

Checks: offline tests in the main tree 198 pass, the 2 known `test_formal.py` failures unchanged (`test_v0422.py` new,
15 tests). No-model simulator checks after the merge (`_ops/v0422-check`, 6 task runs, all rc 0, compared with the
v0.4.21 check runs in `_ops/v0422-check-compare/`): 343 receipts with the same status and tick counts, 102,055 receipt
numbers and 712,554 numbers in all compared files (physics record, observation packets, calibration results) identical,
0 different. The only differences are the intended ones: `place_and_release` in the acceptance reports has
`gripper_opened` / `finger_opened_by_m` / `retreated` / `retreat_measured_m` instead of `released` (measured in the three
acceptance runs: opening gain 52-62 mm, retreat 57 mm); new `explained` in the scoring readout; new `limits_in_force`
and `rule` in `motion-options.json`; observation ids. These six runs are the baselines for the next release. Not checked
with a model: no task run with a policy model has used v0.4.22 yet (clean mode, the 4x default, the new result fields
as the model reads them).

## v0.4.21 — 2026-11-13 (task notes off by default; the 12 defects of Codex's two module reviews)

On November 13 the user withdrew scoring hints outside long-term memory and requested removal of three older notes. On Codex’s
findings: "fix". Modules (plain groups): Scheduling, Model, Observations and tools, Execution, Recording and checks.

What the model is told (Scheduling):
- `protocol_notes.py`, `launch_formal.py`: the task notes are **not given by default** any more (`--protocol-notes` is
  off). That removes the `play_Xylophone` lift note added in v0.4.20 (deleted from the file) and the three older ones:
  the return-home convention for 11 tasks (default since v0.3.0), the `play_tic_tac_toe` turn protocol and the
  `press_by_number` procedure. Their texts stay in the file so that v0.3.0-v0.4.20 runs can be reproduced with
  `--protocol-notes`. Rule: scoring and completion conditions reach the experiment model only through long-term memory.
  **Results of these tasks from v0.4.21 on are not comparable with earlier ones** (11 of 12 tasks need the arms home for
  the original success; the model is no longer told). The `end_turn` tool description still says how that tool works.
- Observation images stay 640x480, the simulator's native output (user, same day).

Codex review 1 (`.isaac-test-data/work/codex-harness-review/review-20261113-82bdba18/REVIEW.md`):
- F1 Observations and tools `program_tools.py`: `status()` uses a success set. For a result that went through the action channel `ok`
  needs `reached` or `completed`; `planner_failed` (221 of 7,935 sampled recorded actions) and `aborted` read as ok before.
- F2 Observations and tools / Execution `composite_tools.py`: `place_and_release` reports `released: false` (`open_not_confirmed`, measured
  fingers) and does **not retreat** when the open command did not reach its target. Before: `released: true` and a
  retreat. In 323 sampled open commands 12 ended that way, with the gripper measurably stuck part-open.
- F3 Execution `formal_execution.py`: a failed frame capture or result-file write can no longer leave the action channel
  taken; the action gets a terminal state, capture errors are counted (`recording_errors`) and saved privately.
- F4 Model / Scheduling `formal_cli.py`: when a failed attempt costs the conversation (no copy to roll back to), the retry is sent
  the full input again (tool list, digest of earlier rounds, `conversation_restarted`).
- F5 Observations and tools `formal_io.py`: `read_artifact` opens with `O_NONBLOCK`; a FIFO is refused at once instead of blocking.
- F6 Scheduling `formal_worker.py`, `formal_cli.py`: a malformed item in `tool_calls` (`{}`, `42`, no name, no arguments) is a
  refused call reported to the model, not the end of the task run.
- F7 Recording and checks `tools/baseline_compare.py`: the skip list matches whole name parts. `released`, `place_and_release`,
  `release_fingertip_m`, `self_collision_path`, `inter_arm_collision_path`, `path_clearance`, `path_used` are compared now.
- F8 Recording and checks `backend_isaac_scoring.py`: the first-met tick counts triggered condition groups too (a task with only
  triggered groups never got one). The final reward was never affected. The text pin in `test_backend_step7.py` is updated.
- F9 Recording and checks `storage_maintenance.py`: the command lines of the tool itself and of the processes that started it are
  not counted as a use of the run (an absolute run path was refused for that reason alone); cwd, open and mapped files
  of those processes are still checked.

Codex review 2 (`.../recheck-20261113-fc07d3c3/REVIEW.md`):
- N1 Scheduling `tools/queue_runner.py`: queue state is written through a temporary file and a rename, and read tolerantly
  (first JSON value), so a state that got shorter no longer breaks a restart; state files with an old tail still load.
- N2 Observations and tools `program_tools.py`: the host's stop is final. After a limit the program gets one bounded wait (2 s) to hand
  back result and log, then it is ended; a program that ignores the stop is marked `stop_ignored_by_program`.
- N3 Recording and checks `tools/render_review_video.py`, `tools/delete_motion_frames.py`: inside an action every frame is shown for
  its full simulated time (it was cut at 0.5 s); the report records timeline and encoded length and whether they match;
  the frame-deletion gate requires that match. Videos rendered before v0.4.21 may play sparse stretches too fast; they
  were not re-rendered, and their frames are kept by the stricter gate.
- Wording (Codex): the v0.4.20 check below compared receipts, observation packet fields and physics rows as far as they
  were recorded. The two bench runs record no physics rows and keep one observation packet; RGB-D file contents are not
  compared by the tool. Codex compared 206 fields the old filter had skipped: all equal.
- The ledger test that shortened a file in place (failed on the data mount) now replaces the file whole.

Tests: 16 new (`test_v0421.py`, `test_v04.py`, `test_composite.py`), each failing before its fix. Key code changed:
qualification proofs from before v0.4.21 no longer apply.

Check (`_ops/v0421-check`, compare in `_ops/v0421-check-compare/`, made with the fixed comparison tool): 6 no-model runs
(B601 acceptance x2, `line_motion`, `first_moves`, `stop_conditions`, ARX acceptance) against the same baselines as
before: 343 receipts, 102,055 receipt numbers, 0 different; statuses, observation packet fields, recorded physics rows
and the offline evaluation numbers equal. The fields the old filter skipped (release results, path and collision
results) are part of this comparison. Differences are the intended ones only: `protocol_notes` true -> false in the
mode report, the new report fields, the readout text, `stop_reason` on cancelled `carry_to`. Scope as in the wording
note above: the three bench runs record no physics rows and keep one observation packet; RGB-D file contents are not
compared. Full suite on main: 180 pass, the 2 known `test_formal.py` failures unchanged. No run with a model.

## v0.4.20 — 2026-11-13 (fixes for the problems found in the sensor-memory-A batch; user: "fix the known issues first")

Modules (plain groups): Observations and tools, Execution, Recording and checks, Scheduling.

Source of the list: `collab/notes/20261113-analysis-sensor-memory-A.md`, question 6. Each fix names the record it came from.

- Observations and tools, `carry_to` (`composite_tools.py`): `reached` is true only when every step executed **and** the measured end
  point is within 1.5 cm of the target. Before, a move cut short by the robot's own collision screen 11-14 mm from the
  target came back `reached: true` next to a `failed_step` (xylophone memory-on rounds 11 and 12, sweep_blocks e30d377d
  round 26). New fields `within_tolerance`, `tolerance_m`, `stop_reason`; the tool description now states the 1.5 cm.
  Consequence: in those cases the rest of the round is skipped so the model re-plans (same rule as any stopped move).
- Observations and tools, `run_program` (`program_tools.py`): `status()` and the per-call digest read `action_result.state`. An action the
  execution layer refused (`state: "failed"`, no inner result) used to read `ok: true` (sweep_blocks 4209628e round 24,
  `recover_pose` after the episode had ended). `status()` now returns `action_state` and the error code and `ok: false`.
- Execution / Observations and tools, `recover_pose` (`composite_tools.py`, `robots/b601.json`): the result carries `recover_cost`: largest
  joint travel to the stored start joints, estimated control ticks, ticks left before it started, and a warning when
  fewer were left than estimated. The policy manual says that the way home costs ticks and that the episode ends with the
  arms where they are when ticks run out. B601 rate `motion.recover_rad_per_tick = 0.065` is from 14 `recover_motion`
  receipts of that batch (0.066-0.077 rad per tick; lower end used). ARX has no measured rate: its estimate is `unknown`.
  The motion itself is unchanged: it still starts, because part of the way home is no worse than none.
- Scheduling, task procedure note (`protocol_notes.py`): `play_Xylophone` gets the lift between strikes from the original task
  source (`is_lift(mallet, z_threshold=0.025)` between keys), in the same way `press_by_number` already states "release
  each press fully". Both task runs of the batch struck all eight keys in order, lifted 1.7-2.3 cm, and scored one key.
  This changes what the model is told for this task: results before and after are not comparable for it.
- Recording and checks, ledger (`tools/run_ledger.py`):
  - `continues_previous_round` compares conversation items with null-valued keys left out. On resume the CLI writes
    reasoning items with `"content": null`; inside the round the key is absent (same id, same encrypted content). The four
    memory-on runs went from 6/12, 3/14, 18/26, 11/20 rounds marked continued to 11/12, 13/14, 25/26, 19/20 (all but the
    first round, equal to the resume count). Token and request totals unchanged.
  - A request with no response on record gets `response_on_record: false` and `waited_without_response_s` (time until the
    CLI's next request); rounds and totals carry the count and the seconds. Xylophone memory-off round 11: 1 request,
    964.8 s. No timeout was added (project rule: no hard timeout on a model call).
  - Ledger files are written through a temporary file and a rename (the data mount does not shorten a rewritten file).
- Scheduling, `trial-report.json` (`formal_worker.py`): `harness_checks_passed` (same value as `passed`) and `passed_means`, which
  says it is about the harness run and not the task. `passed` stays for the tools that read it.
- Not changed, need a decision: image size (packets are 640x480, the project rule text says 1280x960); the coin that is
  inside the bank but 1.8 mm under the scorer's reference point; `sweep_blocks` text asks for a handover that is not scored.
- Tests: 7 new (carry_to, recover cost, refused action in a program, xylophone note, null keys on resume, request without
  response, whole-file replace). Key code changed: qualification proofs from before v0.4.20 no longer apply.
- Check (`_ops/v0420-check`, `_ops/v0420-arx-repeat`, compare in `_ops/v0420-check-compare/`): 5 no-model runs. B601
  acceptance, `stop_conditions` and `line_motion` are identical to their baselines in every receipt, observation packet
  and physics row (253 receipts, 64,006 receipt numbers, 0 different); the only differences are the new fields
  (`harness_checks_passed`, `passed_means`, `stop_reason` on the four cancelled `carry_to` calls). ARX acceptance: the
  first run differs from the baseline in 13 numbers, all in one unused IK candidate of one action (candidate 17 of
  receipt 1; statuses, ticks, observation packets and all 61,600 physics numbers identical); the repeat on the same
  version is identical to the baseline (25,028 numbers, 0 different). First time this ARX run did not repeat exactly in
  six comparisons; same kind of GPU IK variation as the B601 press bench, now seen on ARX too.
- Recovery estimate against these runs: 1.37 rad estimated 23 ticks, took 22; 2.91 rad estimated 46, took 37 (errs high,
  as intended). ARX reports `unknown`.
- Process notes: the merge into main happened while Codex was reviewing the main copy with a pinned HEAD (bbab68d) and 51 s
  after another session had started a simulation from it; both were told (`collab/inbox/`). The check queue was started
  by a forked session of this one, with this session's queue file.

## v0.4.19 — 2026-11-12 (stopping, per-step record, scoring and the line executor's hook go through the backend interface; user: "approved")

Modules (plain groups): Execution, Simulation and robot integration, Recording and checks, Scheduling.

Design note steps 5-8. Each item is the same code doing the same thing at the same moment; what changed is where it lives.

- Execution / Simulation and robot integration, stopping an action (step 5; `formal_execution.py`, `backend_protocol.py`, `backend_isaac.py`,
  `line_motion.py`): the rule that stops a running action (cancel request, per-action tick deadline, wall deadline, the
  host check's cancel-after-N-ticks) is `backend_protocol.StopCondition`, pure Python. `ActionChannel` owns one and hands
  it to `session.backend.guard_control(stop)`; the backend asks it once per control period inside its control loop. The
  channel no longer replaces the session's control loop itself. The line executor calls `session.backend.run_control`.
- Recording and checks / Simulation and robot integration, per-step record (step 6; `formal_execution.py`, `backend_isaac.py`, `formal_worker.py`): the
  `Recorder` subscribes with `host.subscribe_physics(on_step)` instead of wrapping the simulator's step function, and
  reads object poses and raw camera frames through the host face (`object_poses()`, `camera_frames()`). Hooks installed
  earlier (B601 drive diagnostics) still run first.
- Recording and checks / Simulation and robot integration, scoring (step 7; new `backend_isaac_scoring.py`): `OfflineEvaluation` moved out of
  `formal_execution.py` without a change to its text (pinned by a test); the coordinator starts it with
  `host.start_scoring()`. `formal_execution.py` no longer touches the reward manager.
- Execution / Simulation and robot integration, line executor (step 8; `line_motion.py`, `backend_isaac.py`): `line_motion.install` registers the
  strategy with `session.backend.route_pose_targets('line', applies, run)`; the hook into the stock executor is set in the
  backend. Still coupled (design note A22): the line executor works on the stock executor's own execution object.
- Not moved yet: session side attributes used as parameters (`line_table_z`, `line_speed_scale`, `line_goal_joints`),
  kinematics handles, task events, the simulator-direct-read channel, the tool registry, episode-limit writes.
- Tests: 162 pass (37 new: each step is compared with the previous code kept verbatim), the 2 known `test_formal.py`
  failures unchanged. Key code changed: qualification proofs from before v0.4.19 no longer apply.
- Check (`_ops/v0419-check`, compare in `_ops/v0419-check-compare/`): 7 no-model runs. Six are identical to their
  baselines (B601 acceptance x2, line_motion, first_moves, ARX acceptance against v0.4.10; `stop_conditions` against
  v0.4.18): 460 receipts with the press bench below, 740,459 numbers, 0 different.
- The press-on-table bench (`push_T 36`, `table_contact,table_sweep`) does not repeat exactly on one version: three runs of
  v0.4.19 gave one run identical to the v0.4.16 / v0.4.17 runs (117 receipts, 28,354 numbers, 0 different) and two runs
  that each differ from it and from each other. All diverge at the same action (receipt 44, right arm,
  `line_partial:no_valid_endpoint`): robot state and command targets before it are bit-identical, the planned joint
  target differs by about 4e-6 rad, i.e. the GPU IK result itself varies. Not caused by this version; use this bench for
  regression only with a repeat, never as a single pair.

## v0.4.18 — 2026-11-12 (no-model check for stopping an action part-way; user: "approved")

Modules (plain groups): Recording and checks.

- Recording and checks (`calibration_bench.py`): new bench plan `stop_conditions` (`--mode calibration --calibration-plans
  stop_conditions`). It stops actions on purpose and records what the execution channel returns: cancel after N control
  ticks, the per-action tick deadline (shortened for one call) and the wall-clock deadline (set to 0 for one call), on
  single-arm moves through the line executor, a joint-space return, a two-arm move, the gripper, a wait and two
  composites (`carry_to`, `grasp_and_verify`). Each row keeps the returned state and code, physics steps, where the arm
  ended, how far the joints moved in the next 20 held ticks, and whether an ordinary move works afterwards.
- Why: the cancel and deadline branches were not reached by the five standard no-model runs, and the old mechanism check
  script no longer runs. This plan is the regression for moving the stop conditions behind the backend interface.
- No behaviour change outside the bench. Not covered by this plan: skill sequences (need SAM3 / Contact-GraspNet), the
  exception branch of `ActionChannel.execute`, ARX X5.
- Tests: 125 pass, the 2 known `test_formal.py` failures unchanged.

## v0.4.17 — 2026-11-12 (holding at the measured position goes through the backend interface)

Modules (plain groups): Execution, Simulation and robot integration.

- Execution (`formal_execution.py`): `ActionChannel.hold_measured` now calls `session.backend.hold(arms, 'arm' | 'gripper')`;
  the reads and drive writes it made are the body of that backend method, unchanged and in the same order.
  (`line_motion.py`): when a streamed move ends early, the remembered arm target is set through
  `session.backend.retain_arm_target(arm, joints)` (same write).
- Simulation and robot integration (`backend_isaac.py`, `backend_protocol.py`): `retain_arm_target` added. Drive targets (`prev_control`,
  `set_joint_position_target`) are now written only in `backend_isaac.py`; a test fails if another module does.
- v0.4.16 check (`_ops/v0416-check`, compare in `_ops/v0416-check-compare/`): 5 no-model runs against the v0.4.10
  baseline, 674,131 numbers compared (receipts, observation packets, physics record rows, scoring, reports), 0 different.
- Tests: 125 pass, the 2 known `test_formal.py` failures unchanged. Key code changed: qualification proofs from before
  v0.4.17 no longer apply.

## v0.4.16 — 2026-11-12 (time, budget and robot state are read through the backend interface; user: "ok proceed")

Modules (plain groups): Execution, Simulation and robot integration, Observations and tools, Scheduling, Recording and checks.

- Simulation and robot integration (`backend_protocol.py`, `backend_isaac.py`): two narrow reads added, `physics_step()` (exactly
  `int(session._clock())`) and `backend_seconds()` (that step x 0.004). Still forwarding only.
- Execution (`formal_execution.py`, `line_motion.py`), Observations and tools (`formal_io.py`, `formal_tools.py`, `program_tools.py`,
  `composite_tools.py`), Scheduling (`formal_worker.py`): every read of the physics step, simulation seconds, control ticks
  used / allowed, robot state (`_proprioception`) and joint velocity / applied effort now goes through `session.backend`
  (design note steps 2 and 3). Same underlying calls in the same order, same arithmetic. No fallback: code without an
  attached backend fails.
- Not moved yet (listed with exact counts in `test_backend_step2.py`): writes (episode limits, bench tick reset, drive
  targets on hold, the control-loop and per-step wrappers), the scoring guard that runs every tick, the camera retry
  during reset (runs before the backend exists), and the host check / bench scripts.
- Recording and checks (`tools/baseline_compare.py`): also compares every observation packet in publishing order and the private
  physics record row by row. (`tools/experience_extract.py`): model name read from `request.json`.
- Tests: `test_backend_step2.py` (static scan with an allow-list, accessor equality on a fake session); 123 pass, the 2
  known `test_formal.py` failures unchanged. Key code changed: qualification proofs from before v0.4.16 no longer apply.

## v0.4.15 — 2026-11-12 (experience dataset builder; user: "ok proceed … start")

Modules (plain groups): Recording and checks.

- Recording and checks (`ora-task-compat/tools/experience_extract.py`, new): reads the records of many task runs and writes an
  experience dataset (`manifest.json`, `sources.json`, `events.jsonl.gz`, `cards.json`, `cards.zh.md`, `for-model/`).
  Built categories: tool use (`tool_use`, one card per tool, one for "after a move that did not reach its target", one for
  several calls in one reply) and robot (`robot_self`: how arm moves end, gripper readings). The other four
  categories (grasp, scene recognition, task procedure, coordinates and dimensions) are declared with their rules but produce no card yet.
- The three user decisions of 2026-11-12 are enforced in the tool and written into every manifest: (1) only what the model
  itself was given during the run (`public/history`); files named `private-*` are never opened, so no offline score;
  (2) no scene coordinates in cards — cards hold counts, codes, ticks, joint names and finger readings; a card of kind
  `coordinates` may only go to a simulator-direct-read run; (3) robot / tool / grasp / scene-recognition experience may
  come from every task run, task-procedure experience only from the same task with another layout.
- `select(cards, robot, mode, task, layout_id, tools, sources)` returns the cards a task run may get and the ones held
  back with the reason. Nothing calls it from a run yet.
- Cards state counts, not conclusions; each lists its source task runs, harness releases, models, information modes and
  up to five example rounds. Task runs without a recorded harness release or robot are listed in `sources.json` but do not
  feed cards; `--since` restricts cards to newer releases.
- `memory_modes.REMAINING` text for `--todos-run-memory-hindsight` updated (what is left: read-only mount of the selected
  cards, source list in the run manifest, isolation check, one paired model run). The switch is still refused.
- Tests: `test_experience.py` 9. No code on the run path changed except that message string.

## v0.4.14 — 2026-11-12 (single-run memory usable; user: "do it now")

Modules (plain groups): Model, Scheduling, Recording and checks.

- `--single-run-memory-hindsight` can start a run. The model then works in one continuous CLI conversation for the whole
  task run (each round is still a new process that resumes the thread kept in `<run>/private-cli-home/`).
- Scheduling / Model (`formal_cli.policy_input`, split out of `policy_call`): in that mode the digest of earlier rounds is not sent;
  once the conversation exists the tool list and history index are not repeated; the system text says so and is the same
  in every round (it is the cached start of the conversation). A memory-guard notice goes into the prompt instead of the
  system text. With the switch off the round input is built exactly as before.
- Recording and checks (`tools/run_ledger.py`): per round `continues_previous_round` (the first request starts with everything the
  previous round's last request contained) and `first_request_cached_share`; token sums keep the known part when one
  request reported no numbers.
- Model (`native_codex.py`), found by the first two runs with the switch (`deposit_coin/smoke-1e2480d8`, `smoke-53db0875`,
  both stopped in round 1 with `opaque_context_not_observed`): the gateway accepted encrypted reasoning only if it had seen
  it in the current call; a resumed conversation carries the earlier rounds' items. In a conversation the gateway now also
  accepts what the gateways of earlier rounds of the same run saw (kept host-side as SHA-256 in
  `private-cli-observed.json`, never mounted). Without a conversation the rule is unchanged. **This relaxes a gateway rule
  for memory runs; the user is told.**
- After an independent review: the kept CLI home must be `private-cli-home` next to the session's audit directory (any
  other path is refused); `memory-events.jsonl` records a missing or changed thread, a rollback, a conversation that had
  to be given up; rollback never raises; symbolic links in the CLI home are removed after every call; a round that cannot
  continue the conversation gets the digest and tool list again and is told so; the ledger step cannot break teardown.
- `--todos-run-memory-hindsight` is still refused by the launcher.
- Tests: `test_memory.py` 19. Key code changed: qualification proofs from before v0.4.14 no longer apply.

## v0.4.13 — 2026-11-12 (groundwork for the memory switches; user request 2026-11-12. No switch can start a run yet)

Modules (plain groups): Model, Scheduling, Observations and tools, Recording and checks.

- Model (`ora-codex-cli/runtime/native_codex.py`): a model call may carry `conversation` = the CLI home of this task run
  (host directory inside the run, mounted as the sandbox CLI home) and the thread to resume. First round: the session is
  kept instead of `--ephemeral`; later rounds: `exec resume <thread>`. The reported thread id is audited
  (`native_conversation`) and returned. The command line is built by `cli_argv()`; without `conversation` it is item for
  item the v0.4.11 one (test). Measured without the simulator (`_ops/resume-probe-20261112T153511-gpt-6-astra`): a new
  process resumed the conversation and answered from it; with an unchanged output format 15,872 of 16,128 input tokens
  were cached. A different output format between two calls gave 0 cached tokens: the reply format must stay the same.
- Scheduling (`memory_modes.py`, new; `launch_formal.py`; `formal_worker.py`): `--single-run-memory-hindsight` and
  `--todos-run-memory-hindsight` exist and are written to `config.json` with a plain description, but the launcher refuses
  to start a run with either until its path is finished (message names what is missing). `Conversation`: thread state per
  run, a copy of the CLI home after each finished round, rollback before a retry. `Experience`: contract only.
- Observations and tools (`formal_io.py`): the memory statement of `public/task/manifest.json` comes from `memory_modes`; with both
  switches off the two values are the ones written since v0.2.
- Model / Scheduling (`formal_cli.py`): the conversation is passed to the model call; a failed or voided attempt is rolled back.
- Recording and checks: a run with model calls builds its `ledger/` at the end (`ledger-status.json`; a failure there does not
  change the run's result); the ledger records the conversation state of each round.
- Tests: `test_memory.py` (11). Key code changed: qualification proofs from before v0.4.13 no longer apply.

## v0.4.12 — 2026-11-12 (backend interface shell, complete tool-call record, run ledger; user approved 2026-11-12)

Modules (6 plain groups; old numbers in brackets): Simulation and robot integration (M10), Observations and tools (M05), Recording and checks (M13).

- Simulation and robot integration · backend interface (`robodojo_generic/backend_protocol.py`, `backend_isaac.py`; T2 step 1): narrow protocol types
  (PolicyBackend, KinematicsService, HostPrivate, capability table, backend time, episode budget) and an Isaac/RoboDojo
  backend that only forwards to the calls the harness already makes. `formal_worker` attaches it after `session.start()` and
  writes `backend-info.json` (host file). No call site uses it yet: behaviour unchanged. The files sit flat next to the other
  modules (not in a `backends/` folder) so the source fingerprint covers them.
- Observation and tool layer (`formal_tools.TaskTools.invoke`): every tool call, including the ones a model-submitted program makes,
  is written with arguments and result (or the exception) to the host-private `private-tool-calls.jsonl`. Before, calls made
  inside `run_program` to harness tools had a name and timing only (130 of 187 calls in `sweep_blocks/formal-b27c32a8`).
  Nothing the model sees changes. Older runs cannot be completed after the fact.
- Recording and checks · `tools/run_ledger.py`: joins a finished run's audit, call records, round history and tool logs into
  `ledger/index.json` and `ledger/round-NNNN.json` (what the host sent, each single request with new input / produced items /
  commands and outputs / time / tokens, the reply, tools run at top level and inside programs). Provider numbers only;
  a number that was not returned is `unknown`. Flags a rewritten earlier context and encrypted-only reasoning.
- Tests: `test_backend.py` (15), `test_ledger.py` (5). `test_formal.py` still has the 2 failures it had on v0.4.8.
- Key code changed (`formal_worker.py`, `formal_tools.py`): qualification proofs from before v0.4.12 no longer apply.

## v0.4.11 — 2026-11-12 (T4 follow-up after the first short run, `deposit_coin/smoke-c830506f`)

- Gateway: `session-id` and `thread-id` (the names the CLI really sends; v0.4.10 listed `session_id` / `conversation_id`,
  which never occur) are forwarded too. The values of `originator`, `x-codex-beta-features`, `x-codex-turn-metadata` and
  `x-openai-internal-codex-responses-lite` are written to the private audit but not forwarded.
- Measured with v0.4.10: `x-codex-turn-state` is returned on the first request of a call and sent back from the second
  on; 1 of 8 follow-up requests reused the previous prefix (before: 0 of 62).

## v0.4.10 — 2026-11-11 (hand-off task T4: prompt-cache misses inside a round)

- Audited gateway (`ora-codex-cli/runtime/native_codex.py`): six CLI session-routing request headers (`session_id`,
  `conversation_id`, `x-client-request-id`, `x-codex-turn-state`, `x-codex-routing-hint`, `x-codex-window-id`) are passed to
  the Codex backend and four response headers (`x-codex-turn-state`, `x-models-etag`, `x-openai-request-id`, `x-request-id`)
  are passed back to the CLI. Before, the gateway sent only its own Authorization / Content-Type and returned only
  Content-Type. Request bodies are unchanged; nothing the model sees changes.
- New audit event `native_gateway_request_headers` (values of forwarded headers, names only of all others);
  `native_response_status` carries `returned_headers`. Credentials are never forwarded from the CLI nor written to the audit;
  the gateway's own Authorization, account id and User-Agent cannot be overridden. Nothing is forwarded to DeepSeek.
- The header names come from the CLI binary, not from documentation. Whether the backend uses them for cache routing is
  checked by a short run; see the T4 report.

## v0.4.9 — 2026-11-11 (hidden table height removed from runs without scene truth; hand-off task T1)

- Runs without `--privileged-scene-info` no longer read the table from the running scene. Two places did, in every mode:
  `line_motion.install` took the table top from `scene_truth` for the dip rule (since v0.4.5), and the planner table slab took
  its thickness from the composed scene config (since the table-proxy correction). Both now use the declared cell constant in
  `workstation.py` (top 0.765 m, thickness 0.05 m; source text included). Truth runs keep reading the scene.
- The numbers are the same as before in every readable RoboDojo layout (2,525 files), so motion decisions do not change; what
  changes is where the number comes from. `test_v049.py` fails if a layout's table differs from the declared constant.
- `config.json` carries `table_plane` (kind, top, thickness, source); `motion-options.json` carries the plane the executor
  used; `source-manifest` carries what the planner slab was built from (`table_proxy`).
- `truth_tools.scene_truth` raises `SceneTruthNotAllowed` unless the run is a truth run or the caller is a host bench without a
  policy model (`host_bench=True`: calibration bench, physics device bench).
- A real or differently built cell sets `table_plane_override` (`table_top_z_m`, `source`) in the run config.
- New `--table-plane depth_estimate` (runs without scene truth): the dip rule uses the largest horizontal plane in the first
  head depth image, searched within 0.10 m of the declared height (without that window a badly tilted calibration made it
  return the floor). Every run writes `table-plane-estimate.json` whether or not the estimate is used. The planner slab keeps
  the declared constant (it is built before the first observation). Offline check on recorded runs (`table_plane_eval.py`,
  host only): 16 estimates on 8 runs / 7 layouts, error +0.8 mm, none refused — with the simulator's exact camera
  calibration and noise-free depth, so this is a lower bound for a real camera.
- `scene_truth_todos` carries the same guard as `scene_truth`.
- New host check `--private-marker-test` (acceptance, v2check, calibration, mechanism modes): every row of the private
  contact-report, drive-sample, stop-diagnosis, layout-stability, per-step physics and offline-evaluation channels carries a
  unique marker; the run fails if the marker is in any tool result or in a file under `public/`, `action-results/`,
  `receipts/`, and also if the marker never reached the private files (`private-marker-scan.json`). It cannot see a number
  copied out of a private row into a new object. Not run in a simulator yet.
- Not exercised in a simulator yet: the launcher resolves the project root from its own location and cannot start from a
  worktree. No formal run has used the non-truth path since v0.4.5.

## v0.4.8 — 2026-11-11 (findings of the v0.4.6 three-model batch, each confirmed by a second analyst)

- `place_and_release`: if the fingers close further than at the start of the tool (object no longer between them) during the
  carry or the descent, the tool stops with `held_object_lost:<where>` and opens nothing. Before, a digit that slipped out on
  the first descent step was thrown 0.5 m and the tool reported `released: true`. Result also carries `grip_state_at_start`,
  `grip_state_before_open`.
- Line moves: a streamed move is ended early only within a fifth of its own length of the target (1 mm … 10 mm). 5–11 mm
  corrections used to end after two ticks with about half the displacement, reported as reached. Applies to moves that turn
  the hand by less than 0.1 rad; wrist turns keep the stock 10 mm test (the tighter test cost them 8–10 ticks each).
- `scene_truth`: unknown labels return `code: unknown_labels` with `labels_in_scene` instead of an empty object list.
- Offline readout: `first_tick_all_condition_groups_met`, `original_tick_limit`, `met_within_original_tick_limit`;
  `original_native_score` is null (with `original_native_score_defined: false`) for tasks that register no process score.
- Bench plan `line_motion`: short-move cases (5, 8, 11, 20 mm).

## v0.4.7 — 2026-11-11 (from `arrange_largest_number/formal-4d0bec0e`, deepseek-flash)

- A model reply that is not the required JSON object (no `report` / `tool_calls`; providers without enforced output schema)
  no longer ends the run with `KeyError: 'tool_calls'`. No tool runs in that round, the model receives a `reply_format`
  result with the parse error and the text around it, and the run continues with the next round.

## v0.4.6 — 2026-11-11

- Free-space move whose target has no admissible arm configuration and whose straight line stops early at the robot's own
  contact band: the arm now goes as far along the requested segment (95 … 50 %) as a wrist detour reaches
  (`path = "wrist_detour_partial"`, `line_partial:no_valid_endpoint`) instead of stopping after a few centimetres.

## v0.4.5 — 2026-11-11 (contact starts, detour reach; from bench `push_T/calibration-a37a34c1`)

- Elbow guard: a start already resting on the link3/link5 contact may only **leave** it (clear again within 0.16 rad, never
  deeper than the start by 0.1 mm, no second touch). Upstream admits any path that does not get deeper, so a planned forearm roll
  slid along the contact and stalled with 830 N. A clear start gets no tolerance at all.
- Wrist detour: when the roll cannot begin where the wrist is, joint5 is first moved out of the contact band (±0.95 rad or 0);
  a route may dip below both ends when the controlled frame stays 0.40 m above the table top (`DIP_FREE_ABOVE_TABLE_M`).
- Acceptance check `reach_map_cache_cap` follows the active query limit; bench `first_moves` records the joints after each
  return home.

## v0.4.4 — 2026-11-11 (way home around the wrist/forearm contact)

- `recover_pose` drives one straight joint line and does not consult the robot screen; with joint4/joint5 on the far side of a
  link3/link5 contact band it pressed into the forearm (insert_tubes rerun `formal-23c926e6`: 875-1135 N, arm left there, the
  return-to-origin condition unmet). With line motion on, `composite_tools.recover` now screens that line first and, when it is
  refused, reaches the stored home joints by the forearm-roll detour (`line_motion.plan_detour(goal_joints=...)`, path
  `joint_goal`); the stock recovery then confirms arrival. Reported as `wrist_detour_before_recover`.
- Bench plan `first_moves`: the four free-space moves from home that stalled in the v0.4.1 batch, each followed by a return home.

## v0.4.3 — 2026-11-11 (fixes from the three-model batch `_ops/b601-oracle-v041`)

Findings and per-scene analyses: `_ops/b601-oracle-v041-analysis/`.

- **Elbow guard** (`ora-b601-pickup/self_collision_guard.py`): the 1 mm model penetration allowed since v0.4.0 is replaced by a
  0.5 mm required gap on the exact link3/link5 hull distance. In the batch every line move planned through 0 … −0.6 mm stalled
  physically at about −0.3 mm with 700–1900 N on that pair (20+ `controller_stalled` across the 18 runs, all three models).
- **Forearm-roll detour** (`line_motion.plan_detour`): for `free_space` moves refused both as a straight line and as a straight
  joint line, joint4 is rolled to a value where the wrist clears the forearm, the other joints move, joint4 is restored. Each
  segment passes the usual robot screen and the dip guard. Reported as `line_motion.path = "wrist_detour"`.
- **Frame capture** (`formal_execution.Recorder.take`): an unforced frame now also needs one native tick (0.04 s) of simulation
  since the previous one. **Departs from the AGENTS.md rule "0.1 s wall after capture"** (user informed 2026-11-11): on a loaded
  host every physics step captured (271 frames and 535 s wall for a 1.6 s move); review videos are 25 fps in simulation time, so
  the extra frames were never shown.
- **Prompt** (`formal_worker`, `formal_cli`): every round now carries `run_status` (round, policy seconds and native ticks used /
  allowed) and `earlier_rounds` (per finished round: judgement, next action, tools with outcome). Before, only the previous round's
  tool results were in the prompt; gpt-6.1-terra never opened `/history` and repeated the same export and reach queries for 26–39
  of 40 rounds. The system text also states the per-round request limit and that robot tools are requested through `tool_calls`.
- **Gateway** (`ora-codex-cli/runtime/native_codex.py`): requests per model call stay 24 for Codex models and become 60 for
  DeepSeek models (`DEFAULT_MAX_REQUESTS`); a refusal for the limit is now written to the audit (`native_gateway_denied`,
  `session_budget_exhausted`) and answered with a non-retryable 400 that names the reason instead of an anonymous 502.
- **run_program**: results inside a program read missing fields as empty instead of raising; `status(result)` gives one uniform
  summary with an `ok` flag (composites and no-op gripper commands have no `action_result`); returned `result` limit 6000 → 24000
  characters.
- **place_and_release**: contact more than `max_contact_above_floor_m` (default 0.03) above the place height keeps the object held
  (`released=false`, `contact_above_expected_floor`) instead of releasing there; `stopped_above_floor_m` is reported.
- **reach_map**: 24 distinct queries between motions when the fast endpoint-only check is active (was 6); a refusal lists the
  queries already answered.
- Not changed, known: `original_conditions_still_unmet` lists whole condition groups, not single conditions; the CLI sandbox root
  shows the gateway client source (`/native_codex.py`, `/providers.py`), which holds no credential.

## v0.4.2 — 2026-11-11 (original-reward readout fixed)

- `formal_execution.OfflineEvaluation.finish` called `env.run_reward()` before the final `get_reward`. The original conditions are
  registered once at reset and removed when met on a native tick; registering them again appended a fresh unmet group, so
  `original_reward` was 0.0 for **every run since v0.2.0**, whatever happened. Found when a v0.4.1 deposit_coin run
  (`formal-f388881b`) ended with the coin in the bank and both arms home and still read 0. All earlier "original reward 0" results
  of this harness (B601 and ARX) are therefore unknown, not failures.
- The readout no longer re-registers; `private-offline-evaluation.json` now also records which original condition groups were still
  unmet before and after the final check, the original native score and the environment success flag.
- Runs of `_ops/b601-oracle-v041` that were started before this fix (gpt-6-astra arrange_largest_number, deposit_coin,
  plug_in_charger, insert_tubes) carry the old readout: their `original_reward` field is not valid.

## v0.4.1 — 2026-11-10 (DeepSeek as a second policy-model provider)

User instruction 2026-11-10: rerun the six B601 truth scenes with `deepseek-flash` through the DeepSeek API, and with `gpt-6.1-terra`.
- `ora-codex-cli/runtime/native_codex.py`: models `deepseek-flash` and `deepseek-v4-pro` are served by `api.deepseek.com` (`/responses`,
  OpenAI-compatible). The policy still runs as the sandboxed Codex CLI behind the audited gateway: same request validation, same audit
  records and token accounting; only the host-side transport and credential differ (`provider_for`). The key is read from the user's
  local file at call time and is never written to a run, the audit or the repository (checked: no audit file contains it).
- `launch_formal.py --model deepseek-flash`; `config.json` records `policy_model` and `policy_model_provider`.
- Fix: `--native-step-limit-scale` now also scales the session's `native_action_limit` and `max_sim_steps`. In v0.4.0 only
  `environment.step_lim` moved, so episodes still ended at the original tick count while `config.json` said 4.0; the first v0.4.0
  batch (`_ops/b601-oracle-v040`) was stopped and declared invalid for that reason (`b601-oracle-v040.ABORTED.txt`).
- Checked with one real call (shell tool executed in the sandbox, attached image described, JSON schema honoured, usage reported,
  about 10 s), with and without `reasoning_effort=high`. The formal isolation qualification was not repeated for this provider.

## v0.4.0 — 2026-11-10 (straight-line motion, closed-loop programs, complete scene truth, cell layout)

Trigger: the six-scene B601 truth batch on v0.3.3 (`_ops/b601-oracle-v033`, analyses in `_ops/b601-oracle-v033-analysis/`) reached a mean
progress of 41.5 (v0.3.2: 30, ARX: 92). Its main blockers were wrist turns that swung the hand into the table while the action ended
"reached", 560-1130 s per run spent in `reach_map`, joint-jump refusals with joint6 at its limit, and the tool-per-round interface.
User decisions 2026-11-10: fix those three, let the policy submit closed-loop programs, give the policy the complete scene description
(`scene_truth_todos`), and redesign the cell layout for B601. Upstream ORA conventions may be departed from when the user is told.

Added
- `line_motion.py` (B601 profile `line_motion: true`; `--no-line-motion` restores the stock executor). A single-arm `move_pose` now moves
  the controlled frame on a straight Cartesian line (slerp orientation): IK is chained in 10 mm / 0.06 rad hops, each screened by the
  existing self and other-arm path screen, and the joint waypoints are streamed one per native tick, paced by measured tracking and
  stopped when the arm stops progressing. The part of the line that can be planned is executed (`line_partial:<reason>`), with the
  blocking joint or link pair in the result. With open jaws a line blocked by a wrist joint range is retried turned 180 degrees about the
  approach axis. Fallback for free-space reconfigurations: the stock joint-space choice, refused when the hand would dip more than 15 mm
  below both ends. Bench `line_motion` (`generic/push_T/calibration-ad4a05ba`, `-5d296355`): off-line deviation at most 6 mm, no dip,
  10 cm in about 10 ticks, press on the table ends `controller_stalled` with the fingertip 1.9 mm above the surface.
- `carry_to`, the lift of `grasp_and_verify` and the coarse descent of `place_and_release` are one streamed half-speed move each instead
  of 2 cm actions (every action costs an observation publish). `recover_pose` continues by itself while its fixed window ends with the
  arm still moving (up to 3 windows).
- `reach_map` answers from the endpoint only when line motion is on (every SDK seed, joint limits, self and other-arm clearance) and
  reports the joint-limit margin of each admitted pose: 0.06 s per solve (bench `reach_timing`) instead of 3-7 s for far targets.
- `program_tools.py`: tool `run_program` (composite tool set; `--no-program-tool` removes it). Policy-written Python runs in a
  bubblewrap sandbox (no network, no host files, stdlib only) and can only call the policy's own tools through the same validated
  entry; limits 80 tool calls, 20 s of computation between calls. Every program, call and result is saved under `program-runs/`.
- `truth_tools.scene_truth_todos` (`--scene-truth-todos`, oracle runs only): writes to the policy workspace `/task/scene_truth_todos/`
  the flattened scene USD, each object's USD, every mesh of every object, the table, room and robots (metres, object frame, collider
  flags and approximations, analytic collider shapes), measured mesh sizes and current world extents, mass, friction, contact offsets,
  joints, the layout records, full asset metadata and the task definition source. Live reward is still not reported. Checked on push_T
  and deposit_coin (`calibration-5d296355`, `-76b69318`): T block 80 x 60 x 15 mm resting at the table height; piggy bank mesh
  148 x 209 x 115 mm against 159 x 204 x 146 mm in its metadata. About 200-300 MB per run.
- Cell layout: `--base-offset inward,forward,up` and profile `cell_layout.base_offset_inward_forward_up_m` place the B601 bases away from
  the upstream ARX positions (recorded as `robot_base_placement` in the source manifest). Bench plan `reach_grid` and
  `tools/layout_fit.py` compare placements against task layouts; procedure in `CELL_LAYOUT_PROCEDURE.md`.
- `--native-step-limit-scale K` multiplies the task's original native tick limit (300-1050 ticks of 0.04 s); recorded in
  `motion-options.json` as a deviation when not 1.

Changed (B601)
- link3/link5 elbow guard uses the exact convex-hull distance (hpp-fcl GJK/EPA) instead of the face-normal separating-axis bound, with
  an allowance of 1.0 mm (joint states the arm physically occupied in the Codex runs reach -1.08 mm) and a start-at-boundary
  tolerance. Self and inter-arm sphere sweeps stop at 30 mm (reported clearances saturate there; decisions unchanged).
- The planner's fixed-base/table exemption accepts a table top below the base plane (pedestal).
- Kit's hang detector is switched off at session start (it opened a blocking dialog during a 174 s tool call).

Not changed: held-object and scene collision checking (still none), the 15-18 tick cost of a full gripper stroke, ARX profile.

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
