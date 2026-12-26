# Known limitations

These historical observations describe the configurations tested at the time. They were recorded for interpretation of the results.

## Experimental design

- Each group ran each task and seed once. Individual outcomes are noisy and do not establish success rates.
- Groups 1–7 changed multiple factors, including robot, simulator information, grasp journal, Fast mode, concurrency, and harness revision. Group 6 changed the robot and opened spatial coordinates together. Groups 4–6 required a grasp journal.
- The tools, margins, and manual were tuned using failures on the same 22 task and seed combinations. The model could not access other runs, but the design process favored these examples. Test generalization on held-out tasks and seeds.

## Scoring

Several agents independently applied a common rubric. Some milestones required judgment. Inter-rater agreement was never measured. Some target positions for digit pads, T shapes, and xylophones were inferred from layout files or final states.

## Traceability of v0.2 runs

The seven batches from November 3–7 came from a changing, unversioned checkout. One change happened mid-batch. Each run retained only `source-fingerprint.json` and `config.json` for tracing the setup.

The v0.2 policy lacked the return-to-home requirement used by 11 of 12 original tasks. Comparing raw rewards directly with v0.3 would conflate these conditions. In groups 5 and 6, `scene_truth` omitted fixed objects and did not update articulated feature points as joints moved.

## System limitations in the early batches

- Physics paused during deliberation, limiting evaluation of real-time reactions on conveyors.
- A fresh `codex exec --ephemeral` process received three current images, the manual, current observation, complete previous result, and summaries of prior rounds. Each shell command involved a request with the round context. Only the fixed 8–11K-token prefix was cached in the reviewed setup. On November 11, `deposit_coin/formal-5aa2b348` recorded 77 requests, 2.91 million input tokens, and 74.7% uncached input.
- ARX used 10–10.8 GiB of GPU memory per run and grew during execution. This limited concurrency to two runs on the test machine.
- B601 gripper and contact thresholds lacked calibration. See `robots/b601.json`.

## From the B601 calibration (2026-11-09, simulation)
- Contact detection by position lag never triggered: pressing a held 100 g test piece on the table changed the lag by 1-3 mm (threshold 4 mm). With the support estimated 2 cm too low, one arm released at the commanded height and the other aborted on a planning failure. Needs a dedicated test before the criterion is changed.
- Vertical top-down pinches failed planning at every probed point; only a 35 degree outward tilt worked, and moves higher than about 14 cm above the pinch height with that orientation fail planning.
- Fingertips cannot be planned lower than about 1 cm above a support with the gripper closed (one pose tested): objects lower than that need `--thin-object-tools`.
- Calibrated at two points per arm, with rigid parallel-sided pieces only; ARX X5 thresholds remain uncalibrated; nothing here was measured on a physical robot.
- The bench's in-run colour segmentation for the camera check was wrong; the reported camera numbers come from an offline depth-based re-analysis of the kept observations.

## From the v0.3.1 LLM pilot (2026-11-09)
- Three concurrent B601 runs with perception models do not fit: with three simulators loaded, free VRAM was 7.9 GiB and SAM3 requires 8192 MiB, so 15 SAM3 requests failed after a 180 s wait (time was credited back to the budget, but the policy got no segmentation). Runs with models stay 2-way.
- Before v0.3.2, `grasp_and_verify` could report `holding` after a stalled close whose object escaped (see CHANGELOG v0.3.2). ARX X5 still has no margin for this check.
- Digit tiles in arrange_largest_number are about 13 mm thick and lie flat; with the fingertip floor about 1 cm above the table most pinch attempts close on nothing.


## From the v0.3.2 work (2026-11-10)

- GPU PhysX misses finger/table contact for the left B601 arm. Root cause inside PhysX not found; worked around with CPU PhysX. Garment
  and fluid layouts keep GPU physics and therefore keep the defect. ARX X5 has the same defect (calibration-5b4a2f25, GPU: left arm reached -7.8 mm below the table, right arm stalled at +0.3 mm); its profile still uses GPU physics, so the ARX oracle batch of 2026-11-06 ran with a left arm that the table could not stop. Not yet fixed or re-verified on CPU for ARX.
- The reported fingertip height reads 3-4 mm below the surface when the closed fingers rest on a table (the fingertip offset in the profile
  is longer than the collision geometry by that amount). Not corrected.
- Still software limits, not robot limits (see CHANGELOG v0.3.1/v0.3.2 and the 2026-11-10 inventory): coarse palm/link collision spheres
  (22-25 mm) checked against the table, fingers modelled fully open in planning, local joint-jump limit 1.0 rad, pitch-joint wrap rule
  copied from ARX, 50 mm / 15 deg servo envelope, `place_and_release` needs a downward gripper.
- `--no-depth` withdraws `geometry_query` entirely, including its world-to-pixel projection that does not need depth.

## From the v0.3.3 work (2026-11-10)

- The mesh-fitted link spheres still stand 5-10 mm proud of the real surface (up to about 18 mm at a few corners). Low horizontal-wrist
  poses with the palm within about 1 cm of the table are refused as `ik_failed` although Codex's controller physically executed some of them.
- link3/link5 are checked by a convex-hull guard, not spheres. It refused 54 of the 1819 replayed moves and flags 108 of 4047 physically
  occupied states (gaps down to -1.6 mm); Codex measured real link3/link5 contact in the same region, so it was left as is.
- The replay only shows what admission refuses for targets another controller chose. It does not show that an LLM policy using this
  harness's tools now succeeds; joint-jump refusals, `reach_map`'s narrow orientation families, `carry_to` slip detection and the
  `grasp_and_verify` lift-failure report are unchanged.
- Thresholds measured on the calibration bench before v0.3.3 (finger widths, lifts) do not depend on the fingertip offset, but any height
  that a policy or script computed from "fingertip" values in earlier runs is off by up to 7.5 mm relative to v0.3.3.
- ARX X5 keeps its original collision spheres and GPU PhysX; it has not been audited in the same way.

## From the v0.4.0 work (2026-11-10)
- **The line executor screens the robot only.** A straight segment through a scene object, or a held object swept through something, is
  still executed; the policy has to pick clear segments (in oracle runs it has the meshes from `scene_truth_todos`).
- **`run_program` is unqualified for restricted runs.** The sandbox was tested offline (no host files, no network, no child processes),
  but the formal isolation preflight with private markers has not been repeated since the tool was added.
- **`scene_truth_todos` includes the task definition source**, so the policy can read the original success conditions (my reading of
  "everything"; the user was told and can have it removed). It reports USD-authored physics values; the cooked PhysX collision shape of
  a convex-decomposition collider is not available.
- **Raised B601 bases have nothing under them in the simulation**, and the layout no longer matches earlier batches or the ARX runs.
  Reach grids are robot-only (no scene obstacles), computed for the left arm and mirrored for the right.
- **Elbow guard allowance (1.0 mm) comes from one data set** (4047 joint states of the Codex direct-control runs).
- **A native tick limit scale other than 1 leaves the original episode length**; runs that needed more than the original ticks would
  not have completed inside an upstream episode.
- **Stream speed (1.25 rad/s, half for carries) is a setting, not a measurement** of the real B601; replace after the real-arm tests.

## From the modularity check (2026-11-11)
- **Hidden scene truth used by the executor in every mode.** Since v0.4.5 `line_motion.install` (`line_motion.py:461-466`) reads the
  table height from `scene_truth` even without `--privileged-scene-info`; the dip rule (`dip_refused`, `:197`) uses it to allow
  joint-space routes 0.40 m above the table. The model never receives the value, but a refusal depends on it. The cuRobo planner
  world also contains the scene's table cuboid (`adapter.py:71,90`) in all modes. All runs after v0.4.5 so far were truth runs, so no
  published result is affected; a non-truth or real-robot run needs a measured or estimated table plane instead. Not fixed yet.
- **The harness reaches past ORA's `EnvironmentSession` into RoboDojo internals** (reward manager, `_run_native_control`,
  `step_lim`, articulation buffers) and extends ORA by monkeypatching; time is the PhysX step index. See ROADMAP P7.

## From the v0.5.0 review (2026-11-29)

- v0.5.3: the xylophone contact repair is limited to seed 0 layout 11 and seed 1 layout 10; on seed 0 layout 5 the repaired mallet rolled on its stand and the layout was refused at start. Why the repaired mallet rolls there is not diagnosed. The historical acceptance scenario issue under `--model-backends disabled` (`tool_disabled`) is fixed in v0.6.0 (M01/M12: `reach_map_tool=True` by default for `acceptance`/`v2check`, and host acceptance reads via `host_bench=True` when `scene_read` is not exposed).
- **Contact repairs follow the asset since v0.5.1, but most layouts they now reach were never tested.** Tested: digit 3
  at (seed 0, layout 29); eggs at layout 26, (0, 8), (2, 43); dustpan at layouts 4 and 27; xylophone at (0, 11), (1, 10);
  tubes and buttons on all layouts. Elsewhere the run record says "not tested on this evaluation seed and layout".
  Only the digit 3 asset has a digit repair; the other 29 digit models have none. Physics values in these modules were
  not re-validated on the simulator in v0.5.0 or v0.5.1. Still B601 and CPU physics only; the xylophone repair is off
  for a layout schedule.
- **ORA's own run-plan path still pins evaluation seed 0** (`ORA/ora/environment/benchmarks/robodojo.py`
  `validate_runtime_extension`, three places) and ORA's motion qualification records `eval_seed: 0`
  (`motion_qualification.py`). Zoetic's launcher does not use either; an ORA `run` with seed 1 or 2 is refused.
- **Experience selection compares layout numbers only** (`tools/experience_extract.py` `source_info`, `select`): cards from
  evaluation seed 1 layout 10 are held back for a seed 0 layout 10 run as "same layout". Errs on the careful side.
- **`local_policy/` is a prototype.** Offline tests only. Not handled: composite `interrupt_round` / `auto_degraded`,
  `carry_to` `accept_error_m`, receipts that report numbers (v0.4.51), depth-off runs, single-run memory (refused),
  admission proofs. README and MANUAL there still describe v0.3. ORA result shapes in its fake world were not re-checked.
- **`physics_device_bench/`** was committed without review.

## From the v0.6.0 Route A work (2026-11-30)

- **Default `--skill-mode` is now `atomic` for CLI `launch_formal.py` (`formal` / `smoke` runs), while configs omitting `skill_mode` (legacy configs and unit fixtures) continue to interpret `legacy_composite` for backward compatibility.** In `atomic` mode, host black-box composite tools (`grasp_and_verify`, `carry_to`, `place_and_release`, `surface_pinch`) are withdrawn, `interrupt_round` is not triggered on primitive motion tools, and transparent stdlib-only helpers are installed read-only at `/lib/skills.py`.
- **`legacy_composite` mode keeps the pre-v0.6 tool surface/prompts frozen** after fixing `place_and_release`'s two defects (elbow convex-hull clearance check `<= 0.5 mm` before treating `stall` as table contact, and `watch = (state0 != 'empty')` + `finger_excess_over_drive_target_m` slip detection). No further thresholds or features are added to `legacy_composite`.
- **Qualification proofs must explicitly match `robot_design`** (`launch_formal.py` fails closed when `robot_design` is missing from a qualification proof; re-qualification after v0.6.0 code changes is still required before launching formal CLI experiments).
- **Hidden table plane in non-privileged mode** (`line_motion.py` / `adapter.py` note in the 2026-11-11 section) belongs to the motion/simulation boundary outside M01/M02/M03/M05/M11/M12/M13 and remains tracked in ROADMAP.


