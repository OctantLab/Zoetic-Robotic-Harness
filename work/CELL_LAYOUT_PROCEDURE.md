# Design a workcell for a new arm or arm pair

Use robot kinematics and task layouts to choose base positions before changing robot combinations. This procedure requires no policy model.

## Why placement matters

RoboDojo evaluation layouts assume ARX X5 bases at (±0.3, −0.45) m, level with the table, with objects 0.2–0.45 m ahead. In a B601-RS calibration on 2026-11-10 (`generic/deposit_coin/calibration-76b69318`), a vertical gripper reached 22 of 26 objects across six scenes. Only seven remained reachable after a 12 cm vertical lift and none after a 22 cm lift.

The B601 shoulder sits about 14.5 cm above the table. The wrist-to-tip distance is about 23 cm and J2/J3 travel from −π to 0. A vertical lift can put the wrist over 30 cm above the shoulder, folding link3 into link5. Tilting 20–35° improves coverage but can require a wrist rotation at placement. Relaxed self-collision checks and unrestricted simulated ARX J1–J5 travel can hide this constraint.

## M09 Robot integration and M08 Kinematics

1. Generate a reach grid for each placement, allowing about five minutes per arm. Each queue row specifies one candidate. The offset adds inward, forward, and upward distances in meters to the upstream base.

   ```text
   <task> <seed> --mode calibration --robot <id> --model-backends disabled --calibration-plans reach_grid --calibration-arms left --base-offset 0,0,0.15
   ```

   Each `reach-grid-<arm>.json` covers a 5 cm tabletop grid at fingertip heights of 2, 12, and 22 cm. It records feasibility for eight grasp orientation families and the nearest joint-limit margin. Checks include self-collision and clearance with the other arm at home.

2. Compare candidate grids against layouts. Replace the example paths with recorded grids and an output path on the experiment volume.

   ```bash
   ora-runtime/robodojo-runtime/env/bin/python work/ora-task-compat/tools/layout_fit.py \
     --grid current="$RUN/reach-grid-left.json" --grid up15="$RAISED/reach-grid-left.json" \
     --layout deposit_coin_33 --layout push_T_36 --margin 0.1 --out "$REPORT"
   ```

   For each object, check whether either arm can grasp and lift it by 12 and 22 cm at constant orientation. Repeat for vertical grasps and compare total coverage.

3. Prioritize full 22 cm lift coverage, then vertical grasps for insertion, placement, and stacking. Look for overlap near the centerline for handoffs. Maintain at least 0.1 rad joint margin. Check physical support for raised bases and both head and wrist camera sight lines.
4. Record the selected offset in `cell_layout.base_offset_inward_forward_up_m` in `robodojo_generic/robots/<id>.json` along with supporting run IDs. The launcher records `robot_base_placement` in `config.json` and `source-manifest.json`. Use `--base-offset 0,0,0` for an upstream comparison.
5. Run the `line_motion` bench and `acceptance` checks. Confirm grasp, lift, placement, and return to the initial pose.

Grid coverage excludes occlusion and carried-object collisions. Report all base changes as experimental differences. The return criterion stays relative to the initial pose. For physical installations, recompute coverage after measuring joint limits and speeds.

## M01 Run management and M10 Simulation

Formal v0.6.1 runs load the selected layout directly. Under a fresh run ID, M01 checks CLI qualification and model and robot identities. M10 loads the objects, cameras, and native task and publishes the first measured frame. Objects may still move. Layout stability checks, the extra 200 reset steps, and separate mechanism admission are skipped. The configuration records `direct_scene_start=true` and the receipts record `skipped_by_user`, `measured=false`, and `passed=null`.

Use `launch_formal.py --no-direct-scene-start` to require the earlier mechanism proof and native reset. M11 uses the current run’s host evidence in both cases. M13 reserves 8 GiB of free container space by default. For example, `ISAAC_TEST_FREE_FLOOR_GIB=2` sets the threshold to 2 GiB.
