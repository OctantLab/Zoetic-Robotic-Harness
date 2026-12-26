# B601-RS integration checklist

M09 Robot integration · Harness v0.3 · Updated 2026-11-09

The original `ADAPTATION_CHECKLIST.txt` dated October 27 predates the October 28 changes to the drive profile and camera and robot adapters. About 130 subsequent B601 runs used the newer code. See the [robot profile](../ora-task-compat/robodojo_generic/robots/b601.json) and the archived `push_T/formal-66698b46` drive readback and `camera-mount-reset-repair.json`.

## Corrected settings

| Setting | Superseded | Measured configuration | Source |
| --- | --- | --- | --- |
| Arm torque limits | 14 Nm throughout | J1–3 at 36 Nm and J4–6 at 14 Nm per URDF | `robot_adapter.arm_effort_limits` |
| Stiffness / damping | 1200 / 60 | J2–3 at 4800 / 120, others at 1200 / 60 | `robot_adapter.arm_drive_gains` |
| Wrist mount relative to `gripper_end` | [−0.12, 0, −0.16] m, XYZ [180, −36.87, 90]° | [−0.06, 0, 0.08] m looking at [−0.0075, 0, 0], XYZ [0, −33.27, 90]° | `camera_adapter.MOUNT_POSITION_M` and `MOUNT_FOCUS_M` |

The original setup retains the ARX scenes and layouts (`Eval_Layout/RoboDojo/arx_x5/0`), evaluator, bases at [±0.3, −0.45, 0.765], head camera, SAM3, and Contact-GraspNet.

## B601 specifics

- Use the flattened manufacturer USD `b601-flat-v1.usdc`, its hash in `robot.manifest.json`, the URDF, and cuRobo configuration.
- In `gripper_end`, +X is the approach axis and +Y the opening axis. Fingertips extend 7.5 mm forward.
- Each finger travels 0–50 mm with a 30 N limit, 0.1 m/s speed, stiffness 2300, and damping 100. Empty and thin-object thresholds remain provisional.
- The collision model uses 631 voxel spheres and additional 8 mm finger spheres in `robot_refined/finger-spheres.json`.
- Planning uses IK and a link3/link5 clearance guard. Skipping trajectory optimizer warm-up saves GPU memory.
- Each render synchronizes an independent wrist mount with the measured end-effector pose. Every observation checks extrinsics.

## Startup evidence

| Check | Criterion | File |
| --- | --- | --- |
| Asset hash | Matches frozen record | `source-manifest.json` |
| Forward kinematics | ≤ 2 mm and 0.02 rad | `robot-fk-qualification.json` |
| Inverse kinematics | Current pose and +20 mm both solvable | `robot-ik-qualification.json` |
| Cameras | Unmodified construction, extrinsics within 2 mm and 0.01 rad | `camera-construction-checks.json`, `camera-mount-gate.jsonl` |
| Render geometry | Bounds within 0.5 mm and 0.002 rad of physical pose | `robot-render-quality-contract.json` |
| Drive readback | Gravity enabled, URDF torque limits | `private-drive-diagnostics/readback.json` |
| Robot profile | Matches ORA descriptor | `robot-profile.json` |

## Limits at the time of this checklist

Gripper opening, pad geometry, and force lacked hardware calibration. Some ARX placements required side grasps or lay outside B601 reach. Only scripted acceptance covered the v0.3 composite contact parameters. See [known limitations](../KNOWN_LIMITATIONS.md).
