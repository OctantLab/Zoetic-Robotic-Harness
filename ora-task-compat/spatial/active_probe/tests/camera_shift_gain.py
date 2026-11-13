"""How much does a small sideways move of the top camera add?  Synthetic scene, known answer, no simulator.

For each baseline: (1) share of object-surface points seen from the shifted position that the first shot did not
cover, (2) how well the relative pose of the two shots is recovered from depth alone and with a synthetic IMU,
(3) the analytic numbers used in the analysis note.  Usage: camera_shift_gain.py [out.json]
"""
import sys, json, pathlib
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE)]
import numpy as np
import synthetic as syn, imu, imu_models
from se3 import inv_T, make_T
from blobs import table_from_world_points
from probe_analyze import nn
from relative_pose import estimate_relative_pose

H = 0.75; fx = 397.04; rng = np.random.default_rng(0)
scene = syn.demo_scene(); T0 = syn.look_at([0, 0, H], [0, 0, 0], up=(0, 1, 0))
f0 = syn.render(scene, T0); P0, _ = f0.points_world(1); table = table_from_world_points(P0, rng)
obj0 = P0[table.height(P0) > 0.004]; rows = []
for b in (0.03, 0.05, 0.10, 0.20, 0.30):
    T1 = make_T(T0[:3, :3], T0[:3, 3] + [b, 0, 0]); f1 = syn.render(scene, T1); P1, _ = f1.points_world(1)
    obj1 = P1[table.height(P1) > 0.004]; sub = obj1[rng.choice(len(obj1), min(len(obj1), 6000), replace=False)]
    new = nn(sub, obj0[rng.choice(len(obj0), min(len(obj0), 12000), replace=False)])[0] > 0.004
    ref = inv_T(T0) @ T1
    noise_d = imu_models.DEPTH_NOISE['d435_like']
    A = imu_models.degrade_depth(f0, noise_d, rng); B = imu_models.degrade_depth(f1, noise_d, rng)
    r0 = estimate_relative_pose(A, B, reference_T_ab=ref, rng=np.random.default_rng(0))
    ts = np.linspace(0, 1.5, 16); s = (1 - np.cos(np.pi * ts / 1.5)) / 2
    traj = np.array([make_T(T0[:3, :3], T0[:3, 3] + [b * k, 0, 0]) for k in s]); nm = imu_models.MODELS['bmi085_datasheet']
    series = imu.add_noise(imu.trajectory_to_imu(ts, traj), nm, np.random.default_rng(1))
    r1 = estimate_relative_pose(A, B, series, ts[0], ts[-1], nm, ref, rng=np.random.default_rng(0))
    Hobj = 0.06
    rows.append({'baseline_m': b, 'parallax_deg': float(np.degrees(np.arctan2(b, H))),
                 'object_points_second_shot': int(len(obj1)), 'new_object_surface_fraction': float(new.mean()),
                 'analytic_side_face_px_for_6cm_object_under_first_camera': fx * Hobj * b / ((H - Hobj) * H),
                 'analytic_shadow_change_mm_for_6cm_object': 1e3 * Hobj * b / (H - Hobj),
                 'analytic_two_shot_triangulation_sigma_mm_at_0p3px': 1e3 * H * H / (fx * b) * 0.3,
                 'depth_camera_sigma_mm_d435_like': 1e3 * H * H * 0.08 / (fx * 0.05),
                 'relpose_depth_only': {'status': r0['status'], **{k: v for k, v in r0['vs_reference'].items()}},
                 'relpose_with_imu': {'status': r1['status'], 'translation_m': r1['vs_reference']['translation_m'], 'rotation_deg': r1['vs_reference']['rotation_deg'],
                                      'imu_dead_reckoning_translation_m': r1['vs_reference'].get('imu_dead_reckoning_translation_m')}})
    x = rows[-1]
    print(f"b={b * 100:4.0f} cm parallax {x['parallax_deg']:4.1f} deg | new object surface {x['new_object_surface_fraction'] * 100:5.1f}% | side face of 6 cm object {x['analytic_side_face_px_for_6cm_object_under_first_camera']:4.1f} px | "
          f"triangulation sigma {x['analytic_two_shot_triangulation_sigma_mm_at_0p3px']:5.1f} mm vs depth camera {x['depth_camera_sigma_mm_d435_like']:.1f} mm | pose err depth-only {r0['vs_reference']['translation_m'] * 1e3:.2f} mm ({r0['status']}) with IMU {r1['vs_reference']['translation_m'] * 1e3:.2f} mm ({r1['status']}); IMU-only {(r1['vs_reference'].get('imu_dead_reckoning_translation_m') or float('nan')) * 1e3:.1f} mm")
doc = {'setup': {'camera_height_m': H, 'focal_px': fx, 'image': '640x480', 'scene': 'synthetic: five boxes 3-9 cm tall on a table', 'depth_noise_for_pose_test': imu_models.DEPTH_NOISE['d435_like'], 'imu_model': 'bmi085_datasheet'}, 'rows': rows}
if len(sys.argv) > 1:
    p = pathlib.Path(sys.argv[1]); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(doc, indent=1, default=float))
