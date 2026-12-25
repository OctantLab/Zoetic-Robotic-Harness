"""Host-only cloth pinch bench (fold_clothes). No model, no CLI; results stay private.

Answers one physical question: can the B601 gripper, commanded through the same
action channel the policy uses, pinch and lift a sleeve of the original
RoboDojo particle garment? Fingertip depth relative to the local cloth surface
and the gripper force limit are the variables.
"""
import json
import uuid
import numpy as np
from scipy.spatial.transform import Rotation
from formal_io import save, sha

# Distal fingertip lies 7.5 mm beyond gripper_end along the approach axis
# (b601_tools.BASELINE, manufacturer finger mesh).
FINGERTIP_M = .0075
LIFT_M = .10
HOLD_TICKS = 25
# IK-feasible low orientations recorded by earlier fold_clothes actions (xyzw).
ORIENTATION = {'left': [-0.4064, 0.4402, 0.5388, 0.5922], 'right': [-0.4378, 0.4322, 0.5049, 0.6055]}
# (arm, keypoint, fingertip depth below local cloth surface, close opening 0..1).
# Opening 0 = full close; ~0.08/0.06/0.04 stop the jaws near a 6/4/2 mm gap.
TRIALS = [('left', 'left_sleeve', .004, 0.), ('right', 'right_sleeve', .004, 0.)]


def run_bench(run, session, publisher, tools, channel, recorder, effort_n, trials=None):
    trials = [tuple(t) for t in trials] if trials else TRIALS
    # Host bench only: lift the per-episode physics cap (no reward is evaluated).
    session.max_sim_steps = 10 ** 9
    rows = []; events = []
    env = session.environment; lm = env.scene_manager.layout_manager
    inst_name = lm.get_instance_name(label='target', env_idx=0)
    inst = lm.get_scene_object(inst_name=inst_name, env_idx=0)
    functional = lm.get_instance_metadata(inst_name=inst_name, env_idx=0)['passive']['functional']
    origin = np.asarray(env.scene_manager.env_origins[0].cpu() if hasattr(env.scene_manager.env_origins[0], 'cpu') else env.scene_manager.env_origins[0], float)

    def particles(): return np.asarray(inst.sample_mesh_vertices()[0], float)[:, :3] - origin
    def keypoint(name): return particles()[functional[name]['id']].mean(0)
    def measured(arm): return session._proprioception()['end_effectors'][arm]
    from ora.environment.backends.robodojo.ik import solve_ik
    from ora.environment.backends.robodojo.common import physical_gripper
    manager = env.robot_manager
    # Direct joint-target control through the native tick (10 physics steps per
    # tick). Bypasses the ORA route planner and clearance gates on purpose: this
    # bench isolates gripper/cloth physics. Host only.
    held = {}
    def tick(control, n=1):
        held.update(control)
        for _ in range(n): session._conformance_tick(dict(held))
    from scipy.spatial.transform import Slerp
    from ora.environment.backends.robodojo.reachability import fk_link6
    last_q = {}
    def dls(arm, pose, q0, iters=30):
        # Collision-free numerical IK on the robot's own FK (host bench only):
        # cuRobo IK keeps finger spheres (r=22 mm) clear of its table cuboid,
        # which forbids fingertip-table contact.
        q = np.asarray(q0, float).copy(); tp = np.asarray(pose[:3]); tr = Rotation.from_quat(pose[3:])
        def err(qq):
            f = fk_link6(session, arm, qq)
            return np.r_[tp - f[:3], (tr * Rotation.from_quat(f[3:]).inv()).as_rotvec()]
        for _ in range(iters):
            e = err(q)
            if np.linalg.norm(e[:3]) < 5e-4 and np.linalg.norm(e[3:]) < 5e-3: return q, True
            J = np.zeros((6, len(q)))
            for j in range(len(q)):
                dq = np.zeros(len(q)); dq[j] = 1e-4; J[:, j] = (e - err(q + dq)) / 1e-4
            q = q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        e = err(q); return q, bool(np.linalg.norm(e[:3]) < 1e-3 and np.linalg.norm(e[3:]) < 1e-2)
    def joints_for(arm, pose):
        r = solve_ik(session, arm, pose, jump_limit_rad=1.5)
        if r['ik_status'] == 'Success': return np.asarray(r['joint_target'], float), 'curobo'
        q0 = last_q.get(arm, measured(arm)['arm_joint_qpos'])
        q, ok = dls(arm, pose, q0)
        if ok and np.max(np.abs(q - np.asarray(q0))) < .3: return q, 'dls_no_collision'
        return None, (r.get('ik_selection') or {}).get('outcome')
    def go(arm, xyz, quat, step_m=.005, settle=4):
        robot = session.robots[arm]; pose0 = measured(arm)['pose_xyz_xyzw']
        start = np.asarray(pose0[:3], float); goal = np.asarray(xyz, float)
        rots = Rotation.from_quat([pose0[3:], quat]); angle = float((rots[0].inv() * rots[1]).magnitude())
        n = max(1, int(np.ceil(max(np.linalg.norm(goal - start) / step_m, angle / np.radians(3)))))
        slerp = Slerp([0, 1], rots)
        used = set()
        for i in range(1, n + 1):
            f = i / n
            q, how = joints_for(arm, [*(start + (goal - start) * f), *slerp(f).as_quat()])
            if q is None: return {'status': 'ik_failed', 'at_fraction': f, 'outcome': how}
            used.add(how); last_q[arm] = q
            tick({manager.process_name(robot.arm_name): {'position': q.tolist()}})
        tick({}, settle)
        err = float(np.linalg.norm(np.asarray(measured(arm)['pose_xyz_xyzw'][:3]) - goal))
        return {'status': 'reached' if err < .004 else 'not_reached', 'position_error_m': err, 'ik': sorted(used)}
    def grip(arm, opening, ticks=15):
        robot = session.robots[arm]
        tick({manager.process_name(robot.gripper_name): {'position': physical_gripper(robot, opening)}}, ticks)
        return {'status': 'done', 'finger_qpos': measured(arm)['gripper_finger_qpos']}
    def wait(ticks):
        tick({}, ticks)

    # Gripper force limit (per finger, N). Source asset authors 30 N; original ARX X5 uses 100 N.
    for arm, robot in session.robots.items():
        art = manager.robot_key[manager.robot_list.index(robot)]
        ids = [list(art.joint_names).index(n) for n in ('joint_left', 'joint_right')]
        import torch
        art.write_joint_effort_limit_to_sim(torch.full((1, 2), float(effort_n), device=art.device), joint_ids=ids)
    readback = {arm: np.asarray(manager.robot_key[manager.robot_list.index(r)].root_physx_view.get_dof_max_forces())[0].tolist()
                for arm, r in session.robots.items()}
    save(run/'cloth-bench-effort.json', {'requested_N': effort_n, 'readback': readback})
    print('EFFORT', effort_n, readback, flush=True)

    def snap(row, label):
        recorder.take(force=True); row.setdefault('key_frames', {})[label] = recorder.count - 1
    for index, (arm, name, depth, opening) in enumerate(trials):
        recorder.active = f'bench-trial-{index}-{arm}-open{opening}'
        # Host bench only: the original 500-action episode limit would end the
        # bench mid-way; reward is not evaluated here.
        env.take_action_cnt[0] = 0
        row = {'arm': arm, 'keypoint': name, 'fingertip_below_surface_m': depth, 'close_opening': opening, 'effort_N': effort_n}
        quat = ORIENTATION[arm]
        approach = Rotation.from_quat(quat).as_matrix()
        # Approach axis: gripper_end axis pointing most downward in the world.
        axis = approach[:, int(np.argmin(approach[2]))]
        row['approach_axis_world'] = axis.tolist()
        kp = keypoint(name); pts = particles()
        near = pts[np.linalg.norm(pts[:, :2] - kp[:2], axis=1) < .03]
        surface = float(np.median(near[:, 2])); row['keypoint_before'] = kp.tolist(); row['surface_z'] = surface
        tip_target = np.array([kp[0], kp[1], surface - depth])
        ee_target = tip_target - FINGERTIP_M * axis
        above = ee_target + np.array([0, 0, .06])
        grip(arm, 1.)
        row['move_above'] = go(arm, above, quat, step_m=.01)
        row['descend'] = go(arm, ee_target, quat)
        snap(row, 'pressed'); m = measured(arm); row['ee_at_close'] = m['pose_xyz_xyzw'][:3]
        row['close'] = grip(arm, opening)
        row['finger_qpos_closed'] = measured(arm)['gripper_finger_qpos']; snap(row, 'closed')
        base_ids = np.linalg.norm(pts[:, :2] - kp[:2], axis=1) < .03
        z0 = particles()[:, 2].copy()
        row['lift'] = go(arm, ee_target + np.array([0, 0, LIFT_M]), quat, step_m=.004)
        wait(HOLD_TICKS); snap(row, 'lifted_and_held')
        p = particles(); kp1 = p[functional[name]['id']].mean(0)
        row['keypoint_rise_m'] = float(kp1[2] - kp[2])
        row['local_particles_rise_m_median'] = float(np.median(p[base_ids, 2] - z0[base_ids]))
        row['max_particle_rise_m'] = float(np.max(p[:, 2] - z0))
        row['finger_qpos_after_hold'] = measured(arm)['gripper_finger_qpos']
        row['held'] = row['keypoint_rise_m'] > .06
        grip(arm, 1.); go(arm, ee_target + np.array([0, 0, LIFT_M + .05]), quat, step_m=.01); wait(60)
        recorder.active = None
        rows.append(row); save(run/'cloth-bench-results.json', rows)
        print('TRIAL', json.dumps(row)[:900], flush=True)
    return {'passed': True, 'trials': rows, 'any_held': any(r['held'] for r in rows), 'effort_N': effort_n}
