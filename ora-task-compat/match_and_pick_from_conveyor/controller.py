"""Robot-feedback-only convergence and explicitly sourced velocity feedback."""
from collections import deque
from copy import deepcopy
import numpy as np

POSITION_M=.003
ORIENTATION_RAD=.015
JOINT_RAD=.012
SPEED_RAD_S=.02
STABLE_SECONDS=.1


def install(session):
    from ora.environment.backends.robodojo import common, motion_stall
    from motion_profile import B601ProgressMonitor
    # All existing imported pose_reached functions resolve these module globals.
    common.POSITION_TOLERANCE_M=POSITION_M
    common.ORIENTATION_TOLERANCE_RAD=ORIENTATION_RAD
    session.encoder_history={a:deque(maxlen=26) for a in session.robots}
    session.convergence={}
    session.constant_hold_arms=set()
    interpolate=session.environment.interpolate
    def sequence(control):
        result=interpolate(control)
        # The upstream ramp restarts from measured q every 40ms. Once close,
        # that creates a periodic target ripple even for an unchanged goal.
        # Keep the target constant only in the bounded final convergence phase.
        manager=session.environment.robot_manager
        for arm in session.constant_hold_arms:
            key=manager.process_name(session.robots[arm].arm_name)
            if key in control:
                for tick in result:tick[key]=deepcopy(control[key])
        return result
    session.environment.interpolate=sequence
    original_step=session.environment.sim_step
    def step(*args,**kwargs):
        result=original_step(*args,**kwargs)
        clock=session._clock()
        for arm,robot in session.robots.items():
            art=session.environment.robot_manager.robot_key[session.environment.robot_manager.robot_list.index(robot)]
            q=art.root_physx_view.get_dof_positions()[0,robot.arm_joint_indices].detach().cpu().numpy().copy()
            history=session.encoder_history[arm]
            if not history or history[-1][0]!=clock:history.append((clock,q))
        return result
    session.environment.sim_step=step

    def drive(execution,*,segment,joint_targets,arrived,budget):
        s=execution.session
        if s is not session:return original_drive(execution,segment=segment,joint_targets=joint_targets,arrived=arrived,budget=budget)
        start=s._proprioception()['end_effectors']
        budget=s.adjust_motion_segment_budget(execution,segment,joint_targets,budget)
        # A bounded extra convergence window. No change to torque/gravity.
        budget+=25;execution.budget=max(execution.budget,execution.used+budget)
        from ora.environment.backends.robodojo.reachability import fk_link6
        monitor=B601ProgressMonitor({a:start[a]['arm_joint_qpos'] for a in joint_targets},joint_targets,budget=budget,
            initial_poses={a:start[a]['pose_xyz_xyzw'] for a in joint_targets},
            target_poses={a:fk_link6(s,a,q) for a,q in joint_targets.items()})
        control={execution.arm_key(a):{'position':list(q)} for a,q in joint_targets.items()}
        session.constant_hold_arms=set()
        tolerance=.004 if session.config.get('no_model_diagnostic',False) else JOINT_RAD
        stable={a:0 for a in joint_targets}
        def settled(current):
            monitor.sample({a:current[a]['arm_joint_qpos'] for a in joint_targets})
            monitor.observe_pose_progress(current)
            for arm,target in joint_targets.items():
                feedback=velocity_feedback(s,arm)
                residual=float(np.max(np.abs(np.asarray(target)-current[arm]['arm_joint_qpos'])))
                if residual<=JOINT_RAD:session.constant_hold_arms.add(arm)
                low=feedback['encoder_window_speed_max_rad_s'] is not None and feedback['encoder_window_speed_max_rad_s']<=SPEED_RAD_S
                from ora.environment.backends.robodojo.reachability import fk_link6
                fk_state=dict(current[arm],pose_xyz_xyzw=fk_link6(s,arm,current[arm]['arm_joint_qpos']))
                good=bool(arrived[arm](fk_state) and arrived[arm](current[arm]) and residual<=tolerance and low)
                stable[arm]=stable[arm]+1 if good else 0
                done=stable[arm]*.04>=STABLE_SECONDS
                s.convergence[arm]={'reached':done,'joint_residual_max_rad':residual,
                    'stable_seconds':stable[arm]*.04,'velocity':feedback,'segment':segment,
                    'joint_tolerance_rad':tolerance,'manufacturer_fk_checked':True,
                    'constant_final_target':arm in session.constant_hold_arms}
                # Give small residuals the full additional 1s to settle. Large
                # stalled motion retains the original protective measured hold.
                if arm not in monitor.latched and not done and monitor.frozen(arm) and (residual>.05 or monitor.ticks>=budget):
                    control[execution.arm_key(arm)]={'position':monitor.latch(arm,current[arm])}
            return all(s.convergence[a]['reached'] or monitor.stalled(a) for a in joint_targets)
        try:
            used=s._run_native_control(action_id=str(execution.action['action_id']),control=control,
                held_targets=execution.held_targets,journal=execution.journal,tracking=execution.tracking,
                segment=segment,reached=settled,budget=budget)
        finally:session.constant_hold_arms=set()
        execution.used+=used
        current=s._proprioception()['end_effectors']
        for arm in joint_targets:
            if not s.convergence.get(arm,{}).get('reached') and arm not in monitor.latched:
                monitor.latch(arm,current[arm])
        motion_stall._hold_last_stalls(execution,monitor)
        return used,monitor
    original_drive=motion_stall.drive_until_settled
    motion_stall.drive_until_settled=drive


def velocity_feedback(session,arm):
    robot=session.robots[arm];manager=session.environment.robot_manager
    art=manager.robot_key[manager.robot_list.index(robot)]
    raw=art.root_physx_view.get_dof_velocities()[0,robot.arm_joint_indices].detach().cpu().numpy()
    cached=art.data.joint_vel[0,robot.arm_joint_indices].detach().cpu().numpy()
    h=session.encoder_history[arm]
    speed=None;peak=None;duration=0.
    if len(h)>1:
        duration=(h[-1][0]-h[0][0])*.004
        if duration>0:
            speed=(h[-1][1]-h[0][1])/duration
            steps=[(b[1]-a[1])/((b[0]-a[0])*.004) for a,b in zip(h,list(h)[1:]) if b[0]>a[0]]
            peak=float(np.max(np.abs(steps)))
    return {'raw_physx_velocity_rad_s':raw.tolist(),'isaaclab_velocity_rad_s':cached.tolist(),
        'encoder_difference_velocity_rad_s':None if speed is None else speed.tolist(),
        'encoder_window_speed_max_rad_s':peak if duration>=.1-1e-8 else None,
        'window_sim_seconds':duration,'physics_step':session._clock(),
        'raw_vs_cached_max_difference_rad_s':float(np.max(np.abs(raw-cached))),
        'raw_vs_encoder_max_difference_rad_s':None if speed is None else float(np.max(np.abs(raw-speed))),
        'raw_velocity_quality':'unverified_raw_solver_buffer; not used for static arrival',
        'control_velocity_source':'live_encoder_difference',
        'convergence_source':'maximum consecutive live encoder difference over 0.1 simulated seconds',
        'raw_velocity_is_not_overwritten':True}
