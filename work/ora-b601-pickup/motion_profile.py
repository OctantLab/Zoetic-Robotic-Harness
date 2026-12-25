"""Robot-only B601 progress/timing adapter. No scene or contact input."""
from collections import deque
import math
import numpy as np
from ora.environment.backends.robodojo.motion_stall import NativeActionStallMonitor
from ora.environment.backends.robodojo.common import pose_error

NATIVE_DT_S=.04
JOINT_PROGRESS_RAD=.001
TCP_PROGRESS_M=.0003
ROTATION_PROGRESS_RAD=.003


def public_contract(profile='adaptive'):
    from ora.contracts.robodojo_arx import public_feedback_contract
    from robot_adapter import arm_effort_limits
    result=public_feedback_contract()
    result.update(schema='ora.b601-controller-feedback.v1',embodiment_id='b601_rs',profile=profile,gravity_enabled=True,
        arm_effort_limits_Nm=arm_effort_limits(),physics_dt_s=.004,control_period_s=.04,
        full_scene_collision_check=False,physical_grasp_calibration_verified=False)
    if profile=='adaptive':
        result.update(native_actions_per_command=None,
            arm_motion_window={'native_tick_range':[20,75], 'simulation_seconds_range':[.8,3.],
                'formula':'ceil(clamp(max_joint_delta_rad / 1.0 + 0.4, 0.8, 3.0) / 0.04)',
                'scope':'ordinary move/local segments only; recovery/gripper retain separate budgets; global episode budget still applies',
                'nominal_timing_not_calibrated':True},
            stall_rule={'candidate':'pose arrival not met; three successive 40ms samples with max joint step < 0.005 rad and nonzero joint residual',
                'additional_check_window_s':.12,
                'continue_if_any_error_reduction_at_least':{'joint_L2_rad':JOINT_PROGRESS_RAD,
                    'tcp_distance_m':TCP_PROGRESS_M,'orientation_rad':ROTATION_PROGRESS_RAD},
                'otherwise':'stop and hold measured arm joints; preserve gripper target',
                'not_a_collision_classifier':True})
    return result


def segment_ticks(initial, targets, velocity_limit=2.):
    distance=max(float(np.max(np.abs(np.asarray(targets[a])-initial[a]))) for a in targets)
    # Nominal half-speed allowance plus settling. Still bounded, not a proof
    # that the plant can follow or that the path is collision free.
    seconds=min(3.,max(.8,distance/(velocity_limit*.5)+.4))
    return int(math.ceil(seconds/NATIVE_DT_S))


class B601ProgressMonitor(NativeActionStallMonitor):
    def __init__(self, initial, targets, *, budget, initial_poses=None, target_poses=None):
        super().__init__(initial,targets,budget=budget)
        self.target_poses=target_poses or {}
        self.history={a:deque(maxlen=4) for a in targets}
        self.last_evidence={}
        for arm in targets:
            pose=(initial_poses or {}).get(arm)
            self.history[arm].append(self._errors(arm,initial[arm],pose))

    def _errors(self,arm,joints,pose):
        pos,rot=pose_error(self.target_poses[arm],pose) if arm in self.target_poses and pose else (None,None)
        return (float(np.linalg.norm(np.asarray(joints)-self.targets[arm])),pos,rot)

    def observe_pose_progress(self,current):
        for arm in self.targets:
            self.history[arm].append(self._errors(arm,current[arm]['arm_joint_qpos'],current[arm]['pose_xyz_xyzw']))

    def frozen(self,arm):
        if not super().frozen(arm):return False
        h=self.history[arm]
        if len(h)<4:return False
        gains=[a-b if a is not None and b is not None else None for a,b in zip(h[0],h[-1])]
        progressing=(gains[0]>=JOINT_PROGRESS_RAD or
                     gains[1] is not None and gains[1]>=TCP_PROGRESS_M or
                     gains[2] is not None and gains[2]>=ROTATION_PROGRESS_RAD)
        self.last_evidence[arm]={'window_sim_s':.12,'joint_residual_reduction_rad':gains[0],
            'tcp_distance_reduction_m':gains[1],'orientation_error_reduction_rad':gains[2],
            'low_joint_step_candidate':True,'progress_confirmed':bool(progressing)}
        return not progressing

    def progress(self,arm,state,**kwargs):
        result=super().progress(arm,state,**kwargs)
        result['b601_progress_check']=self.last_evidence.get(arm)
        result['profile']='b601-progress-v1'
        return result


def bind(session):
    from ora.environment.backends.robodojo.reachability import fk_link6
    def factory(initial,targets,*,budget):
        measured=session._proprioception()['end_effectors']
        return B601ProgressMonitor(initial,targets,budget=budget,
            initial_poses={a:measured[a]['pose_xyz_xyzw'] for a in targets},
            target_poses={a:fk_link6(session,a,j) for a,j in targets.items()})
    def adjust(execution,segment,targets,budget):
        # Explicit short recovery probes keep their original bounded windows.
        if segment not in ('move','local') or budget!=execution.remaining():return budget
        measured=session._proprioception()['end_effectors']
        wanted=segment_ticks({a:measured[a]['arm_joint_qpos'] for a in targets},targets)
        enlarged=max(budget,wanted)
        execution.budget=max(execution.budget,execution.used+enlarged)
        return enlarged
    session.motion_monitor_factory=factory
    session.adjust_motion_segment_budget=adjust
