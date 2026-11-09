"""Simulator-side robot transactions. Does not query environmental geometry."""
import json
import math
from pathlib import Path
import time
import numpy as np
from control_protocol import command_id
from robot_feedback import tracking,gripper_diagnostics,TRACKING_LIMITS

NAMES=[f'joint{i}' for i in range(1,7)]+['joint_left','joint_right']

def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,allow_nan=False));temp.replace(path)

class RobotCommandQueue:
    def __init__(self,robot,directory,robot_model=None):
        self.robot=robot;self.directory=Path(directory)
        self.commands=self.directory/'commands';self.replies=self.directory/'replies'
        self.statuses=self.directory/'statuses';self.cancels=self.directory/'cancels'
        for p in (self.commands,self.replies,self.statuses,self.cancels):p.mkdir(parents=True,exist_ok=True)
        self.lease_path=self.directory/'lease.json'
        self.indices=[list(robot.dof_names).index(x) for x in NAMES]
        props=robot.dof_properties
        self.limits=np.column_stack((props['lower'],props['upper']))[self.indices]
        self.active=None;self.last_action_id=None;self.last_target=self.measured()
        self.grip_status='position';self.grip_target=self.last_target[-2:].copy()
        self.contact_ticks=0;self.contact_threshold_n=1.;self.force_limit_n=8.
        self.holding=False
        self.robot_model=robot_model
        self.arm_hold_target=self.last_target[:6].copy()
        self.previous_measured=self.measured()
        self.measured_velocity=np.zeros(8)

    def measured(self): return np.asarray(self.robot.get_joint_positions(),dtype=float)[self.indices].copy()

    def _lease(self,lease_id,allow_revoked=False):
        v=json.loads(self.lease_path.read_text())
        if v['lease_id']!=lease_id or (v['revoked'] and not allow_revoked) or v['expires_monotonic_ns']<=time.monotonic_ns():
            raise ValueError('invalid_lease')
        return v

    def _apply(self,q):
        from isaacsim.core.utils.types import ArticulationAction
        full=np.asarray(self.robot.get_joint_positions()).copy();full[self.indices]=q
        self.robot.apply_action(ArticulationAction(joint_positions=full))
        self.last_target=np.asarray(q).copy()

    def _hold(self,preserve_arm=False):
        q=self.measured()
        # Position targets alone do not measure grip. Keep the bounded drive target
        # after contact; a failed arm trajectory must not implicitly release fingers.
        if self.holding:q[-2:]=self.grip_target
        # A partial/cancelled close may never establish bilateral contact.
        # Freeze its measured finger positions, not the pre-close open target.
        # This is position retention only, never a claim of a secured grasp.
        self.grip_target=q[-2:].copy()
        if preserve_arm:q[:6]=self.arm_hold_target
        self.arm_hold_target=q[:6].copy()
        self._apply(q)

    def _limit_gripper_force(self,limit):
        # Robot drive limit, not a claim about calibrated fingertip normal force.
        self.robot.get_articulation_controller().set_max_efforts(
            np.array([limit,limit]),joint_indices=np.array(self.indices[-2:]))

    def _contact(self):
        try:
            efforts=np.abs(np.asarray(self.robot.get_measured_joint_efforts())[self.indices[-2:]])
            velocities=np.abs(np.asarray(self.robot.get_joint_velocities())[self.indices[-2:]])
            return bool(np.all(efforts>=self.contact_threshold_n) and np.all(velocities<.003))
        except (AttributeError,TypeError,IndexError): return False

    def _status(self,action,status,error=None,terminal=False,arm='pending'):
        measured=self.measured();target=action.get('target')
        v=dict(request_id=action['request_id'],status=status,error=error,terminal=terminal,
               executed=action.get('elapsed',0)>0,elapsed_sim_s=float(action.get('elapsed',0)),
               joint_positions=measured.tolist(),joint_error=(measured-target).tolist() if target is not None else None,
               arm_status=arm,gripper_status=self.grip_status,lease_valid=True)
        v['drive_joint_targets']=self.last_target.tolist()
        try:efforts=self.robot.get_measured_joint_efforts()[self.indices]
        except (AttributeError,TypeError,IndexError):efforts=None
        v['gripper_diagnostics']=gripper_diagnostics(measured,self.measured_velocity,efforts)
        v['tracking_diagnostics']=tracking(self.robot_model,measured,target) if target is not None else None
        try:self._lease(action['lease_id'])
        except (ValueError,OSError,KeyError):v['lease_valid']=False
        write(self.statuses/(action['request_id']+'.json'),v)
        if terminal:write(self.replies/(action['request_id']+'.json'),v)
        return v

    def _finish(self,status,error=None,arm='pending'):
        if status=='completed' and self.active['op']=='move_joints':
            self.arm_hold_target=self.last_target[:6].copy()
        self._status(self.active,status,error,True,arm);self.last_action_id=self.active['request_id'];self.active=None

    def tick(self,dt=1/120):
        if not math.isfinite(dt) or not 0<dt<=.1:raise ValueError('Invalid physics timestep')
        measured=self.measured()
        self.measured_velocity=(measured-self.previous_measured)/dt
        self.previous_measured=measured
        if self.active:
            a=self.active;cancel=self.cancels/(a['request_id']+'.json')
            try:
                self._lease(a['lease_id'])
                if time.monotonic_ns()>=a['expires_monotonic_ns']:raise ValueError('expired')
                if cancel.exists():raise InterruptedError('cancel')
            except (ValueError,OSError,KeyError,InterruptedError) as exc:
                self._hold();self._finish('cancelled','cancelled' if isinstance(exc,InterruptedError) else 'lease_or_command_expired')
                cancel.unlink(missing_ok=True)
            else:
                a['elapsed']+=dt;ratio=min(1.,a['elapsed']/a['duration']);s=ratio*ratio*(3-2*ratio)
                q=a['start']+s*(a['target']-a['start'])
                # Small bounded integral correction of steady drive deflection.
                # Only self joint feedback, at the end of an arm trajectory.
                # Large tracking failures and fast motion never accumulate it.
                if a['op']=='move_joints' and ratio>=1:
                    error=a['target'][:6]-self.measured()[:6]
                    if np.max(np.abs(error))<=.02 and np.max(np.abs(self.measured_velocity[:6]))<=.05:
                        a['arm_bias']=np.clip(a.get('arm_bias',np.zeros(6))+
                            np.clip(3.*error,-.02,.02)*dt,-.012,.012)
                    q[:6]=np.clip(q[:6]+a.get('arm_bias',np.zeros(6)),self.limits[:6,0],self.limits[:6,1])
                if a['op']=='move_joints' and a['preserve_grip']:q[-2:]=self.grip_target
                if a['op']=='gripper' and a['mode']=='close':
                    self.contact_ticks=self.contact_ticks+1 if self._contact() else 0
                    if self.contact_ticks>=4:
                        self.grip_target=q[-2:].copy();self.holding=True;self.grip_status='contact_suspected'
                        self._apply(q);self._finish('completed',arm='not_requested')
                        return
                self._apply(q)
                if ratio>=1:
                    measured=self.measured()
                    pose_ok=tracking(self.robot_model,measured,a['target'])['within_tolerance']
                    stable=bool(np.all(np.abs(self.measured_velocity[:6])<=TRACKING_LIMITS['stable_velocity_rad_s']))
                    a['stable_s']=a.get('stable_s',0.)+dt if pose_ok and stable else 0.
                    arm_ok=a['stable_s']>=TRACKING_LIMITS['stable_seconds']-1e-8
                    fingers_ok=bool(np.all(np.abs(measured[-2:]-a['target'][-2:])<=.002))
                    reached=(arm_ok and (a['preserve_grip'] or fingers_ok)) if a['op']=='move_joints' else (a['mode']=='maintain' or fingers_ok)
                    if reached:
                        if a['op']=='gripper':
                            self.grip_target=a['target'][-2:].copy()
                            if a['mode']!='maintain':
                                self.grip_status='position' if a['mode'] in ('position','close') else 'opening'
                        self._finish('completed',arm='reached' if a['op']=='move_joints' else 'not_requested')
                    elif a['elapsed']>a['duration']+1.:
                        is_arm=a['op']=='move_joints'
                        if not is_arm or (arm_ok and not fingers_ok):self.grip_status='target_unreached'
                        self._hold(preserve_arm=not is_arm)
                        self._finish('partial','arm_tracking_failed' if is_arm and not arm_ok else 'tracking_failed',
                                     arm=('reached' if arm_ok else 'unreached') if is_arm else 'not_requested')
                if self.active and int(a['elapsed']/dt)%12==0:self._status(a,'running')
        for path in sorted(self.commands.glob('*.json'))[:8]:
            cmd={}
            rid=path.stem
            try:command_id(rid)
            except ValueError:continue
            if (self.replies/path.name).exists():path.unlink();continue
            try:
                if path.is_symlink() or path.stat().st_size>16384:raise ValueError('invalid_request')
                cmd=json.loads(path.read_text())
                if set(cmd)!={'request_id','lease_id','op','args','expires_monotonic_ns'} or cmd['request_id']!=rid:raise ValueError('invalid_request')
                lease=self._lease(cmd['lease_id'])
                if self.active:raise ValueError('busy')
                if (self.cancels/path.name).exists():raise InterruptedError('cancelled')
                if cmd['expires_monotonic_ns']<=time.monotonic_ns():raise ValueError('expired')
                args=cmd['args'];op=cmd['op'];start=self.measured();target=start.copy();mode='position';preserve=False
                duration=float(args['duration_s'])
                if not math.isfinite(duration) or not .1<=duration<=60:raise ValueError('invalid_args')
                if op=='move_joints':
                    if set(args)!={'positions','duration_s'}:raise ValueError('invalid_args')
                    positions=np.asarray(args['positions'],dtype=float)
                    if positions.shape==(6,):target[:6]=positions;target[-2:]=self.grip_target;preserve=True
                    elif positions.shape==(8,):target=positions
                    else:raise ValueError('invalid_args')
                elif op=='gripper':
                    if set(args)-{'opening_m','duration_s','mode','effort_limit_n'}:raise ValueError('invalid_args')
                    mode=args.get('mode','position')
                    if mode not in ('position','close','open','release','maintain'):raise ValueError('invalid_args')
                    limit=float(args.get('effort_limit_n',8.))
                    if not math.isfinite(limit) or not .1<=limit<=20:raise ValueError('invalid_args')
                    target[-2:]=self.grip_target if mode=='maintain' else float(args['opening_m'])/2
                    # Finger-only commands retain the last arm hold target. A
                    # new measured arm position each time would accumulate sag.
                    target[:6]=self.arm_hold_target
                else:raise ValueError('rejected')
                if target.shape!=(8,) or not np.isfinite(target).all() or np.any(target<self.limits[:,0]) or np.any(target>self.limits[:,1]):raise ValueError('limit_violation')
                speed=np.array([1.5]*6+[.04,.04]);delta=np.abs(target-start)
                if preserve or mode=='maintain':delta[-2:]=0
                if np.any(1.5*delta/duration>speed):raise ValueError('limit_violation')
                # Validate the whole request before changing drive parameters.
                if op=='gripper':
                    self._limit_gripper_force(limit);self.force_limit_n=limit
                    self.holding=mode=='maintain' and self.holding
                    self.grip_status='holding_estimated' if self.holding else 'closing' if mode=='close' else 'opening' if mode in ('open','release') else 'position'
                    self.contact_ticks=0
                elif not preserve:
                    self.grip_target=target[-2:].copy();self.holding=False;self.grip_status='position'
                self.active=dict(cmd,start=start,target=target,duration=duration,elapsed=0.,mode=mode,preserve_grip=preserve)
                self.last_action_id=rid;self._status(self.active,'accepted')
            except (ValueError,TypeError,KeyError,OSError,InterruptedError) as exc:
                error=str(exc) if str(exc) in {'busy','expired','invalid_args','invalid_request','limit_violation','cancelled'} else 'rejected'
                self._status({'request_id':rid,'lease_id':cmd.get('lease_id','') if isinstance(cmd,dict) else ''},'cancelled' if error=='cancelled' else 'failed',error,True)
            finally:path.unlink(missing_ok=True)

    def close(self):
        if self.active:self._hold();self._finish('cancelled','adapter_closed')
