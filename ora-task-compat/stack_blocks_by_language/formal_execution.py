"""Online execution without private scoring; persistent queryable terminal states."""
from copy import deepcopy
import gzip
import hashlib
import json
import time
import uuid
from formal_io import save, public_feedback, sha


class ActionChannel:
    def __init__(self,run,session):
        self.run,self.session=run,session;self.states={};self.cancelled=set();self.active=None
        self.capture=None;self.cancel_after_ticks=None
        original=session._run_native_control
        def run_control(**kwargs):
            if self.active is None:return original(**kwargs)
            if self.active in self.cancelled:return 0
            previous=kwargs['reached']
            def stop(measured):
                # This bounds the synchronous simulator RPC, including rendering
                # and evidence I/O. Pure numeric computation keeps its separate
                # runtime limit; model calls have no hard timeout.
                if time.monotonic()-self.started>600:self.cancelled.add(self.active)
                if self.cancel_after_ticks is not None:
                    self.cancel_after_ticks-=1
                    if self.cancel_after_ticks<=0:self.cancelled.add(self.active)
                return self.active in self.cancelled or previous(measured)
            return original(**{**kwargs,'reached':stop})
        session._run_native_control=run_control

    def query(self,action_id):
        if action_id not in self.states:raise ValueError('unknown action in this run')
        return deepcopy(self.states[action_id]['public'])

    def cancel(self,action_id):
        if action_id not in self.states:raise ValueError('unknown action in this run')
        state=self.states[action_id]['public']
        if state['state'] in ('queued','running'):
            self.cancelled.add(action_id)
            return {'action_id':action_id,'cancel_requested':True,'terminal':False}
        return {'action_id':action_id,'cancel_requested':False,'terminal':True,'state':state['state']}

    def hold_measured(self,arms,gripper=False):
        import torch
        s=self.session;m=s.environment.robot_manager;measured=s._proprioception()['end_effectors']
        for arm in arms:
            robot=s.robots[arm];art=m.robot_key[m.robot_list.index(robot)]
            if gripper:
                values=measured[arm]['gripper_finger_qpos'];ids=robot.gripper_joint_indices
                key=m.process_name(robot.gripper_name)
                s.gripper_directives[arm]=float(measured[arm]['gripper'])
            else:
                values=measured[arm]['arm_joint_qpos'];ids=robot.arm_joint_indices
                key=m.process_name(robot.arm_name);s.pose_targets[arm]=list(measured[arm]['pose_xyz_xyzw'])
            m.control_manager.prev_control[0][key]['position']=list(values)
            art.set_joint_position_target(torch.tensor([values],device=art.device),joint_ids=ids)
            art.write_data_to_sim()
        return s._proprioception()['end_effectors']

    def execute(self,action):
        from ora.orchestrator.action_executor import execute_runtime_action
        identifier=action['action_id']
        import re
        if not isinstance(identifier,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,160}',identifier):raise ValueError('invalid action ID')
        signature=hashlib.sha256(json.dumps(action,sort_keys=True).encode()).hexdigest()
        if identifier in self.states:
            if self.states[identifier]['signature']!=signature:raise ValueError('same action ID with different content')
            return self.query(identifier)
        if self.active is not None:raise ValueError('another command is active')
        state={'action_id':identifier,'state':'queued','terminal':False}
        self.states[identifier]={'signature':signature,'public':state}
        self.active=identifier;self.started=time.monotonic();before=self.session._clock()
        state['state']='running';save(self.run/'action-results'/f'{identifier}.json',state)
        if self.capture:self.capture.active=identifier;self.capture.take(True)
        try:
            receipt=execute_runtime_action(self.session,action)
            feedback=public_feedback(receipt)
            record=receipt.get('receipt',receipt)
            arms=record.get('target_arms',[])
            cancelled=identifier in self.cancelled
            if cancelled:
                self.hold_measured(arms,gripper=action['action']=='set_gripper')
                feedback['execution_status']='cancelled';feedback['failure_code']='cancelled_or_action_deadline'
            elif action['action']=='set_gripper' and record.get('execution_status')!='reached':
                # Obstruction before the empty-jaw endpoint is not a successful
                # grasp, but replacing the bounded closing drive with encoder
                # position removes its holding force. Keep the actual applied
                # drive and separately publish measured fingers; later arm
                # motion must preserve that drive, never an older open target.
                feedback['partial_close_hold']='measured fingers reported; last applied bounded drive retained; grasp unverified'
            feedback['after']=self.session._proprioception()['end_effectors']
            state.update(state='cancelled' if cancelled else 'completed',terminal=True,result=feedback,
                         executed_physics_steps=self.session._clock()-before)
        except Exception as exc:
            save(self.run/'private-action-errors'/f'{identifier}.json',{'exception':repr(exc),'action':action})
            arms=list(action.get('arguments',{}).get('targets',{}))
            if self.session._clock()>before:self.hold_measured(arms,gripper=action['action']=='set_gripper')
            state.update(state='failed',terminal=True,error={'code':'action_rejected_or_execution_failed',
                'detail':'Private diagnostic saved; use current measured state and fresh observation.'},
                executed_physics_steps=self.session._clock()-before,after=self.session._proprioception()['end_effectors'])
        finally:
            if self.capture:self.capture.take(True);self.capture.active=None
            state['wall_seconds']=time.monotonic()-self.started
            save(self.run/'action-results'/f'{identifier}.json',state)
            self.active=None
        return deepcopy(state)
