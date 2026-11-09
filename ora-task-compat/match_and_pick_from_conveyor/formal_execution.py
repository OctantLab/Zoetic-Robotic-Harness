"""Online execution without private scoring; persistent queryable terminal states."""
from copy import deepcopy
import gzip
import hashlib
import json
import time
import uuid
from formal_io import save, public_feedback, sha


class OfflineEvaluation:
    def __init__(self,session):
        self.session=session;self.env=session.environment
        self.reward=self.env.reward_manager
        self.original_step=self.reward.step;self.original_get=self.reward.get_reward
        self.skipped=0;self.blocked=0;self.closed=False
        def skip(*a,**k):self.skipped+=1
        def deny(*a,**k):
            self.blocked+=1
            raise RuntimeError('private evaluator unavailable during online execution')
        self.reward.step=skip;self.reward.get_reward=deny
        # Keep original tick/cadence, queue, physics and native budget. The
        # original transition consulted private success and is replaced only
        # inside this task process. No outcome feeds back into control.
        def public_budget_only():
            if int(self.env.take_action_cnt[0])>=int(self.env.step_lim):
                self.session._fault('native_action_budget_exhausted')
            return None
        self.env.advance_official_terminal=public_budget_only
        self.session.official_terminal=None
        persist=session._persist_receipt
        def projected_metadata(receipt,**kwargs):
            receipt['official_evaluator_queried']=False
            return persist(receipt,**kwargs)
        session._persist_receipt=projected_metadata

    def finish(self):
        if self.closed:raise RuntimeError('offline evaluation already completed')
        self.closed=True
        self.reward.step=self.original_step;self.reward.get_reward=self.original_get
        self.original_step(env_idx_list=[0])
        value={'online_reward_steps_skipped':self.skipped,'online_reward_calls_blocked':self.blocked,
            'evaluation_phase':'after all model/execution activity',
            'original_reward':self.original_get(final_check=False),
            'not_official_benchmark':True,'intermediate_transition_score_not_replayed':True}
        save(self.session.output_root/'private-offline-evaluation.json',value)
        return value


class ActionChannel:
    def __init__(self,run,session):
        self.run,self.session=run,session;self.states={};self.cancelled=set();self.active=None
        self.capture=None;self.cancel_after_ticks=None
        original=session._run_native_control
        def run_control(**kwargs):
            if self.active in self.cancelled:return 0
            previous=kwargs['reached']
            def stop(measured):
                if time.monotonic()-self.started>120:self.cancelled.add(self.active)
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
        return s._proprioception()['end_effectors']

    def execute(self,action):
        from ora.orchestrator.action_executor import execute_runtime_action
        identifier=action['action_id'];signature=hashlib.sha256(json.dumps(action,sort_keys=True).encode()).hexdigest()
        import re
        if not isinstance(identifier,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,191}',identifier):
            raise ValueError('invalid action identifier')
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


class Recorder:
    def __init__(self,run,session):
        self.run,self.session=run,session;self.active=None;self.started=time.monotonic();self.last=0;self.count=0
        self.private=gzip.open(run/'private-physics.jsonl.gz','wt');self.chain='0'*64;self.steps=0;self.errors=[]
        (run/'motion-frames').mkdir()
        original=session.environment.sim_step
        def step(*a,**k):
            out=original(*a,**k)
            if self.active:
                row={'step':session._clock(),'action_id':self.active,'blocks':self.blocks(),
                     'robot':session._proprioception(),'previous_sha256':self.chain}
                data=json.dumps(row,sort_keys=True,separators=(',',':'))
                self.chain=hashlib.sha256(data.encode()).hexdigest();self.private.write(data+'\n');self.steps+=1
                self.take()
            return out
        session.environment.sim_step=step

    def blocks(self):
        # Generic private recorder: actor transforms never enter Publisher.
        out=[]
        for art in self.session.environment.robot_manager.robot_key:
            out.append({'robot_joints':art.root_physx_view.get_dof_positions().detach().cpu().tolist()})
        return out

    def take(self,force=False):
        if self.active is None or not force and time.monotonic()-self.last<.1:return
        import numpy as np
        from PIL import Image,ImageDraw
        raw=self.session.environment.get_obs()
        row={'index':self.count,'action_id':self.active,'simulation_seconds':self.session._clock()*.004,
             'project_wall_seconds':time.monotonic()-self.started,'paths':{}}
        for camera,source in (('head','cam_head'),('left_wrist','cam_left_wrist'),('right_wrist','cam_right_wrist')):
            rgb=np.asarray(raw['vision'][source]['color']);h,w=rgb.shape[:2]
            im=Image.new('RGB',(w,h+56));im.paste(Image.fromarray(rgb),(0,0))
            ImageDraw.Draw(im).text((8,h+8),f'{camera} | project {row["project_wall_seconds"]:.3f}s | sim {row["simulation_seconds"]:.3f}s',fill='white')
            path=self.run/'motion-frames'/f'{self.count:05d}-{camera}.png';im.save(path)
            row['paths'][camera]=str(path.relative_to(self.run))
        with (self.run/'motion-timeline.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        self.count+=1;self.last=time.monotonic()

    def close(self):
        self.private.close()
        save(self.run/'private-recorder-index.json',{'physics_steps_recorded':self.steps,'last_chain_sha256':self.chain,
            'compressed_sha256':sha(self.run/'private-physics.jsonl.gz'),'motion_captures':self.count,
            'sampling':'every active-action 250Hz physics step; no idle sampling',
            'contact_scope':'separate existing drive diagnostics; not full-scene continuous collision certificate'})
