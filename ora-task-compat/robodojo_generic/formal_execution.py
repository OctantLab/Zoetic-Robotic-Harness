"""Online execution without private scoring; persistent queryable terminal states."""
import private_marker
from copy import deepcopy
import gzip
import hashlib
import json
import time
import uuid
from formal_io import save, public_feedback, sha


class OfflineEvaluation:
    """Original task scoring kept private: transitions are recorded every tick,
    nothing is exposed to the policy and success never ends the episode early.
    The original final score is read once, after all policy activity."""
    def __init__(self,session):
        self.session=session;self.env=session.environment
        self.reward=self.env.reward_manager
        self.original_get=self.reward.get_reward
        self.steps=0;self.blocked=0;self.closed=False
        original_step=self.reward.step
        self.first_met_tick=None;self.groups_at_start=None;self.score_defined=None
        def groups():
            try:return len(self.reward.check_list[0])
            except Exception:return None
        def private_step(*a,**k):
            if self.groups_at_start is None:
                self.groups_at_start=groups()
                try:self.score_defined=bool(self.reward.score_list[0])
                except Exception:self.score_defined=None
            self.steps+=1
            out=original_step(*a,**k)
            # v0.4.8: the original manager removes a condition group on the tick it is met. Remember the first tick at which
            # none is left, so the readout can say whether success came inside the task's original tick limit.
            if self.first_met_tick is None and self.groups_at_start and groups()==0:self.first_met_tick=self.steps
            return out
        def deny(*a,**k):
            self.blocked+=1
            raise RuntimeError('private evaluator unavailable during online execution')
        self.reward.step=private_step;self.reward.get_reward=deny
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
        self.reward.get_reward=self.original_get
        error=None;reward=None;pending={};native_score=None
        def remaining():
            out={}
            for name in ('check_list','final_check_list','trigger_check_list'):
                try:out[name]=[[str(c[0]) if isinstance(c,(tuple,list)) and c else str(c) for c in group] for group in getattr(self.reward,name)[0]]
                except Exception:pass
            return out
        try:
            # The original conditions were registered once at reset and are evaluated (and removed when met) on every native
            # tick. They must NOT be registered again here: until v0.4.1 this method called env.run_reward() first, which appended a
            # fresh unmet group, so original_reward read 0.0 for every run regardless of what happened (found 2026-11-11).
            pending['before_final_check']=remaining()
            reward=[float(x) for x in self.reward.get_reward(final_check=True)]
            pending['after_final_check']=remaining()
            try:
                score=self.reward.get_score(reward)
                native_score=[float(x) if x is not None else None for x in score]
            except Exception as exc:native_score={'unavailable':repr(exc)[:160]}
        except Exception as exc:error=repr(exc)
        limit=getattr(self.session,'original_native_step_limit',None)
        value={'task':self.session.config['task'],'online_private_reward_steps':self.steps,'online_reward_reads_blocked':self.blocked,
            'evaluation_phase':'after all model/execution activity','original_reward':reward,
            'original_final_task_condition':bool(reward and reward[0]>=1.0),'error':error,
            'original_conditions_still_unmet':pending,
            # v0.4.8: tasks that register no process score always returned 0.0 here, which read like a failure.
            'original_native_score':native_score if self.score_defined is not False else None,
            'original_native_score_defined':self.score_defined,
            'first_tick_all_condition_groups_met':self.first_met_tick,
            'original_tick_limit':limit,
            'met_within_original_tick_limit':(self.first_met_tick<=limit) if (self.first_met_tick and limit) else (False if limit and reward and reward[0]<1.0 else None),
            'environment_success_flag':bool(self.env.success[0]) if hasattr(self.env,'success') else None,
            'evaluator_readout':'v0.4.2: conditions are not re-registered before the final read; v0.4.8: first-met tick and original limit recorded',
            'scoring':'original RoboDojo reward manager; transitions recorded privately every tick, read once at the end',
            'not_official_benchmark':True}
        private_marker.tag(value,'offline_evaluation');save(self.session.output_root/'private-offline-evaluation.json',value)
        return value


ACTION_TICK_LIMIT=500    # native ticks (20 s simulated) per action with the composite tool set
ACTION_WALL_LIMIT_S=900


class ActionChannel:
    def __init__(self,run,session):
        self.run,self.session=run,session;self.states={};self.cancelled=set();self.active=None
        self.capture=None;self.cancel_after_ticks=None
        from composite_tools import is_composite
        self.tick_deadline=is_composite(session.config)
        self.skill_tools=None;self.publisher=None
        original=session._run_native_control
        def run_control(**kwargs):
            if self.active in self.cancelled:return 0
            previous=kwargs['reached']
            def stop(measured):
                # Composite tool set: deadline counted in native ticks (host-load independent); wall time only as a last resort.
                if self.tick_deadline:
                    self.ticks_in_action=getattr(self,'ticks_in_action',0)+1
                    if self.ticks_in_action>ACTION_TICK_LIMIT or time.monotonic()-self.started>ACTION_WALL_LIMIT_S:self.cancelled.add(self.active)
                elif time.monotonic()-self.started>120:self.cancelled.add(self.active)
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
        s=self.session;m=s.environment.robot_manager;measured=s.backend.proprioception()['end_effectors']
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
        return s.backend.proprioception()['end_effectors']

    def execute(self,action):
        from ora.orchestrator.action_executor import execute_runtime_action,execute_skill_sequence
        from ora.contracts import SKILL_SEQUENCE_ACTION_SCHEMA
        identifier=action['action_id'];signature=hashlib.sha256(json.dumps(action,sort_keys=True).encode()).hexdigest()
        if identifier in self.states:
            if self.states[identifier]['signature']!=signature:raise ValueError('same action ID with different content')
            return self.query(identifier)
        if self.active is not None:raise ValueError('another command is active')
        state={'action_id':identifier,'state':'queued','terminal':False}
        self.states[identifier]={'signature':signature,'public':state}
        self.active=identifier;self.started=time.monotonic();self.ticks_in_action=0;before=self.session.backend.physics_step()
        is_skill=action['schema']==SKILL_SEQUENCE_ACTION_SCHEMA
        skill_stages=[];skill_arms=set()
        def public_stages(stages):
            return [{'stage':s['stage'],'status':s['status'],'reason':s.get('reason'),
                'action_id':s.get('action_id'),'result':public_feedback(s['receipt']) if s.get('receipt') else None}
                for s in stages]
        state['state']='running';save(self.run/'action-results'/f'{identifier}.json',state)
        if self.capture:self.capture.active=identifier;self.capture.take(True)
        try:
            if is_skill:
                if self.skill_tools is None or self.publisher is None:raise ValueError('skill coordinator is not bound')
                def fresh():
                    self.publisher.publish();self.skill_tools.refresh_pointer()
                    raw,root=self.publisher.raw
                    return deepcopy(raw),root
                def drive(*args,**kwargs):
                    value=self.skill_tools.runtime.drive_skill_stage(*args,**kwargs)
                    if value.get('kind')=='mutation':
                        args=value['action']['arguments']
                        skill_arms.update(args.get('targets',{}))
                        if args.get('arm') in self.session.robots:skill_arms.add(args['arm'])
                    return value
                def build(**kwargs):
                    skill_stages[:]=deepcopy(kwargs['stages'])
                    return self.skill_tools.runtime.build_skill_receipt(**kwargs)
                raw,root=self.publisher.raw
                receipt,_=execute_skill_sequence(self.session,action,
                    initial_observation=deepcopy(raw),initial_observation_root=root,
                    drive_stage=drive,build_receipt=build,
                    capture_observation=fresh,
                    should_stop=lambda:self.active in self.cancelled or time.monotonic()-self.started>(ACTION_WALL_LIMIT_S if self.tick_deadline else 120))
                save(self.run/'private-skill-receipts'/f'{identifier}.json',receipt)
            else:receipt=execute_runtime_action(self.session,action)
            feedback=public_feedback(receipt)
            record=receipt.get('receipt',receipt)
            arms=record.get('target_arms',[])
            if is_skill:
                arms=sorted(skill_arms)
                feedback={'action_id':identifier,'action':action['arguments']['skill'],
                    'execution_status':record['status'],'stop_reason':record['stop_reason'],
                    'dispatched_stage_actions':record['dispatched_stage_actions'],
                    'stages':public_stages(record['stage_receipts']),
                    'claim_boundary':'stage execution and public sensor estimates; no task success determination'}
            cancelled=identifier in self.cancelled
            if cancelled:
                if arms:
                    if is_skill:self.hold_measured(arms,gripper=False)
                    self.hold_measured(arms,gripper=is_skill or action.get('action')=='set_gripper')
                feedback['execution_status']='cancelled';feedback['failure_code']='cancelled_or_action_deadline'
            elif action.get('action')=='set_gripper' and record.get('execution_status')!='reached':
                # Obstruction before the empty-jaw endpoint is not a successful
                # grasp, but replacing the bounded closing drive with encoder
                # position removes its holding force. Keep the actual applied
                # drive and separately publish measured fingers; later arm
                # motion must preserve that drive, never an older open target.
                feedback['partial_close_hold']='measured fingers reported; last applied bounded drive retained; grasp unverified'
            feedback['after']=self.session.backend.proprioception()['end_effectors']
            state.update(state='cancelled' if cancelled else 'completed',terminal=True,result=feedback,
                         executed_physics_steps=self.session.backend.physics_step()-before)
        except Exception as exc:
            import traceback as _tb;save(self.run/'private-action-errors'/f'{identifier}.json',{'exception':repr(exc),'action':action,'traceback':_tb.format_exc()})
            arms=sorted(skill_arms) if is_skill else list(action.get('arguments',{}).get('targets',{}))
            if arms and self.session.backend.physics_step()>before:self.hold_measured(arms,gripper=action.get('action')=='set_gripper')
            state.update(state='failed',terminal=True,error={'code':'action_rejected_or_execution_failed',
                'detail':'Private diagnostic saved; use current measured state and fresh observation.'},
                executed_physics_steps=self.session.backend.physics_step()-before,after=self.session.backend.proprioception()['end_effectors'])
            if is_skill:state['stages']=public_stages(skill_stages)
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
                row={'step':session.backend.physics_step(),'action_id':self.active,'blocks':self.blocks(),
                     'robot':session.backend.proprioception(),'previous_sha256':self.chain}
                private_marker.tag(row,'private_physics')
                data=json.dumps(row,sort_keys=True,separators=(',',':'),default=lambda o:o.item() if hasattr(o,'item') else str(o))
                self.chain=hashlib.sha256(data.encode()).hexdigest();self.private.write(data+'\n');self.steps+=1
                self.take()
            return out
        session.environment.sim_step=step

    def blocks(self):
        lm=self.session.environment.scene_manager.layout_manager;rows=[]
        if not hasattr(self,'_labels'):
            self._labels=[]
            for label in lm.get_labels_by_prefix(0,''):
                try:
                    lm.get_instance_pose(label=label,env_idx=0);self._labels.append(label)
                except Exception:pass
        def arr(v):
            v=v.detach().cpu().numpy() if hasattr(v,'detach') else v
            return [float(x) for x in (v.reshape(-1) if hasattr(v,'reshape') else v)]
        for label in self._labels:
            try:
                pos,quat=lm.get_instance_pose(label=label,env_idx=0)
                rows.append({'label':label,'position_m':arr(pos),'orientation_wxyz':arr(quat)})
            except Exception:pass
        return rows

    def take(self,force=False):
        # v0.4.3: besides the 0.1 s wall interval, an unforced frame needs one native tick (0.04 s) of simulation since the
        # last one. Review videos are 25 fps in simulation time, so denser frames were never shown; on a loaded host every
        # physics step used to capture (271 frames for a 1.6 s move, 535 s of wall time).
        if self.active is None:return
        if not force and (time.monotonic()-self.last<.1 or self.session.backend.physics_step()-getattr(self,'last_clock',-10**9)<10):return
        import numpy as np
        from PIL import Image,ImageDraw
        raw=self.session.environment.get_obs()
        row={'index':self.count,'action_id':self.active,'simulation_seconds':self.session.backend.backend_seconds(),
             'project_wall_seconds':time.monotonic()-self.started,'paths':{}}
        for camera,source in (('head','cam_head'),('left_wrist','cam_left_wrist'),('right_wrist','cam_right_wrist')):
            rgb=np.asarray(raw['vision'][source]['color']);h,w=rgb.shape[:2]
            im=Image.new('RGB',(w,h+56));im.paste(Image.fromarray(rgb),(0,0))
            ImageDraw.Draw(im).text((8,h+8),f'{camera} | project {row["project_wall_seconds"]:.3f}s | sim {row["simulation_seconds"]:.3f}s',fill='white')
            path=self.run/'motion-frames'/f'{self.count:05d}-{camera}.png';im.save(path)
            row['paths'][camera]=str(path.relative_to(self.run))
        with (self.run/'motion-timeline.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        self.count+=1;self.last=time.monotonic();self.last_clock=self.session.backend.physics_step()

    def flush(self):
        # Called once per round so a killed run keeps its physics record up to the last finished round.
        try:self.private.flush()
        except Exception:pass

    def close(self):
        self.private.close()
        save(self.run/'private-recorder-index.json',{'physics_steps_recorded':self.steps,'last_chain_sha256':self.chain,
            'compressed_sha256':sha(self.run/'private-physics.jsonl.gz'),'motion_captures':self.count,
            'sampling':'every active-action 250Hz physics step; no idle sampling',
            'contact_scope':'separate existing drive diagnostics; not full-scene continuous collision certificate'})
