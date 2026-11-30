"""Online execution without private scoring; persistent queryable terminal states."""
import private_marker
from copy import deepcopy
import gzip
import hashlib
import json
import time
import uuid
from formal_io import save, public_feedback, sha


ACTION_TICK_LIMIT=500    # native ticks (20 s simulated) per action with the composite tool set
ACTION_WALL_LIMIT_S=900


class ActionChannel:
    def __init__(self,run,session):
        from backend_protocol import StopCondition
        self.run,self.session=run,session;self.states={}
        self.capture=None
        from composite_tools import is_composite
        self.tick_deadline=is_composite(session.config)
        self.skill_tools=None;self.publisher=None
        # T2 step 5: the stop rule (cancel, per-action deadlines) is a StopCondition; the backend puts it into its control loop.
        self.stop=StopCondition(self.limits);session.backend.guard_control(self.stop)

    # The channel's stop state lives in self.stop; these names are what the rest of the harness and the host checks use.
    @property
    def cancelled(self):return self.stop.cancelled
    @property
    def active(self):return self.stop.active
    @property
    def started(self):return self.stop.started
    @property
    def cancel_after_ticks(self):return self.stop.cancel_after_ticks
    @cancel_after_ticks.setter
    def cancel_after_ticks(self,value):self.stop.cancel_after_ticks=value

    def limits(self):
        """(tick limit, wall limit s) of one action, read at every check. Composite tool set: counted in native ticks
        (host-load independent), wall time only as a last resort. Other tool sets: 120 s wall, no tick limit."""
        return (ACTION_TICK_LIMIT,ACTION_WALL_LIMIT_S) if self.tick_deadline else (None,120)

    def query(self,action_id):
        if action_id not in self.states:raise ValueError('unknown action in this run')
        return deepcopy(self.states[action_id]['public'])

    def cancel(self,action_id):
        if action_id not in self.states:raise ValueError('unknown action in this run')
        state=self.states[action_id]['public']
        if state['state'] in ('queued','running'):
            self.stop.request_cancel(action_id)
            return {'action_id':action_id,'cancel_requested':True,'terminal':False}
        return {'action_id':action_id,'cancel_requested':False,'terminal':True,'state':state['state']}

    def hold_measured(self,arms,gripper=False):
        # T2 step 4: the drive writes live in the backend (same reads and writes in the same order as the body that was here).
        return self.session.backend.hold(arms,'gripper' if gripper else 'arm')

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
        # v0.4.46 (Codex review 2026-11-17, item 06): the first read of the physics clock and the schema lookup used to sit
        # between stop.begin() and the try. When that first read raised, the action stayed "queued" with no terminal state,
        # stop.end() was never reached, and every later action and every cancel was refused. Both now run inside the try;
        # ``before`` is None when the clock could not be read, and the step count is then written as 'unknown'.
        self.stop.begin(identifier);before=None
        is_skill=False
        skill_stages=[];skill_arms=set()
        def public_stages(stages):
            return [{'stage':s['stage'],'status':s['status'],'reason':s.get('reason'),
                'action_id':s.get('action_id'),'result':public_feedback(s['receipt']) if s.get('receipt') else None}
                for s in stages]
        # v0.4.21: nothing between stop.begin() and stop.end() may leave the channel taken. Until v0.4.20 the first frame
        # was captured outside the try and the last one in the finally before stop.end(), so a failed capture or save left
        # the action "running" for ever and every later action was refused with "another command is active".
        capture_errors=[]
        def frame(last):
            if not self.capture:return
            try:
                if not last:self.capture.active=identifier
                self.capture.take(True)
            except Exception as exc:
                capture_errors.append({'frame':'last' if last else 'first','error':repr(exc)[:300]})
            finally:
                if last:self.capture.active=None
        try:
            before=self.session.backend.physics_step()
            is_skill=action['schema']==SKILL_SEQUENCE_ACTION_SCHEMA
            state['state']='running';save(self.run/'action-results'/f'{identifier}.json',state)
            frame(False)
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
                    should_stop=lambda:self.stop.stopped or self.stop.wall_exceeded())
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
            # v0.4.22 (Codex review E3): hold first, record second, each on its own. Until v0.4.21 the diagnostic file was
            # written before the hold; when that write failed too, the hold and the measured state were skipped and the
            # drives kept the target from before the fault.
            import traceback as _tb;trace=_tb.format_exc();unsaved=[]
            arms=sorted(skill_arms) if is_skill else list((action.get('arguments') or {}).get('targets',{}))
            try:
                if arms and (before is None or self.session.backend.physics_step()>before):self.hold_measured(arms,gripper=action.get('action')=='set_gripper')
            except Exception as hold_exc:unsaved.append('hold:'+repr(hold_exc)[:200])
            try:save(self.run/'private-action-errors'/f'{identifier}.json',{'exception':repr(exc),'action':action,'traceback':trace,'hold_problems':unsaved})
            except Exception as save_exc:unsaved.append('diagnostic:'+repr(save_exc)[:200])
            state.update(state='failed',terminal=True,error={'code':'action_rejected_or_execution_failed',
                'detail':'Private diagnostic saved; use current measured state and fresh observation.' if not unsaved else
                         'Use current measured state and fresh observation.'})
            if unsaved:state['fault_handling_problems']=len(unsaved)
            try:state.update(executed_physics_steps='unknown' if before is None else self.session.backend.physics_step()-before)
            except Exception:state.update(executed_physics_steps='unknown')
            try:state.update(after=self.session.backend.proprioception()['end_effectors'])
            except Exception:pass
            if is_skill:state['stages']=public_stages(skill_stages)
        finally:
            try:
                frame(True)
                state['wall_seconds']=time.monotonic()-self.started
                if not state.get('terminal'):
                    # only reachable when the error handling above itself failed (for example the storage is gone)
                    state.update(state='failed',terminal=True,error={'code':'action_rejected_or_execution_failed',
                        'detail':'The action could not be recorded; use current measured state and fresh observation.'})
                if capture_errors:
                    state['recording_errors']=len(capture_errors)
                    try:save(self.run/'private-action-errors'/f'{identifier}-capture.json',{'capture_errors':capture_errors})
                    except Exception:pass
                save(self.run/'action-results'/f'{identifier}.json',state)
            finally:
                self.stop.end()
        return deepcopy(state)


class Recorder:
    def __init__(self,run,session,host):
        """host: the coordinator-only backend face (per-step callback, simulator object poses, raw camera frames)."""
        self.run,self.session,self.host=run,session,host;self.active=None;self.started=time.monotonic();self.last=0;self.count=0
        self.private=gzip.open(run/'private-physics.jsonl.gz','wt',compresslevel=1);self.chain='0'*64;self.steps=0;self.errors=[]
        (run/'motion-frames').mkdir()
        host.subscribe_physics(self.on_step)   # T2 step 6: the recorder used to wrap the simulator's step function here

    def on_step(self):
        """After every physics step: one row of the private physics record while an action runs, then a motion frame if due."""
        if self.active:
            row={'step':self.session.backend.physics_step(),'action_id':self.active,'blocks':self.blocks(),
                 'robot':self.session.backend.proprioception(),'previous_sha256':self.chain}
            private_marker.tag(row,'private_physics')
            data=json.dumps(row,sort_keys=True,separators=(',',':'),default=lambda o:o.item() if hasattr(o,'item') else str(o))
            self.chain=hashlib.sha256(data.encode()).hexdigest();self.private.write(data+'\n');self.steps+=1
            self.take()

    def blocks(self):
        return self.host.object_poses()

    def take(self,force=False):
        # v0.4.3: besides the 0.1 s wall interval, an unforced frame needs one native tick (0.04 s) of simulation since the
        # last one. Review videos are 25 fps in simulation time, so denser frames were never shown; on a loaded host every
        # physics step used to capture (271 frames for a 1.6 s move, 535 s of wall time).
        if self.active is None:return
        if not force and (time.monotonic()-self.last<.1 or self.session.backend.physics_step()-getattr(self,'last_clock',-10**9)<10):return
        import io,sys
        import numpy as np
        from PIL import Image,ImageDraw
        from formal_io import ROOT
        if str(ROOT/'work') not in sys.path:sys.path.insert(0,str(ROOT/'work'))
        import isaac_storage
        raw=self.host.camera_frames()
        row={'index':self.count,'action_id':self.active,'simulation_seconds':self.session.backend.backend_seconds(),
             'project_wall_seconds':time.monotonic()-self.started,'paths':{}}
        for camera,source in (('head','cam_head'),('left_wrist','cam_left_wrist'),('right_wrist','cam_right_wrist')):
            rgb=np.asarray(raw['vision'][source]['color']);h,w=rgb.shape[:2]
            im=Image.new('RGB',(w,h+56));im.paste(Image.fromarray(rgb),(0,0))
            ImageDraw.Draw(im).text((8,h+8),f'{camera} | project {row["project_wall_seconds"]:.3f}s | sim {row["simulation_seconds"]:.3f}s',fill='white')
            path = self.run / 'motion-frames' / f'{self.count:05d}-{camera}.webp'
            # Encode lossless WebP in memory and verify byte-exact RGB roundtrip before atomic write.
            buf = io.BytesIO()
            im.save(buf, format='WEBP', lossless=True, method=0)
            payload = buf.getvalue()
            buf.seek(0)
            with Image.open(buf) as decoded:
                rgb_decoded = decoded if decoded.mode == 'RGB' else decoded.convert('RGB')
                if rgb_decoded.size != im.size or rgb_decoded.tobytes() != im.tobytes():
                    raise ValueError(f'Lossless motion RGB verification failed for {path.name}')
            isaac_storage.atomic_write_bytes(path, payload)
            row['paths'][camera]=str(path.relative_to(self.run))
        with (self.run/'motion-timeline.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        self.count+=1;self.last=time.monotonic();self.last_clock=self.session.backend.physics_step()

    def flush(self):
        # Called once per round so a killed run keeps its physics record up to the last finished round.
        self.private.flush()

    def close(self):
        self.private.close()
        save(self.run/'private-recorder-index.json',{'physics_steps_recorded':self.steps,'last_chain_sha256':self.chain,
            'compressed_sha256':sha(self.run/'private-physics.jsonl.gz'),'motion_captures':self.count,
            'sampling':'every active-action 250Hz physics step; no idle sampling',
            'contact_diagnostics': 'private-drive-diagnostics' if (self.run/'private-drive-diagnostics').is_dir() else 'not_collected',
            'contact_scope':'private recorder scope and time coverage are recorded in contact-coverage.json when collected'})
