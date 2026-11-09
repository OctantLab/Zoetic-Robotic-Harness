"""Private PhysX flight recorder. NEVER mount/import this module in model workers.

Instrumentation enables contact reporting before physics initialization. Runtime
callbacks only read solver state. A separate process writes compressed records;
there is no model-facing query, reward, stop, or feedback channel.
"""
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import time


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2))

def _writer(root,inbox):
    import ctypes,signal
    ctypes.CDLL(None).prctl(1,signal.SIGTERM)
    root=Path(root);count=0;previous='0'*64;expected=None
    with gzip.open(root/'states-and-contacts.jsonl.gz','wt',encoding='utf8',compresslevel=3) as output:
        while True:
            event=inbox.get()
            if event.get('kind')=='end':expected=event;break
            payload=json.dumps(event,allow_nan=False,separators=(',',':'))
            digest=hashlib.sha256((previous+payload).encode()).hexdigest()
            output.write(json.dumps({'previous':previous,'sha256':digest,'payload':event},separators=(',',':'))+'\n')
            previous=digest;count+=1
    dump(root/'recording-result.json',{'events':count,'final_sha256':previous,'end':expected,
        'complete':expected is not None and expected['enqueued']==count and expected['dropped']==0})


class PrivateTruthRecorder:
    def __init__(self,stage,world,robot,output):
        from pxr import UsdPhysics,PhysxSchema,UsdGeom
        self.root=Path(output);self.root.mkdir(parents=True,exist_ok=False,mode=0o700)
        self.stage=stage;self.world=world;self.robot=robot;self.command_queue=None
        self.observation_id=None;self.step=0;self.sim_time=0.;self.enqueued=0;self.dropped=0
        self.contact_batches=[];self.errors=[];self.view=None
        self.subscriptions=[];self.closed=False
        ctx=mp.get_context('spawn');self.inbox=ctx.Queue(maxsize=2048)
        self.process=ctx.Process(target=_writer,args=(str(self.root),self.inbox),name='private-physx-recorder')
        self.process.start()
        bodies=[];colliders=[]
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                bodies.append(str(prim.GetPath()))
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                colliders.append({'path':str(prim.GetPath()),'type':prim.GetTypeName(),
                    'attributes':{a.GetName():str(a.Get()) for a in prim.GetAttributes() if any(x in a.GetName().lower() for x in ('physics','collision','points','facevertex','extent','radius','height','size','scale'))},
                    'relationships':{r.GetName():[str(p) for p in r.GetTargets()] for r in prim.GetRelationships()}})
        # Flattened authoring geometry is a snapshot, NOT runtime body transforms
        # or a claim that PhysX cooked meshes equal the visual meshes.
        self.body_paths=bodies
        stage.Flatten().Export(str(self.root/'initial-scene.usdc'))
        dump(self.root/'scene-manifest.json',{'schema_version':1,'sample_hz':120,
            'rigid_body_paths':bodies,'colliders':colliders,'units_m_per_stage':UsdGeom.GetStageMetersPerUnit(stage),
            'instrumentation':'contact reporting threshold zero; no mass/friction/shape edits',
            'runtime_state_source':'omni.physics.tensors live solver buffers',
            'quaternion_order':'xyzw','velocities':'world linear xyz, angular xyz; SI when stage is metres',
            'contact_force':'impulse divided by physics dt; average solver force, not continuous force sensor',
            'cooked_collision_mesh_export':'not_available; actual contact manifold is recorded',
            'visual_mesh_intersections':'not_evaluated',
            'coverage_limitations':['contacts require reporting-enabled bodies','no contacts cannot prove absence of tunnelling','snapshot does not replace live solver data'],
            'writer_pid':self.process.pid,'private_only':True})

    def attach(self):
        import omni.physics.tensors as tensors
        from omni.physx import get_physx_interface,get_physx_simulation_interface
        self.sim_view=tensors.create_simulation_view('numpy')
        self.sim_view.set_subspace_roots('/')
        self.view=self.sim_view.create_rigid_body_view(self.body_paths)
        if not self.view or not self.view.count:raise RuntimeError('No live rigid-body state available')
        dump(self.root/'body-index.json',{'paths':list(self.view.prim_paths)})
        self.subscriptions.append(get_physx_simulation_interface().subscribe_contact_report_events(self._contacts))
        self.subscriptions.append(get_physx_interface().subscribe_physics_on_step_events(self._after_step,False,1000))

    def _contacts(self,headers,data):
        from pxr import PhysicsSchemaTools
        def path(v):return str(PhysicsSchemaTools.intToSdfPath(v))
        try:
            for h in headers:
                contacts=[]
                for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    c=data[i]
                    separation=float(c.separation) if hasattr(c,'separation') else None
                    contacts.append({'position':list(c.position),'normal':list(c.normal),'impulse':list(c.impulse),
                        'separation_m':separation if separation is not None and math.isfinite(separation) else None,
                        'face_index0':getattr(c,'face_index0',None),'face_index1':getattr(c,'face_index1',None)})
                self.contact_batches.append({'event_type':str(h.type),'actor0':path(h.actor0),'actor1':path(h.actor1),
                    'collider0':path(h.collider0),'collider1':path(h.collider1),'contacts':contacts})
        except Exception as exc:self.errors.append({'step':self.step,'callback':'contact','error':type(exc).__name__})

    def _send(self,value):
        try:self.inbox.put_nowait(value);self.enqueued+=1
        except queue.Full:self.dropped+=1

    def _after_step(self,dt):
        self.step+=1;self.sim_time+=float(dt)
        try:
            q=self.command_queue
            try:measured_efforts=self.robot.get_measured_joint_efforts().tolist()
            except (AttributeError,TypeError):measured_efforts=None
            event={'kind':'physics_step','step':self.step,'simulation_s':self.sim_time,'physics_dt_s':float(dt),
                'monotonic_ns':time.monotonic_ns(),'wall_time_ns':time.time_ns(),
                'action_id':q.active['request_id'] if q and q.active else None,
                'last_action_id':q.last_action_id if q else None,'last_observation_id':self.observation_id,
                'transforms':self.view.get_transforms().tolist(),'velocities':self.view.get_velocities().tolist(),
                'joints':self.robot.get_joint_positions().tolist(),'joint_velocities':self.robot.get_joint_velocities().tolist(),
                'measured_joint_efforts':measured_efforts,
                'drive_target':q.last_target.tolist() if q else None,
                'gripper_state':q.grip_status if q else None,'contacts':self.contact_batches}
            self.contact_batches=[];self._send(event)
        except Exception as exc:
            self.errors.append({'step':self.step,'callback':'state','error':type(exc).__name__})

    def observation(self,oid):
        self.observation_id=oid
        self._send({'kind':'observation_link','observation_id':oid,'physics_step':self.step,
                    'simulation_s':self.sim_time,'monotonic_ns':time.monotonic_ns()})

    def close(self):
        if self.closed:return
        self.closed=True;self.subscriptions.clear()
        self.inbox.put({'kind':'end','enqueued':self.enqueued,'dropped':self.dropped,'steps':self.step},timeout=10)
        self.process.join(timeout=20)
        if self.process.is_alive():self.process.terminate();self.process.join(timeout=5)
        dump(self.root/'collector-result.json',{'steps':self.step,'enqueued':self.enqueued,'dropped':self.dropped,
             'errors':self.errors,'writer_exitcode':self.process.exitcode,'complete':not self.errors and not self.dropped and self.process.exitcode==0})
        self.inbox.close()
        self.inbox.join_thread()
        self.process.close()
        # Release multiprocessing semaphores before Kit's fast process exit.
        del self.inbox


def analyze(root,tolerance_m=.001):
    """Offline only; never called to supply controller feedback."""
    if not math.isfinite(tolerance_m) or tolerance_m<=0:raise ValueError('Positive finite tolerance required')
    root=Path(root);previous='0'*64;counts=0;first=None;last=None;pairs={};missing=0
    observations=[]
    with gzip.open(root/'states-and-contacts.jsonl.gz','rt') as src:
        for line in src:
            record=json.loads(line);event=record['payload']
            payload=json.dumps(event,allow_nan=False,separators=(',',':'))
            digest=hashlib.sha256((previous+payload).encode()).hexdigest()
            if record['previous']!=previous or record['sha256']!=digest:raise ValueError('Private record hash chain mismatch')
            previous=digest;counts+=1
            if event['kind']=='observation_link':observations.append(event);continue
            if event['kind']!='physics_step':continue
            if first is None:first=event
            last=event
            for header in event['contacts']:
                for c in header['contacts']:
                    sep=c['separation_m']
                    if sep is None:missing+=1;continue
                    if sep>=-tolerance_m:continue
                    key=tuple(sorted((header['collider0'],header['collider1'])))
                    p=pairs.setdefault(key,{'colliders':list(key),'max_penetration_m':0.,'steps':set(),'first_sim_s':event['simulation_s'],
                        'last_sim_s':event['simulation_s'],'episodes':[],'evidence':[]})
                    depth=-sep;p['max_penetration_m']=max(p['max_penetration_m'],depth)
                    if event['step'] not in p['steps']:
                        if not p['episodes'] or event['step']>p['episodes'][-1]['last_step']+1:
                            p['episodes'].append({'first_step':event['step'],'last_step':event['step'],'first_sim_s':event['simulation_s'],'last_sim_s':event['simulation_s'],'sampled_duration_s':event['physics_dt_s']})
                        else:
                            e=p['episodes'][-1];e['last_step']=event['step'];e['last_sim_s']=event['simulation_s'];e['sampled_duration_s']+=event['physics_dt_s']
                    p['steps'].add(event['step']);p['last_sim_s']=event['simulation_s']
                    if len(p['evidence'])<8:p['evidence'].append({'step':event['step'],'action_id':event['action_id'],
                        'prior_observation_id':event['last_observation_id'],'separation_m':sep,'position':c['position'],
                        'normal':c['normal'],'impulse':c['impulse'],
                        'average_force_n':[x/event['physics_dt_s'] for x in c['impulse']]})
    for p in pairs.values():p['penetrating_step_count']=len(p.pop('steps'))
    paths=json.loads((root/'body-index.json').read_text())['paths']
    final={path:{'transform_xyzw':last['transforms'][i],'velocity':last['velocities'][i]} for i,path in enumerate(paths)} if last else {}
    recording=json.loads((root/'recording-result.json').read_text())
    collector=json.loads((root/'collector-result.json').read_text())
    valid_chain=previous==recording['final_sha256'] and counts==recording['events']
    result={'private_only':True,'hash_chain_valid':valid_chain,
        'complete':valid_chain and recording['complete'] and collector['complete'],'recorded_steps':collector['steps'],
        'tolerance_m':tolerance_m,'criterion':'PhysX reported contact separation < -tolerance; not AABB overlap',
        'physical_penetration_pairs':list(pairs.values()),'missing_separation_samples':missing,
        'visual_intersection_status':'not_evaluated','initial_state':first,'final_body_states':final,
        'observation_links':observations,
        'limitations':['No-contact or missing-data intervals are not certified penetration-free.',
                       'Small solver penetration is reported separately by threshold, not labelled gross mesh failure.',
                       'Cooked collider and visual surface intersections require separate geometry analysis.']}
    dump(root/'offline-report.json',result)
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--tolerance-m',type=float,default=.001)
    a=p.parse_args();r=analyze(a.directory,a.tolerance_m)
    print(json.dumps({k:r[k] for k in ('complete','hash_chain_valid','recorded_steps','physical_penetration_pairs')},ensure_ascii=False))
