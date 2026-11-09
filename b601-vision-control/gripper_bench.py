"""Host-only B601 independent sensor bench; no production scene or seed reads.

The test coupon is independent instrumentation. Its geometry, trajectories,
contact identities and poses stay private. Only bounded sensor summaries export.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
HERE=Path(__file__).resolve().parent
ASSET=HERE.parent/'b601-rs-20261022/isaac-upstream/usd/RS-rebot-dev-arm/RS-rebot-dev-arm.usda'
DT=1/120
SCENARIOS=('empty','single_contact','bilateral_contact','light_touch','lift','slip')

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2))

def run_case(app,output,scenario,repeat,limit):
    import omni.usd
    import omni.physics.tensors as tensors
    from omni.physx import get_physx_simulation_interface
    from pxr import UsdGeom,UsdPhysics,Gf,Sdf,PhysxSchema,PhysicsSchemaTools
    from isaacsim.core.api import World
    from isaacsim.core.api.robots import Robot
    from isaacsim.core.api.objects import FixedCuboid,DynamicCuboid
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.utils.types import ArticulationAction
    from scipy.optimize import least_squares
    from geometry import robot_pose
    from robot_queue import RobotCommandQueue,NAMES
    World.clear_instance();omni.usd.get_context().new_stage()
    world=World(stage_units_in_meters=1.,physics_dt=DT,rendering_dt=DT)
    stage=omni.usd.get_context().get_stage();root='/World/Robot'
    stage.DefinePrim(root,'Xform').GetReferences().AddReference(str(ASSET))
    end=root+'/Geometry/base_link/link1/link2/link3/link4/link5/link6/gripper_end'
    fingers=[end+'/gripper_'+side for side in ('left','right')]
    group=UsdPhysics.CollisionGroup.Define(stage,'/World/FingerSelfFilter')
    for side,path in zip(('left','right'),fingers):
        group.GetCollidersCollectionAPI().GetIncludesRel().AddTarget(Sdf.Path(path+'/gripper_'+side))
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path)).CreateThresholdAttr(0.)
    group.CreateFilteredGroupsRel().AddTarget(group.GetPath())
    robot=world.scene.add(Robot(prim_path=root,name='bench_robot'))
    material=PhysicsMaterial('/World/BenchMaterial',static_friction=.8,dynamic_friction=.6,restitution=0.)
    static=world.scene.add(FixedCuboid('/World/StaticCoupon',name='static_coupon',position=np.array([10.,0.,0.]),scale=np.array([.018,.024,.02]),physics_material=material))
    cube=world.scene.add(DynamicCuboid('/World/LoadCoupon',name='load_coupon',position=np.array([10.,0.,1.]),scale=np.array([.018,.024,.02]),mass=.05,physics_material=material))
    support=world.scene.add(FixedCuboid('/World/Support',name='support',position=np.array([10.,0.,0.]),scale=np.array([.008,.008,.01]),physics_material=material))
    world.reset();idx=[list(robot.dof_names).index(n) for n in NAMES]
    q=np.array([0,-1.3,-1.2,0,0,0,.04,.04]);full=np.zeros(robot.num_dof);full[idx]=q
    robot.set_joint_positions(full);robot.set_joint_velocities(np.zeros_like(full))
    for _ in range(120):
        robot.apply_action(ArticulationAction(joint_positions=full));world.step(render=False)
    sim=tensors.create_simulation_view('numpy');sim.set_subspace_roots('/')
    tool=sim.create_rigid_body_view(end);assert tool.count==1
    # Test fixture location uses robot-only tooling geometry, never a scene asset.
    xf=UsdGeom.XformCache();matrix=xf.GetLocalToWorldTransform(stage.GetPrimAtPath(end))
    center=np.array(matrix.Transform(Gf.Vec3d(-.009,0.,.002)))
    center[1]+=(-.017 if scenario=='single_contact' else (repeat-1)*.001)
    dynamic=scenario in ('lift','slip')
    if scenario!='empty':
        if dynamic:
            cube.set_world_pose(position=center);cube.set_linear_velocity(np.zeros(3));cube.set_angular_velocity(np.zeros(3))
            support.set_world_pose(position=center-np.array([0,0,.015]))
        else:static.set_world_pose(position=center)
    design=json.loads((HERE/'robot.json').read_text())
    queue=RobotCommandQueue(robot,output/'queue',robot_model=design);rows=[];contacts=[];phase='settle';step=0
    def contact(headers,data):
        for h in headers:
            paths=[str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.actor0,h.actor1)]
            if not any('Coupon' in p for p in paths):continue
            for side,fp in enumerate(fingers):
                if fp not in paths:continue
                for c in data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]:
                    contacts.append((side,float(np.linalg.norm(c.impulse)/DT),float(c.separation)))
    subscription=get_physx_simulation_interface().subscribe_contact_report_events(contact)
    def sample(n,arm=None,opening=None,force=None):
        nonlocal step
        if force is not None:queue._limit_gripper_force(force)
        initial=robot.get_joint_positions()[idx].copy()
        target=initial.copy();target[:6]=queue.last_target[:6]
        if arm is not None:target[:6]=arm
        if opening is not None:target[-2:]=opening/2
        for i in range(n):
            s=min(1.,(i+1)/max(1,n*.6));s=s*s*(3-2*s)
            queue._apply(initial+s*(target-initial));contacts.clear();world.step(render=False);step+=1
            efforts=np.asarray(robot.get_measured_joint_efforts())[idx]
            measured=np.asarray(robot.get_joint_positions())[idx];vel=np.asarray(robot.get_joint_velocities())[idx]
            cf=[sum(c[1] for c in contacts if c[0]==side) for side in (0,1)]
            rows.append({'step':step,'sim_s':step*DT,'phase':phase,'q':measured.tolist(),'velocity':vel.tolist(),
                'measured_effort':efforts.tolist(),'drive_target':queue.last_target.tolist(),'drive_limit_n':force if force is not None else limit,
                'private_contact_force_n':cf,'private_min_separation_m':min([c[2] for c in contacts],default=0.),
                'private_tool_transform':tool.get_transforms()[0].tolist(),'private_coupon_position':cube.get_world_pose()[0].tolist() if dynamic else None})
    sample(60,arm=q[:6],opening=.08,force=limit)
    phase='close';sample(240,opening=.028 if scenario=='light_touch' else 0.,force=limit)
    phase='hold';sample(120,opening=.028 if scenario=='light_touch' else 0.,force=limit)
    if dynamic:
        arm=np.asarray(robot.get_joint_positions())[idx][:6];design=json.loads((HERE/'robot.json').read_text());T=robot_pose(design,np.r_[arm,[0.,0.]])
        def loss(v):
            t=robot_pose(design,np.r_[v,[0.,0.]]);return np.r_[t[:3,3]-T[:3,3]-[0,0,.03],.1*(t[:3,:3]-T[:3,:3]).ravel()]
        sol=least_squares(loss,arm,bounds=(arm-.35,arm+.35));assert np.linalg.norm(loss(sol.x)[:3])<.002
        phase='lift';sample(240,arm=sol.x,opening=0.,force=limit)
        phase='loaded_hold';sample(120,opening=0.,force=limit)
        if scenario=='slip':
            # Deliberately reduce drive capacity, without changing mass/friction.
            phase='force_reduction';sample(240,opening=0.,force=.1)
    # Real-physics regression: unilateral/partial close then six-axis command.
    from queue_client import QueueActuator
    client=QueueActuator(output/'queue');lease=client.begin(120)
    command=client.command('gripper',{'opening_m':0.,'duration_s':2.,'mode':'close','effort_limit_n':limit},lease,wait=False)
    for _ in range(420):queue.tick(DT);world.step(render=False)
    close=client.status(command['request_id']);before=queue.measured().copy()
    command=client.command('move_joints',{'positions':before[:6].tolist(),'duration_s':.5},lease,wait=False)
    for _ in range(240):queue.tick(DT);world.step(render=False)
    move=client.status(command['request_id'])
    regression={'close':close,'move':move,'before_fingers':before[-2:].tolist(),'retained_target':queue.grip_target.tolist(),
                'no_implicit_open':bool(np.all(queue.grip_target<=before[-2:]+.002))}
    data=output/'private-samples.jsonl';data.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows))
    dump(output/'private-regression.json',regression)
    subscription=None;world.stop()
    return {'scenario':scenario,'repeat':repeat,'limit_n':limit,'rows':rows,'regression':regression}

def main(args):
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    import shutil
    (out/'source').mkdir()
    for name in ('gripper_bench.py','gripper_profile.py','robot_queue.py','robot_feedback.py','geometry.py','robot.json'):
        shutil.copyfile(HERE/name,out/'source'/name)
    from isaac_adapter import ROOT,RUNTIME
    sys.path.insert(0,str(ROOT/'ORA'))
    from ora.environment.backends.robodojo.graphics_compat import activate
    activate(RUNTIME)
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'multi_gpu':False,'fast_shutdown':True,'extra_args':[
        '--portable-root',str(out/'kit'),'--/app/uploadDumpsOnStartup=false','--/crashreporter/skipOldDumpUpload=true','--/crashreporter/url=']})
    results=[]
    try:
        for scenario in args.scenarios.split(','):
            if scenario not in SCENARIOS:raise ValueError('Unknown scenario')
            for repeat in range(args.repeats):
                target=out/f'{scenario}-{repeat}';target.mkdir()
                r=run_case(app,target,scenario,repeat,[2.,5.,8.][repeat%3]);results.append(r)
                tail=[x for x in r['rows'] if x['phase']=='hold'][-60:]
                print(json.dumps({'scenario':scenario,'repeat':repeat,'contacts_mean':np.mean([x['private_contact_force_n'] for x in tail],axis=0).tolist(),
                  'effort_mean':np.mean([x['measured_effort'][-2:] for x in tail],axis=0).tolist(),'regression':r['regression']['no_implicit_open']}),flush=True)
        from gripper_profile import build_profile
        profile,validation=build_profile(results,{'robot_urdf_sha256':json.loads((HERE/'robot.json').read_text())['source_sha256'],
            'queue_sha256':digest(HERE/'robot_queue.py'),'bench_sha256':digest(__file__),
            'robot_asset_sha256':digest(ASSET),'physics_dt_s':DT})
        dump(out/'gripper_sensor_profile.json',profile);dump(out/'validation.json',validation)
        print('BENCH_COMPLETE',str(out),flush=True)
    except BaseException:
        import traceback
        (out/'failure.txt').write_text(traceback.format_exc())
        traceback.print_exc()
        raise
    finally:app.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--scenarios',default=','.join(SCENARIOS));a=p.parse_args()
    if not 1<=a.repeats<=10:p.error('repeats must be 1..10')
    main(a)
