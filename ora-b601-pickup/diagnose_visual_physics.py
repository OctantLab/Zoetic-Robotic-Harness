"""Host-only fresh diagnostic: compare live PhysX, Fabric and USD transforms.

No model calls, no benchmark scoring. Archived robot joint targets are replayed
only as a host engineering probe, never published to any policy workspace.
Original run evidence and production modules are not modified.
"""
import gzip
import json
import os
from pathlib import Path
import sys
import traceback
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'ORA'))
from session import B601Session


def save(path, value):
    path.write_text(json.dumps(value, indent=2, default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v)) + '\n')


def main():
    old = HERE / 'grasp-qualification-bench-2af4e371'
    out = HERE / ('visual-physics-diagnostic-' + uuid.uuid4().hex[:8])
    out.mkdir()
    (HERE / 'latest-visual-physics-diagnostic.txt').write_text(str(out))
    cfg = json.loads((old / 'config.json').read_text())
    cfg.update(output_root=str(out), runtime_directory=str(out / 'runtime'), headless=True)
    (out / 'runtime').mkdir()
    (out / 'runtime/graphics-compat').symlink_to(ROOT / 'ora-runtime/robodojo-runtime/graphics-compat', target_is_directory=True)
    save(out / 'config.json', cfg)
    save(out / 'protocol.json', dict(host_only=True, llm_called=False, gravity_unchanged=True,
        purpose='compare physical link pose and actual Fabric/visual hierarchy',
        replay='old robot joint targets only; fresh simulation, not old-run exact state reconstruction'))
    session = None
    code = 1
    try:
        import numpy as np
        import torch
        from scipy.spatial.transform import Rotation
        session = B601Session(cfg, out)
        session.start()
        import omni.usd
        import usdrt
        from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
        stage = omni.usd.get_context().get_stage()
        env = session.environment
        camera = env.camera_manager.cameras[0][0]
        hierarchy = camera._prim_view._get_fabric_hierarchy()
        def array(v):
            return v.detach().cpu().numpy() if hasattr(v, 'detach') else np.asarray(v)
        def matrix(v):
            m = np.eye(4); m[:3, 3] = v[:3]
            m[:3, :3] = Rotation.from_quat(v[3:]).as_matrix()
            return m
        def fabric(path):
            return np.asarray(hierarchy.get_world_xform(usdrt.Sdf.Path(str(path))), dtype=float).T
        def delta(a, b):
            return dict(position_m=float(np.linalg.norm(a[:3,3]-b[:3,3])),
                rotation_rad=float(Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).magnitude()))
        def snapshot(label):
            for _ in range(4): env.render()
            hierarchy.update_world_xforms()
            cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            rows=[]
            for arm, robot in session.robots.items():
                art = env.robot_manager.robot_key[env.robot_manager.robot_list.index(robot)]
                paths=art.root_physx_view.link_paths[0]
                poses=array(art.root_physx_view.get_link_transforms())[0]
                for path, p in zip(paths, poses):
                    prim=stage.GetPrimAtPath(path)
                    phys=matrix(p); fab=fabric(path)
                    usd=np.asarray(cache.GetLocalToWorldTransform(prim)).T
                    row=dict(arm=arm,path=path,physx=phys.tolist(),fabric=fab.tolist(),usd=usd.tolist(),
                        reset_stack=UsdGeom.Xformable(prim).GetResetXformStack(),
                        fabric_vs_physx=delta(phys,fab),usd_vs_physx=delta(phys,usd),children=[])
                    for child in prim.GetChildren():
                        if child.HasAPI(UsdPhysics.RigidBodyAPI) or not child.IsA(UsdGeom.Xformable): continue
                        local=np.asarray(UsdGeom.Xformable(child).GetLocalTransformation()).T
                        cfab=fabric(child.GetPath())
                        row['children'].append(dict(path=str(child.GetPath()),instance=child.IsInstance(),
                            fabric=cfab.tolist(),local_usd=local.tolist(),
                            fabric_vs_physical_parent=delta(phys@local,cfab)))
                    rows.append(row)
            vials=[]
            for body in env.production_vials:
                pos, q=map(array, body.get_world_pose())
                phys=matrix(np.r_[pos,q[[1,2,3,0]]])
                fab=fabric(body.prim_path)
                prim=stage.GetPrimAtPath(body.prim_path)
                vials.append(dict(path=body.prim_path,physx=phys.tolist(),fabric=fab.tolist(),
                    fabric_vs_physx=delta(phys,fab),kinematic=UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get(),
                    gravity_disabled=PhysxSchema.PhysxRigidBodyAPI(prim).GetDisableGravityAttr().Get()))
            result=dict(label=label,step=session._clock(),robots=rows,vials=vials)
            save(out/(label+'.json'),result)
            obs,_=session.observe(out/label)
            print('SNAPSHOT',label,[(r['arm'],r['path'].split('/')[-1],r['fabric_vs_physx']) for r in rows],flush=True)
        drain_mode = '--drain' in sys.argv
        bbox = None
        if drain_mode:
            import omni.replicator.core as rep
            from pxr import Semantics
            for robot in session.robots.values():
                art0=env.robot_manager.robot_key[env.robot_manager.robot_list.index(robot)]
                for path in art0.root_physx_view.link_paths[0]:
                    prim=stage.GetPrimAtPath(path)
                    sem=Semantics.SemanticsAPI.Apply(prim,'visualDiagnostic')
                    sem.CreateSemanticTypeAttr().Set('class')
                    sem.CreateSemanticDataAttr().Set(path.split('/')[-1])
            bbox=rep.AnnotatorRegistry.get_annotator('bounding_box_3d')
            bbox.attach([env.capture_manager.tiled_cameras[0]._render_product_path])
        snapshot('initial')
        # No manipulation of objects, rendering, materials or joint constraints.
        # Drive through the same robot-only targets at their archived durations.
        records=[]
        with gzip.open(old/'private-drive-diagnostics/physics.jsonl.gz','rt') as stream:
            for line in stream:
                d=json.loads(line)
                if d.get('kind')=='physics': records.append(d)
        art=env.robot_manager.robot_key[env.robot_manager.robot_list.index(session.robots['right'])]
        for d in records:
            target=torch.tensor([d['arms']['right']['target']], device=art.device)
            art.set_joint_position_target(target)
            env.sim_step(render=False)
            if d['physics_step'] in (1564,1614,1704) and not drain_mode:
                snapshot('archived-step-'+str(d['physics_step']))
            if d['physics_step']==1729 and drain_mode:
                from PIL import Image
                rtstage=camera._prim_view._usdrt_stage
                before=array(art.root_physx_view.get_link_transforms()).copy()
                step=session._clock()
                for index in range(1,65):
                    env.render()
                    if index not in (1,2,4,8,16,32,64):continue
                    for cname,view in zip(('head','left_wrist','right_wrist'),env.capture_manager.tiled_cameras):
                        buf,_=view.get_data('rgba')
                        Image.fromarray(buf[0,:,:,:3]).save(out/f'drain-{index:02d}-{cname}.png')
                    data=bbox.get_data()
                    save(out/f'drain-{index:02d}-bbox.json',dict(info=data.get('info'),
                        fields=data['data'].dtype.names,data=data['data'].tolist()))
                    attrs={}
                    for path in art.root_physx_view.link_paths[0]:
                        rp=rtstage.GetPrimAtPath(path)
                        attrs[path]={str(a.GetName()):a.Get() for a in rp.GetAttributes()
                            if any(k in str(a.GetName()) for k in ('xform','world','local','World','Local'))}
                    save(out/f'drain-{index:02d}-transforms.json',dict(physics_step=step,attributes=attrs,
                        body_names=art.body_names,physx_poses=before,
                        physical_pose_max_change=float(np.max(np.abs(array(art.root_physx_view.get_link_transforms())-before)))))
                    assert step==session._clock()
                break
            elif d['physics_step']==1729:
                snapshot('archived-step-'+str(d['physics_step']))
        snapshot('end')
        asset=Usd.Stage.Open(str(HERE/'scene-assets/production-vial.usdc'))
        asset.Export(str(out/'private-vial-asset.usda'))
        save(out/'complete.json',dict(status='complete',fresh_diagnostic=True,original_run_unchanged=True))
        code=0
    except BaseException:
        (out/'error.txt').write_text(traceback.format_exc());traceback.print_exc()
    finally:
        if session and getattr(session,'drive_diagnostics',None):session.drive_diagnostics.close()
        if session and getattr(session,'_execution_recorder',None):session._execution_recorder.close()
        if session and getattr(session,'environment',None) and getattr(session.environment,'_vial_trace',None):session.environment._vial_trace.close()
        print('DIAGNOSTIC',out,code,flush=True)
        sys.stdout.flush();sys.stderr.flush();os._exit(code)


if __name__=='__main__':main()
