"""Host-only scene extension: two exact production-cell vials on the ORA table.

All placement geometry/seed/verification stays outside the restricted policy.
Original table clutter, robots, cameras and scissors evaluator are retained.
"""
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ASSET = Path(__file__).parent/'scene-assets/production-vial-v3.usdc'


def warm_up_rendering(environment, output_root):
    """Resolve newly visible transparent meshes before the first observation."""
    import time
    start=time.monotonic()
    before=int(environment.sim.sim.current_time_step_index)
    for _ in range(512):
        environment.render()
    after=int(environment.sim.sim.current_time_step_index)
    record={'render_frames':512,'physics_step_before':before,'physics_step_after':after,
            'physics_advanced':before!=after,'elapsed_seconds':time.monotonic()-start,
            'purpose':'initial scene RGB convergence; no object/robot pose editing'}
    Path(output_root).mkdir(parents=True,exist_ok=True)
    (Path(output_root)/'scene-render-warmup.json').write_text(json.dumps(record,indent=2))
    assert before==after,'Render warmup advanced physics'


def array(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def live_aabb(body, cache, stage):
    """Conservative geometry bound transformed by live rigid-body pose."""
    from pxr import UsdGeom
    prim = stage.GetPrimAtPath(body.prim_path)
    box = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
    corners = np.asarray(list(itertools.product(*zip(box.GetMin(), box.GetMax()))))
    position, quaternion = map(array, body.get_world_pose())
    scale = array(body.get_local_scale())
    rotation = Rotation.from_quat([*quaternion[1:], quaternion[0]]).as_matrix()
    points = (corners*scale)@rotation.T + position
    return np.array([points.min(axis=0), points.max(axis=0)])


def sample_positions(seed, table_bounds, obstacles):
    rng = np.random.default_rng(int(seed))
    low = np.maximum(table_bounds[0,:2]+.10, [-.48,-.30])
    high = np.minimum(table_bounds[1,:2]-.10, [.48,.27])
    if np.any(high<=low):
        raise RuntimeError('No usable table area for two production vials')
    points=[]
    for side in (-1,1):
        lo,hi=low.copy(),high.copy()
        if side<0: hi[0]=min(hi[0],-.07)
        else: lo[0]=max(lo[0],.07)
        for _ in range(10000):
            xy=rng.uniform(lo,hi)
            # Radius 18mm plus 35mm conservative visual-clutter clearance.
            if any(np.all(xy>=box[0,:2]-.053) and np.all(xy<=box[1,:2]+.053) for box in obstacles):
                continue
            if any(np.linalg.norm(xy-p[:2])<.25 for p in points):
                continue
            points.append(np.r_[xy,table_bounds[1,2]+.003])
            break
        else:
            raise RuntimeError('No separated unoccupied placements found')
    return points


def extend_task(base, *, seed, output_root):
    from pxr import UsdGeom, Gf, Usd, UsdPhysics
    import omni.usd
    class WithProductionVials(base):
        def _post_setup_scene(self, sim):
            super()._post_setup_scene(sim)
            stage=omni.usd.get_context().get_stage()
            self._production_vial_paths=[]
            for i in range(2):
                path=f'/World/envs/env_0/ProductionVials/Vial_{i+1}'
                prim=UsdGeom.Xform.Define(stage,path).GetPrim()
                prim.GetReferences().AddReference(str(ASSET.resolve()),'/Vial')
                # Spawn before PhysX initialization, parked away from the reset
                # machinery; actual positions are assigned after native reset.
                prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(5+i,5,2))
                xf=UsdGeom.Xformable(prim)
                xf.AddOrientOp().Set(Gf.Quatf(1,0,0,0))
                xf.AddScaleOp().Set(Gf.Vec3f(1,1,1))
                assert prim.HasAPI(UsdPhysics.RigidBodyAPI)
                self._production_vial_paths.append(path)

        def reset(self, seed=None, options=None):
            result=super().reset(seed=seed,options=options)
            from isaacsim.core.prims import SingleRigidPrim
            import torch
            stage=omni.usd.get_context().get_stage()
            cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'])
            table=live_aabb(self.scene_manager._tables[0],cache,stage)
            obstacles=[live_aabb(obj,cache,stage) for obj in self.scene_manager._rigid_and_dynamic_objects[0].values()]
            points=sample_positions(placement_seed,table,obstacles)
            self.production_vials=[]
            records=[]
            for i,(path,point) in enumerate(zip(self._production_vial_paths,points)):
                # Author the reset pose as well as setting the physical pose,
                # following the native table/object reset's USD synchronization.
                stage.GetPrimAtPath(path).GetAttribute('xformOp:translate').Set(Gf.Vec3d(*point))
                body=SingleRigidPrim(prim_path=path,name=f'production_vial_{i+1}',reset_xform_properties=False)
                body.initialize()
                body.set_world_pose(position=point,orientation=np.array([1.,0.,0.,0.]))
                # GPU PhysX requires the combined setter with the active torch
                # backend; individual angular setters are unsupported here.
                body._rigid_prim_view.set_velocities(torch.zeros((1,6),device=body._device))
                self.production_vials.append(body)
                records.append({'path':path,'spawn_position_m':point.tolist()})
            samples=[]
            for step in range(500):
                self.sim_step(render=step>=400)
                if step in (249,499):
                    samples.append([{'position':array(b.get_world_pose()[0]).tolist(),
                                     'orientation_wxyz':array(b.get_world_pose()[1]).tolist(),
                                     'velocity':array(b.get_linear_velocity()).tolist()} for b in self.production_vials])
            checks=[]
            for i,record in enumerate(records):
                first,last=samples[0][i],samples[-1][i]
                pos=np.asarray(last['position']);q=last['orientation_wxyz']
                up=Rotation.from_quat([*q[1:],q[0]]).as_matrix()[:,2]
                check={'upright_degrees':float(np.degrees(np.arccos(np.clip(up[2],-1,1)))),
                       'base_minus_table_m':float(pos[2]-table[1,2]),
                       'last_second_drift_m':float(np.linalg.norm(pos-np.asarray(first['position']))),
                       'speed_m_s':float(np.linalg.norm(last['velocity']))}
                check['passed']=check['upright_degrees']<3 and abs(check['base_minus_table_m'])<.004 and check['last_second_drift_m']<.002 and check['speed_m_s']<.005
                checks.append(check);record['settled']=last;record['check']=check
            output=Path(output_root);output.mkdir(parents=True,exist_ok=True)
            (output/'private-vial-placement.json').write_text(json.dumps({'seed':placement_seed,'table_bounds':table.tolist(),
                'existing_object_aabbs':[b.tolist() for b in obstacles],'vials':records,
                'settle_simulation_seconds':2.,'passed':all(c['passed'] for c in checks),
                'scope':'AABB spawn clearance plus live settling; not a complete penetration certification'},indent=2))
            if not all(c['passed'] for c in checks):
                raise RuntimeError('Production vial placement failed live settling validation')
            return result
    placement_seed=int(seed)
    return WithProductionVials
