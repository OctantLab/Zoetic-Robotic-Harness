"""Dedicated calibration test pieces (harness v0.3): gauge blocks for the gripper/contact bench.

Each gauge is one rigid body: a low base plate with an upright fin of known width.
The gripper pinches the fin, so the fin width is the known jaw gap. Gauges are spawned
once before PhysX starts, parked along the far table edge, and teleported under the
gripper for a trial. They are host-side instrumentation: nothing about them is given
to a policy; only the resulting statistics go into the robot profile.
"""
import math
import numpy as np

BASE_H = .010; FIN_H = .050; FIN_L = .040; BASE_L = .054
PARK = (5.0, 5.0, 2.0)   # static parking shelf, far outside the workspace and camera views
ROOT_PATH = '/World/envs/env_0/CalibrationGauges'


def gauge_set():
    g = [{'id': f'w{int(w*1000):02d}', 'width_m': w, 'mass_kg': .040, 'friction': .8} for w in (.002, .003, .005, .010, .020, .040, .060, .075)]
    g += [{'id': f'm{int(m*1000):03d}', 'width_m': .020, 'mass_kg': m, 'friction': .8} for m in (.020, .100, .200, .400)]
    g += [{'id': f'f{int(f*10):02d}', 'width_m': .020, 'mass_kg': .100, 'friction': f} for f in (.3, .5)]
    for i, x in enumerate(g): x['park_xy'] = [round(PARK[0] + .12*i, 3), PARK[1]]
    return g


def extend_task(base, gauges):
    """Task subclass that adds the gauges to the stage before simulation start."""
    from pxr import UsdGeom, UsdPhysics, UsdShade, Gf, Sdf, PhysxSchema
    import omni.usd

    class WithCalibrationGauges(base):
        def _post_setup_scene(self, sim):
            super()._post_setup_scene(sim)
            stage = omni.usd.get_context().get_stage()
            UsdGeom.Xform.Define(stage, ROOT_PATH)
            shelf = UsdGeom.Cube.Define(stage, f'{ROOT_PATH}/park_shelf'); shelf.CreateSizeAttr(1.)
            n = len(gauges); shelf.AddTranslateOp().Set(Gf.Vec3d(PARK[0] + .06*(n - 1), PARK[1], PARK[2] - .01))
            shelf.AddScaleOp().Set(Gf.Vec3f(.12*n + .2, .3, .02)); UsdPhysics.CollisionAPI.Apply(shelf.GetPrim())
            for g in gauges:
                path = f'{ROOT_PATH}/{g["id"]}'; w = float(g['width_m']); base_w = max(.040, w + .010)
                body = UsdGeom.Xform.Define(stage, path); prim = body.GetPrim()
                body.AddTranslateOp().Set(Gf.Vec3d(g['park_xy'][0], g['park_xy'][1], PARK[2] + .001))
                body.AddOrientOp().Set(Gf.Quatf(1, 0, 0, 0)); body.AddScaleOp().Set(Gf.Vec3f(1, 1, 1))
                UsdPhysics.RigidBodyAPI.Apply(prim); UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(g['mass_kg']))
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateSolverPositionIterationCountAttr(32)
                mat = UsdShade.Material.Define(stage, f'{path}/material')
                api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
                api.CreateStaticFrictionAttr(float(g['friction'])); api.CreateDynamicFrictionAttr(float(g['friction'])); api.CreateRestitutionAttr(0.)
                for name, size, z in (('base', (BASE_L, base_w, BASE_H), BASE_H/2), ('fin', (FIN_L, w, FIN_H), BASE_H + FIN_H/2)):
                    cube = UsdGeom.Cube.Define(stage, f'{path}/{name}'); cube.CreateSizeAttr(1.)
                    cube.AddTranslateOp().Set(Gf.Vec3d(0, 0, z)); cube.AddScaleOp().Set(Gf.Vec3f(*size))
                    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
                    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, 'physics')
                    cube.CreateDisplayColorAttr([Gf.Vec3f(.9, .5, .1) if name == 'fin' else Gf.Vec3f(.3, .3, .3)])
    return WithCalibrationGauges


class Gauges:
    """Host-side handles: teleport a gauge and read its live pose."""
    def __init__(self, session, gauges, table_z=.765):
        self.session = session; self.spec = {g['id']: g for g in gauges}; self.table_z = table_z; self.bodies = {}
        origin = session.environment.scene_manager.env_origins[0]
        self.origin = np.asarray(origin.detach().cpu().numpy() if hasattr(origin, 'detach') else origin, float).reshape(-1)[:3]

    def body(self, gid):
        if gid not in self.bodies:
            from isaacsim.core.prims import SingleRigidPrim
            b = SingleRigidPrim(prim_path=f'{ROOT_PATH}/{gid}', name=f'calibration_gauge_{gid}', reset_xform_properties=False)
            b.initialize(); self.bodies[gid] = b
        return self.bodies[gid]

    def place(self, gid, xy, yaw_rad=0.):
        import torch
        b = self.body(gid); p = np.array([xy[0], xy[1], self.table_z + .0005]) + self.origin
        b.set_world_pose(position=p, orientation=np.array([math.cos(yaw_rad/2), 0., 0., math.sin(yaw_rad/2)]))
        b._rigid_prim_view.set_velocities(torch.zeros((1, 6), device=b._device))

    def park(self, gid):
        import torch
        b = self.body(gid); x, y = self.spec[gid]['park_xy']
        b.set_world_pose(position=np.array([x, y, PARK[2] + .001]) + self.origin, orientation=np.array([1., 0., 0., 0.]))
        b._rigid_prim_view.set_velocities(torch.zeros((1, 6), device=b._device))

    def pose(self, gid):
        p, q = self.body(gid).get_world_pose()
        arr = lambda v: np.asarray(v.detach().cpu().numpy() if hasattr(v, 'detach') else v, float).reshape(-1)
        p = arr(p) - self.origin; q = arr(q)
        tilt = math.degrees(math.acos(max(-1., min(1., 1 - 2*(q[1]**2 + q[2]**2)))))  # angle of the gauge z axis from vertical
        return p, q, tilt
