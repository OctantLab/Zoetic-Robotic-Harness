"""B601 sensor construction, robot-rigid synchronization and readback checks.

Avoid SDK reset-stack normalization and lazy world-pose creation. Only sensor
poses are synchronized from measured robot state; robot/object poses and pixels
are unchanged. Renderer calibration must match the declared rigid mount.
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

CONSTRUCTION_CHECKS = []
# Compact dorsal mount. Optical -Z looks at a fixed point near the finger
# midpoint, from above/back of the palm. No object pose is used for aiming.
MOUNT_POSITION_M = [-.06, 0., .08]
MOUNT_FOCUS_M = [-.0075, 0., 0.]
_z = np.asarray(MOUNT_POSITION_M)-np.asarray(MOUNT_FOCUS_M)
_z /= np.linalg.norm(_z)
_x = np.array([0.,1.,0.]); _y = np.cross(_z,_x)
MOUNT_INTRINSIC_XYZ_DEG = Rotation.from_matrix(np.column_stack([_x,_y,_z])).as_euler('XYZ',degrees=True).tolist()
SENSOR_ENVELOPE_M = [.060,.024,.024]  # Generic simulated housing, not a D435 CAD model.


def mount_transform_usd():
    """Fixed gripper-relative optical frame, never aimed using object state."""
    mount = np.eye(4)
    mount[:3, :3] = Rotation.from_euler('XYZ', MOUNT_INTRINSIC_XYZ_DEG, degrees=True).as_matrix()
    mount[:3, 3] = MOUNT_POSITION_M
    return mount


def install():
    from env.camera_manager.capture import tiled_capture_manager as capture
    if getattr(capture.CameraView, '_b601_preserve_local', False):
        return
    original = capture.CameraView

    class PreserveCameraLocalPose(original):
        _b601_preserve_local = True

        def __init__(self, paths, *args, **kwargs):
            import omni.usd
            from pxr import UsdGeom
            stage = omni.usd.get_context().get_stage()
            def local():
                return [np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(p)).GetLocalTransformation()).tolist()
                        for p in paths]
            before = local()
            kwargs['reset_xform_properties'] = False
            super().__init__(paths, *args, **kwargs)
            after = local()
            unchanged = np.allclose(before, after, atol=1e-10, rtol=0)
            CONSTRUCTION_CHECKS.append({'paths': list(paths), 'before': before, 'after': after,
                                        'unchanged': bool(unchanged)})
            if not unchanged:
                raise RuntimeError('CameraView changed declared camera local pose')

    capture.CameraView = PreserveCameraLocalPose
    # XFormPrim.get_world_poses(usd=False) lazily calls SetWorldXformFromUsd
    # for a new sensor. Under GPU physics the USD body transforms are stale;
    # this apparently read-only query can therefore corrupt its Fabric mount.
    # Read the active hierarchy directly without creating world-pose attributes.
    from ora.environment.backends.robodojo import camera_capture
    original_pose = camera_capture.physical_camera_pose
    def read_physical_pose(camera, *, use_fabric):
        if not use_fabric:
            return original_pose(camera, use_fabric=False)
        import usdrt
        hierarchy = camera._prim_view._get_fabric_hierarchy()
        hierarchy.update_world_xforms()
        matrix = hierarchy.get_world_xform(usdrt.Sdf.Path(camera.prim_path))
        return np.asarray(matrix, dtype=np.float64).T @ np.diag([1., -1., -1., 1.])
    camera_capture.physical_camera_pose = read_physical_pose


def restore_declared_mounts(environment, output_root):
    """Bind an explicit rigid wrist sensor using only measured robot state.

    The imported robot's nested reset-stack hierarchy does not reliably propagate
    a newly mounted camera into both Fabric and Hydra. A separate sensor rig is
    therefore synchronized before every render, never by moving objects or by
    using their poses. RGB-D remains produced by the actual renderer.
    """
    from pxr import UsdGeom, Gf
    import omni.usd
    import usdrt
    from types import MethodType
    stage = omni.usd.get_context().get_stage()
    manager = environment.camera_manager
    rigs = []
    for robot in environment.robot_manager.robot_list:
        if robot.type != 'target':
            continue
        arm = robot.arm_name.split('_')[0]
        index = manager.camera_names[0].index(f'cam_{arm}_wrist')
        camera = manager.cameras[0][index]
        optical = stage.GetPrimAtPath(camera.prim_path)
        rig = optical.GetParent()
        xf = UsdGeom.Xformable(rig)
        ops = {op.GetOpType(): op for op in xf.GetOrderedXformOps()}
        translate = ops.get(UsdGeom.XformOp.TypeTranslate) or xf.AddTranslateOp()
        orient = ops.get(UsdGeom.XformOp.TypeOrient) or xf.AddOrientOp()
        scale = ops.get(UsdGeom.XformOp.TypeScale) or xf.AddScaleOp()
        scale.Set(Gf.Vec3d(1, 1, 1))
        xf.SetXformOpOrder([translate, orient, scale], resetXformStack=True)
        rigs.append((arm, robot, camera, rig, translate, orient))
    if len(rigs) != 2:
        raise RuntimeError('Expected two B601 wrist sensor rigs')
    original_render = environment.render
    audit_path = Path(output_root)/'camera-rigid-sync.jsonl'
    sync_state = {'last_step': None, 'step_syncs': 0}
    def synchronize():
        mount = mount_transform_usd()
        step = int(environment.sim.sim.current_time_step_index)
        step_changed = step != sync_state['last_step']
        should_log = step_changed and (sync_state['last_step'] is None or sync_state['step_syncs'] % 50 == 0)
        records = [] if should_log else None
        for arm, robot, camera, rig, translate, orient in rigs:
            # Explicit world pose; do not use the default episode-local getter.
            value = environment.robot_manager.get_real_endpose(robot, env_idx_list=[0], is_relative=False)[0]
            values = value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)
            ee = np.eye(4)
            ee[:3, :3] = Rotation.from_quat([*values[4:7], values[3]]).as_matrix()
            ee[:3, 3] = values[:3]
            world = ee @ mount
            quat = Rotation.from_matrix(world[:3, :3]).as_quat()
            translate.Set(Gf.Vec3d(*world[:3, 3]))
            cls = Gf.Quatf if orient.GetAttr().GetTypeName() == 'quatf' else Gf.Quatd
            orient.Set(cls(float(quat[3]), *map(float, quat[:3])))
            hierarchy = camera._prim_view._get_fabric_hierarchy()
            hierarchy.update_world_xforms()
            matrix = usdrt.Gf.Matrix4d(*map(float, world.T.flatten()))
            hierarchy.set_world_xform(usdrt.Sdf.Path(str(rig.GetPath())), matrix)
            # A camera can already have an independent Fabric world matrix from
            # sensor initialization. Synchronize that optical frame as well.
            hierarchy.set_world_xform(usdrt.Sdf.Path(camera.prim_path), matrix)
            hierarchy.update_world_xforms()
            if records is not None:
                records.append({'arm': arm, 'rig': str(rig.GetPath()), 'world_from_optical_usd': world.tolist()})
        if int(environment.sim.sim.current_time_step_index) != step:
            raise RuntimeError('Sensor synchronization advanced physics')
        if step_changed:
            sync_state['last_step'] = step
            sync_state['step_syncs'] += 1
        if should_log:
            with audit_path.open('a') as stream:
                stream.write(json.dumps({'physics_step': step, 'source': 'measured_robot_link_pose_and_declared_mount', 'cameras': records})+'\n')
    def render_bound(this, *args, **kwargs):
        synchronize()
        return original_render(*args, **kwargs)
    environment.render = MethodType(render_bound, environment)
    synchronize()
    repair_path = Path(output_root)/'camera-mount-reset-repair.json'
    repair_tmp = repair_path.with_name(f'.{repair_path.name}.tmp')
    repair_tmp.write_text(json.dumps({
        'mode': 'explicit_robot_rigid_sensor_mount',
        'reads_environment_object_state': False, 'pixel_synthesis': False,
        'attachment': 'independent sensor rig, world pose from measured robot gripper_end',
        'mount_position_m': MOUNT_POSITION_M, 'mount_intrinsic_xyz_deg': MOUNT_INTRINSIC_XYZ_DEG,
        'renderer_mount_gate_required': True}, indent=2))
    repair_tmp.replace(repair_path)


def check_observation(observation, source):
    """Renderer calibration versus measured robot EE; robot-only mount contract."""
    expected = mount_transform_usd() @ np.diag([1, -1, -1, 1])
    rows = []
    for arm in ('left', 'right'):
        measured = observation['proprioception']['end_effectors'][arm]['pose_xyz_xyzw']
        ee = np.eye(4)
        ee[:3, :3] = Rotation.from_quat(measured[3:]).as_matrix()
        ee[:3, 3] = measured[:3]
        calibration = json.loads((Path(source) / f'{arm}_wrist/calibration.json').read_text())
        actual = np.linalg.inv(ee) @ np.asarray(calibration['cam2world_cv'])
        position_error = float(np.linalg.norm(actual[:3, 3] - expected[:3, 3]))
        angle_error = float(Rotation.from_matrix(expected[:3, :3].T @ actual[:3, :3]).magnitude())
        row = {'arm': arm, 'position_error_m': position_error, 'angle_error_rad': angle_error,
               'measured_relative_transform_cv': actual.tolist(),
               'passed': position_error < .002 and angle_error < .01}
        rows.append(row)
    return rows
