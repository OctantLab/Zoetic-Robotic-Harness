"""CPU fake-SDK camera-construction and observation contract regression."""
import json
from pathlib import Path
import sys
import tempfile
import types
import numpy as np
from scipy.spatial.transform import Rotation
import camera_adapter

saved = {}
def module(name, **attrs):
    saved[name] = sys.modules.get(name)
    item = types.ModuleType(name)
    item.__dict__.update(attrs)
    sys.modules[name] = item
    return item

class Prim:
    def __init__(self):
        self.local = np.eye(4)
        self.local[3,:3] = [.01,.02,.03]
class Stage:
    def __init__(self): self.prims = {'/camera': Prim()}
    def GetPrimAtPath(self, name): return self.prims[name]
class FakeView:
    mutate_despite_flag = False
    def __init__(self, paths, *args, **kwargs):
        self.received = kwargs
        if kwargs.get('reset_xform_properties', True) or self.mutate_despite_flag:
            stage.prims['/camera'].local[3,0] += .1
stage = Stage()
from ora.environment.backends.robodojo import camera_capture
original_physical_pose = camera_capture.physical_camera_pose
fallback_calls = []
def fallback_pose(camera, *, use_fabric):
    fallback_calls.append((camera, use_fabric))
    return 'original-usd-result'
camera_capture.physical_camera_pose = fallback_pose

try:
    module('env')
    module('env.camera_manager')
    capture = module('env.camera_manager.capture.tiled_capture_manager', CameraView=FakeView)
    module('env.camera_manager.capture', tiled_capture_manager=capture)
    usd = module('omni.usd', get_context=lambda: types.SimpleNamespace(get_stage=lambda: stage))
    module('omni', usd=usd)
    module('usdrt', Sdf=types.SimpleNamespace(Path=lambda value: value))
    module('pxr', UsdGeom=types.SimpleNamespace(Xformable=lambda prim: types.SimpleNamespace(
        GetLocalTransformation=lambda: prim.local)))
    camera_adapter.install()
    wrapped = capture.CameraView
    safe_getter = camera_capture.physical_camera_pose
    # The hierarchy is already active; no SDK world-pose query or lazy world
    # attribute creation is permitted by this readback path.
    expected_world = np.eye(4)
    expected_world[:3,:3] = Rotation.from_euler('XYZ',[35,-20,61],degrees=True).as_matrix()
    expected_world[:3,3] = [.4,-.2,1.15]
    hierarchy_calls = []
    class Hierarchy:
        def update_world_xforms(self): hierarchy_calls.append('update')
        def get_world_xform(self, path):
            assert hierarchy_calls[-1] == 'update'
            hierarchy_calls.append(('read',path))
            return expected_world.T.copy()  # Gf uses row-vector storage.
    class CameraPrimView:
        def _get_fabric_hierarchy(self): return Hierarchy()
        def get_world_poses(self, *args, **kwargs):
            raise AssertionError('mutating SDK lazy getter was called')
    camera = types.SimpleNamespace(prim_path='/camera', _prim_view=CameraPrimView())
    physical = safe_getter(camera, use_fabric=True)
    assert np.allclose(physical, expected_world@np.diag([1.,-1.,-1.,1.]),atol=1e-12)
    assert np.array_equal(physical[:3,3],expected_world[:3,3])
    assert hierarchy_calls == ['update',('read','/camera')]
    assert not fallback_calls
    assert safe_getter(camera,use_fabric=False) == 'original-usd-result'
    assert fallback_calls == [(camera,False)]
    camera_adapter.install()
    assert camera_capture.physical_camera_pose is safe_getter
    assert capture.CameraView is wrapped, 'duplicate wrapper'
    before = stage.prims['/camera'].local.copy()
    first = capture.CameraView(['/camera'])
    assert first.received['reset_xform_properties'] is False
    assert np.array_equal(stage.prims['/camera'].local, before)
    assert camera_adapter.CONSTRUCTION_CHECKS[-1]['unchanged']
    # Explicit caller True must also be overridden for this B601 worker.
    explicit = capture.CameraView(['/camera'], reset_xform_properties=True)
    assert explicit.received['reset_xform_properties'] is False
    FakeView.mutate_despite_flag = True
    try: capture.CameraView(['/camera'])
    except RuntimeError as error: assert 'local pose' in str(error)
    else: raise AssertionError('constructor mutation silently passed')
    assert not camera_adapter.CONSTRUCTION_CHECKS[-1]['unchanged']
finally:
    camera_capture.physical_camera_pose = original_physical_pose
    for name, previous in saved.items():
        if previous is None: sys.modules.pop(name, None)
        else: sys.modules[name] = previous

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    mount = np.eye(4)
    mount[:3,:3] = Rotation.from_euler('XYZ',camera_adapter.MOUNT_INTRINSIC_XYZ_DEG,degrees=True).as_matrix() @ np.diag([1,-1,-1])
    mount[:3,3] = camera_adapter.MOUNT_POSITION_M
    # The nominal contact region must be visible around the optical centre,
    # not merely have a numerically consistent world transform. These points
    # are robot tool design landmarks, not task-object coordinates.
    for x in (-.0075, .02):
        for y in (-.025, .025):
            camera_point = np.linalg.inv(mount) @ [x, y, 0., 1.]
            assert camera_point[2] > .05
            assert abs(camera_point[0]/camera_point[2]) < .45
            assert abs(camera_point[1]/camera_point[2]) < .35
    for angles in ([0,0,0], [40,-50,70]):
        ee = np.eye(4)
        ee[:3,:3] = Rotation.from_euler('XYZ',angles,degrees=True).as_matrix()
        ee[:3,3] = [.3,-.1,1.1]
        observation = {'proprioception': {'end_effectors': {}}}
        for arm in ('left','right'):
            observation['proprioception']['end_effectors'][arm] = {
                'pose_xyz_xyzw': [*ee[:3,3], *Rotation.from_matrix(ee[:3,:3]).as_quat()]}
            target = root/f'{arm}_wrist'
            target.mkdir(exist_ok=True)
            (target/'calibration.json').write_text(json.dumps({'cam2world_cv':(ee@mount).tolist()}))
        assert all(row['passed'] for row in camera_adapter.check_observation(observation, root))
        bad = ee @ mount
        bad[0,3] += .01
        (root/'right_wrist/calibration.json').write_text(json.dumps({'cam2world_cv':bad.tolist()}))
        result = camera_adapter.check_observation(observation, root)
        assert result[0]['passed'] and not result[1]['passed']
# Exercise the current independent-rig interface at the sensor boundary.
# The fake environment exposes no scene/object-state API.
saved = {}
events = []
class Op:
    def __init__(self, kind): self.kind,self.value = kind,None
    def GetOpType(self): return self.kind
    def GetAttr(self): return types.SimpleNamespace(GetTypeName=lambda: 'quatd')
    def Set(self,value): self.value = value
class Rig:
    def __init__(self,path): self.path,self.ops,self.reset = path,{},False
    def GetPath(self): return self.path
    def GetOrderedXformOps(self): return list(self.ops.values())
    def add(self,kind):
        self.ops[kind] = Op(kind)
        return self.ops[kind]
    def AddTranslateOp(self): return self.add('translate')
    def AddOrientOp(self): return self.add('orient')
    def AddScaleOp(self): return self.add('scale')
    def SetXformOpOrder(self,ops,resetXformStack): self.reset=resetXformStack
class SyncHierarchy:
    def update_world_xforms(self): pass
    def set_world_xform(self,path,matrix): events.append(('sensor',path,np.array(matrix).reshape(4,4).T))
rigs = {arm:Rig('/'+arm+'/rig') for arm in ('left','right')}
opticals = {f'/{arm}/optical':types.SimpleNamespace(GetParent=lambda arm=arm:rigs[arm]) for arm in rigs}
stage = types.SimpleNamespace(GetPrimAtPath=lambda path:opticals[path])
clock = types.SimpleNamespace(current_time_step_index=23)
robots = [types.SimpleNamespace(type='target',arm_name=arm+'_arm') for arm in rigs]
world_values = {'left':[.3,.2,1.1,1.,0.,0.,0.], 'right':[-.4,-.2,.9,0.,0.,0.,1.]}
advance_clock = False
class RobotManager:
    robot_list = robots
    def get_real_endpose(self,robot,*,env_idx_list,is_relative):
        assert env_idx_list == [0] and is_relative is False
        events.append(('robot-world',robot.arm_name))
        if advance_clock: clock.current_time_step_index += 1
        return [world_values[robot.arm_name.split('_')[0]]]
def real_render(*args,**kwargs):
    assert {event[1] for event in events if event[0]=='sensor'} == {'/left/rig','/right/rig','/left/optical','/right/optical'}
    events.append(('render',))
    return 'rendered'
environment = types.SimpleNamespace(
    robot_manager=RobotManager(),sim=types.SimpleNamespace(sim=clock),render=real_render,
    camera_manager=types.SimpleNamespace(camera_names=[['cam_left_wrist','cam_right_wrist']],
        cameras=[[types.SimpleNamespace(prim_path='/'+arm+'/optical',
            _prim_view=types.SimpleNamespace(_get_fabric_hierarchy=lambda:SyncHierarchy())) for arm in rigs]]))
try:
    usd = module('omni.usd',get_context=lambda:types.SimpleNamespace(get_stage=lambda:stage))
    module('omni',usd=usd)
    module('usdrt',Sdf=types.SimpleNamespace(Path=lambda path:path),
           Gf=types.SimpleNamespace(Matrix4d=lambda *entries:entries))
    module('pxr',UsdGeom=types.SimpleNamespace(Xformable=lambda prim:prim,
        XformOp=types.SimpleNamespace(TypeTranslate='translate',TypeOrient='orient',TypeScale='scale')),
        Gf=types.SimpleNamespace(Vec3d=lambda *args:args,Quatd=lambda *args:args,Quatf=lambda *args:args))
    with tempfile.TemporaryDirectory() as directory:
        camera_adapter.restore_declared_mounts(environment,Path(directory))
        assert all(rig.reset for rig in rigs.values())
        assert clock.current_time_step_index == 23
        events.clear()
        assert environment.render() == 'rendered'
        assert events[-1] == ('render',)
        assert sum(event[0]=='robot-world' for event in events) == 2
        sensors = [event for event in events if event[0]=='sensor']
        assert len(sensors) == 4
        by_path = {event[1]:event[2] for event in sensors}
        for arm in ('left','right'):
            assert np.array_equal(by_path['/'+arm+'/rig'],by_path['/'+arm+'/optical'])
        mount = np.eye(4)
        mount[:3,3] = camera_adapter.MOUNT_POSITION_M
        mount[:3,:3] = Rotation.from_euler('XYZ',camera_adapter.MOUNT_INTRINSIC_XYZ_DEG,degrees=True).as_matrix()
        for _,path,matrix in sensors:
            arm=path.split('/')[1]
            values=world_values[arm]
            ee=np.eye(4);ee[:3,3]=values[:3]
            ee[:3,:3]=Rotation.from_quat([*values[4:],values[3]]).as_matrix()
            assert np.allclose(np.linalg.inv(ee)@matrix,mount,atol=1e-12)
        assert clock.current_time_step_index == 23
        events.clear()
        advance_clock=True
        try: environment.render()
        except RuntimeError as error: assert 'advanced physics' in str(error)
        else: raise AssertionError('physics clock drift was ignored')
        assert not any(event[0]=='render' for event in events)
finally:
    for name,previous in saved.items():
        if previous is None: sys.modules.pop(name,None)
        else: sys.modules[name]=previous
print('PASS: safe getter/construction/gates; both rig and optical world writes preserve declared mount before render, with no physics advancement')
