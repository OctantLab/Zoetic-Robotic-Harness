"""CPU fake-SDK regression for planner dispatch only; not a solver qualification."""
from pathlib import Path
import sys
import types
import ik_planner

saved = {}
def module(name, **attrs):
    saved[name] = sys.modules.get(name)
    value = types.ModuleType(name)
    value.__dict__.update(attrs)
    sys.modules[name] = value
    return value

class OriginalPlanner:
    def __init__(self, *args): self.original_args = args
    def plan_path(self, *args, **kwargs): return ('path', args, kwargs)
    def plan_joint(self, *args, **kwargs): return ('joint', args, kwargs)
    def plan_batch(self, *args, **kwargs): return ('batch', args, kwargs)
    def _build_robot_and_scene_cfg(self, data, height): return data, {'height': height}
    def _build_ik_cfg(self): return {'joint_names': self.cspace_joint_names}
class FakeIK:
    def __init__(self, cfg): self.joint_names = cfg['joint_names']
class FakeCriteria:
    def __init__(self, **kwargs): self.arguments = kwargs

try:
    module('env')
    manager = module('env.robot_manager.robot_manager')
    module('env.robot_manager', robot_manager=manager)
    module('env.planner_manager')
    module('env.planner_manager.curobo_planner', CuroboPlanner=OriginalPlanner)
    module('curobo')
    module('curobo.inverse_kinematics', InverseKinematics=FakeIK)
    module('curobo.types', DeviceCfg=object, ToolPoseCriteria=FakeCriteria)
    ik_planner.install()
    names = [f'joint{i}' for i in range(1, 7)]
    root = Path(__file__).resolve().parent
    # A misleading substring must not select the B601 branch.
    for path in ('/tmp/x5.yml', '/tmp/ora-b601-pickup/robot/not-b601.yml'):
        planner = manager.CuroboPlanner([0]*7, names, names, .01, path, .74)
        assert not planner._b601_ik_only
        assert planner.original_args[4] == path
        for method, label in [('plan_path','path'), ('plan_joint','joint'), ('plan_batch','batch')]:
            assert getattr(planner, method)(17, marker='untouched') == (label, (17,), {'marker':'untouched'})
    # A lexical '..' alias to the precise config must resolve to B601.
    path = root / 'robot/../robot/curobo.yml'
    planner = manager.CuroboPlanner([0]*7, names, names, .01, path, -.025)
    assert planner._b601_ik_only and not hasattr(planner, 'original_args')
    assert planner.tool_frames == ['gripper_end']
    assert planner.cspace_joint_names == names
    assert planner._active_to_cspace_idx == list(range(6))
    assert planner.ik_solver.joint_names == names
    for method in ('plan_path', 'plan_joint', 'plan_batch'):
        try: getattr(planner, method)(17)
        except NotImplementedError: pass
        else: raise AssertionError(f'{method} falsely produced a trajectory')
finally:
    for name, value in saved.items():
        if value is None: sys.modules.pop(name, None)
        else: sys.modules[name] = value
print('PASS: non-B601 delegates 3 original methods; exact resolved B601 initializes IK-only and refuses 3 trajectory methods')
