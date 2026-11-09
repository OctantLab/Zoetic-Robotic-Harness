"""CPU-only collision-binding checks; no scene or past-run inputs."""
from pathlib import Path
from types import SimpleNamespace
import itertools
import yaml
import numpy as np
from scipy.spatial.transform import Rotation
from kinematics_adapter import bind_collision_screens
from ora.environment.controllers.joint_path_clearance import SphereSelfCollisionModel

root = Path(__file__).resolve().parent
config = yaml.safe_load((root / 'robot/curobo.yml').read_text())
k = config['robot_cfg']['kinematics']
robots = {arm: SimpleNamespace(robot_name='b601_rs', arm_joints_name=[f'joint{i}' for i in range(1, 7)])
          for arm in ('left', 'right')}
session = SimpleNamespace(robots=robots, environment=SimpleNamespace(robot_manager=SimpleNamespace(
    ik_solver={'b601_rs': SimpleNamespace(robot_cfg=config)})))
bind_collision_screens(session)
reference = SphereSelfCollisionModel.from_solver_kinematics(
    k, urdf_text=Path(k['urdf_path']).read_text(),
    active_joint_names=robots['left'].arm_joints_name + list(k['lock_joints']))
for arm, model in session._self_collision_models.items():
    for q in ([0, -1, -1.2, 0, 0, 0], [.2, -1.5, -.7, -.4, .5, .1]):
        actual = model._link_frames(q)
        expected = reference._link_frames([*q, *k['lock_joints'].values()])
        for link in actual:
            assert np.allclose(actual[link], expected[link], atol=1e-12), (arm, link)
    gap, pair = model.clearance([0, -1, -1.2, 0, 0, 0])
    assert np.isfinite(gap) and gap > 0, (arm, gap, pair)
    # The remaining long-range collision graph still includes base/tool pairs.
    assert ('base_link', 'gripper_end') in model.pairs
    assert ('gripper_end', 'link6') not in model.pairs
    base = k['collision_spheres']['base_link']
    bottom = min(s['center'][2] - s['radius'] for s in base)
    assert bottom > -.025, bottom
    # Non-adjacent link3/link5 used to be silently exempted along with joint
    # neighbours. The source-mesh guard keeps home usable and rejects this
    # folded wrist posture, despite the unchanged coarse sphere exemptions.
    folded=[.9,-1.9,-1.12,.185,-.441,-.685]
    gap,pair=model.clearance(folded)
    assert gap<0 and pair==('link3','link5'),(gap,pair)
    refusal=model.straight_path([0,-1,-1.2,0,0,0],folded)
    assert refusal['status']=='self_collision' and refusal['max_step_rad']==.02,refusal
print('PASS: frozen-finger FK equals explicit prismatic FK; base envelope and nonempty self-collision graph')
