from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import mug_evaluation as mug


def frame(pos=(0, 0, 1), angles=(0, 0, 0)):
    q = Rotation.from_euler("xyz", angles, degrees=True).as_quat()
    return [*pos, q[3], *q[:3]]


def test_requires_one_hook_to_pass_both_axes_and_distance():
    handle = [frame()]
    hooks = [frame((0.10, 0, 1)), frame(angles=(0, 0, 79)), frame(angles=(79, 0, 0))]
    assert not any(row['same_hook_held'] for row in mug.hook_matches(handle, hooks))
    hooks.append(frame((0.014, 0, 1), (0, 0, 180)))
    result = mug.hook_matches(handle, hooks)
    assert [row['hook_index'] for row in result if row['same_hook_held']] == [3]


def test_can_choose_a_valid_hook_other_than_the_nearest():
    rows = mug.hook_matches([frame()], [frame(angles=(0, 90, 0)), frame((0.02, 0, 1))])
    assert not rows[0]['same_hook_held'] and rows[1]['same_hook_held']


def test_thresholds_keep_z_signed_and_x_bidirectional():
    hooks = [frame((0.045, 0, 1.)), frame((0.0449, 0, 1.)),
             frame(angles=(180, 0, 0)), frame(angles=(0, 0, 180)),
             frame(angles=(0, 0, 60.01)), frame(angles=(0, 0, 59.99))]
    assert [r['same_hook_held'] for r in mug.hook_matches([frame()], hooks)] == [False, True, False, True, False, True]


@pytest.mark.parametrize('bad', [[], [[0]*7], [[np.nan, 0, 0, 1, 0, 0, 0]], [[0., 1., 0.]]])
def test_missing_frames_do_not_become_failed_hangs(bad):
    with pytest.raises(ValueError):
        mug.hook_matches([frame()], bad)


@pytest.mark.parametrize('home,healthy,expected', [(True, True, True), (False, True, False), (True, False, False)])
def test_final_read_keeps_other_completion_conditions(home, healthy, expected):
    poses = {'cup_holder': [frame()], **{f'mug{i}': [frame()] for i in range(3)}}
    manager = SimpleNamespace(get_instance_name=lambda label, env_idx: label,
                              get_instance_metadata=lambda inst_name, env_idx: {},
                              get_functional_points=lambda obj_name, **kw: poses[obj_name])
    parser = SimpleNamespace(layout_manager=manager, is_lift=lambda args: True,
                             all_robot_back_to_origin=lambda args: home)
    env = SimpleNamespace(reward_manager=SimpleNamespace(func_parser=parser), success=[healthy])
    out = mug.evaluate(SimpleNamespace(environment=env))
    assert out['geometry_count'] == 3
    assert out['final_task_condition'] is expected
    assert out['shown_to_model'] is False and out['physical_support_assessed'] is False
    parser.is_lift = lambda args: args['label'] != 'mug1'
    poses['mug2'] = [frame((0, 0, .899))]
    poses['cup_holder'].append(frame((0, 0, .899)))
    out = mug.evaluate(SimpleNamespace(environment=env))
    assert out['geometry_count'] == 1 and out['final_task_condition'] is False
