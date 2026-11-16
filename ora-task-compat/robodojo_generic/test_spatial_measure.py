"""Offline test of tools/spatial_measure.py on a synthetic record: one arm closes next to a block, lifts it, lets go; a
second block is pushed while no closed gripper is near it."""
import gzip
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]/'tools'
sys.path.insert(0, str(TOOLS))


def record(tmp_path):
    rows = []
    def row(step, tip, closing, a, b):
        rows.append({'step': step, 'action_id': f'action-{step//10}', 'previous_sha256': '0',
                     'robot': {'end_effectors': {'left': {'pose_xyz_xyzw': [*tip, 0, 0, 0, 1], 'gripper': 0. if closing else 1.,
                                                          'gripper_command_target': 'close' if closing else 'open'}}},
                     'blocks': [{'label': 'block_a', 'position_m': a, 'orientation_wxyz': [1, 0, 0, 0]},
                                {'label': 'block_b', 'position_m': b, 'orientation_wxyz': [1, 0, 0, 0]},
                                {'label': 'fixture', 'position_m': [1., 1., .8], 'orientation_wxyz': [1, 0, 0, 0]}]})
    a = [.10, .20, .80]; b = [.40, .20, .80]
    row(0, [.10, .20, 1.0], False, a, b)
    row(10, [.106, .208, .805], False, a, b)                      # arrived 1 cm off the centre, 5 mm above it
    row(20, [.106, .208, .805], True, a, b)                       # close
    for k in range(1, 6): row(20 + 10*k, [.106, .208, .805 + .02*k], True, [.10, .20, .80 + .02*k], b)       # lift 10 cm
    row(80, [.106, .208, .905], False, [.10, .20, .80], [.40, .23, .80])                                    # opened; a dropped back, b pushed 3 cm
    (tmp_path/'config.json').write_text(json.dumps({'task': 't', 'layout_id': 1, 'robot': 'b601', 'depth_camera': False, 'model_backends': 'disabled'}))
    with gzip.open(tmp_path/'private-physics.jsonl.gz', 'wt') as handle:
        for r in rows: handle.write(json.dumps(r) + '\n')
    return tmp_path


def test_closing_position_and_objects_moved(tmp_path):
    import spatial_measure as M
    data = M.measure(record(tmp_path))
    assert data['schema'] == 'spatial-measure.v2' and data['host_only'] is True and data['switches']['depth_camera'] is False
    (event,) = data['closing_events']
    assert event['arm'] == 'left' and event['step'] == 20 and event['nearest_object'] == 'block_a'
    assert event['horizontal_m'] == 0.01 and event['gripper_above_centre_m'] == 0.005 and event['nearest_object_rose'] is True
    assert event['objects_that_rose_m'] == {'block_a': 0.1} and event['held_until_step'] == 70 and event['opening_at_end_of_hold'] == 0.0
    moved = data['objects_moved']
    assert moved['fixture']['largest_displacement_m'] == 0 and moved['fixture']['path_elsewhere_m'] == 0
    assert moved['block_a']['net_displacement_m'] == 0 and moved['block_a']['largest_displacement_m'] == 0.1
    assert moved['block_a']['path_near_closed_gripper_m'] == 0.1 and moved['block_a']['path_elsewhere_m'] == 0.1       # the drop after opening
    assert moved['block_b']['net_displacement_m'] == 0.03 and moved['block_b']['path_near_closed_gripper_m'] == 0 and moved['block_b']['path_elsewhere_m'] == 0.03
    summary = data['summary']
    assert summary['closes'] == 1 and summary['closes_after_which_an_object_rose'] == 1 and summary['closing_horizontal_m_first'] == 0.01
    assert summary['objects_net_moved_over_5mm'] == ['block_b'] and summary['objects_moved_away_from_a_closed_gripper_over_5mm'] == ['block_a', 'block_b']


def test_output_is_a_private_file_and_a_run_without_a_record_says_so(tmp_path):
    import spatial_measure as M
    target, _ = M.write(record(tmp_path))
    assert target.name == 'private-spatial-measure.json' and json.loads(target.read_text())['summary']['closes'] == 1
    empty = tmp_path/'empty'; empty.mkdir()
    data = M.measure(empty)
    assert data['source'] is None and data['gaps'] and data['closing_events'] == [] and data['objects_moved'] == {}
