"""v0.4.9 offline tests: the table plane of a run without scene truth never comes from the running scene.

Run: PYTHONPATH=$R/ORA $R/ora-runtime/robodojo-runtime/env/bin/python -m pytest -q test_v049.py
"""
import json
import types
from pathlib import Path
import pytest
import line_motion as L
import truth_tools
import workstation as W

import os
#: Project root: three levels up in the main working copy; ROBOTICS_ROOT when the tests run from a git worktree elsewhere.
ROOT = Path(os.environ.get('ROBOTICS_ROOT') or Path(__file__).resolve().parents[3])
LAYOUTS = ROOT / 'ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/0'
SCENE_DEFAULT = ROOT / 'ora-runtime/robodojo-runtime/source/RoboDojo/env_cfg/scene/default.yml'


class _Layout:
    table_info = [{'pos': [0., -.05, .9], 'height': .925}]   # deliberately not the declared value

    def get_labels_by_prefix(self, env, prefix): return []


def _session(**config):
    env = types.SimpleNamespace(scene_manager=types.SimpleNamespace(layout_manager=_Layout()))
    session = types.SimpleNamespace(config=config, environment=env, robots={})
    import backend_isaac; backend_isaac.attach(session)   # T2 step 12: the scene is read through the backend's gate
    return session


def test_non_truth_run_uses_declared_plane_and_never_calls_scene_truth(monkeypatch):
    def forbidden(*a, **k): raise AssertionError('scene_truth called in a run without scene truth')
    monkeypatch.setattr(truth_tools, 'scene_truth', forbidden)
    plane = W.resolve(_session(privileged_scene_info=False))
    assert plane['kind'] == 'declared_cell_constant' and plane['table_top_z_m'] == .765 and 'Not read from the running scene' in plane['source']
    assert W.for_config({}) == plane
    assert W.planner_top_offset_m({}) == pytest.approx(.025)


def test_truth_run_reads_the_scene():
    plane = W.resolve(_session(privileged_scene_info=True))
    assert plane['kind'] == 'scene_truth' and plane['table_top_z_m'] == .925
    assert W.planner_top_offset_m({'privileged_scene_info': True}) is None
    assert W.for_config({'privileged_scene_info': True})['kind'] == 'scene_truth'


def test_scene_truth_guard():
    with pytest.raises(truth_tools.SceneTruthNotAllowed):
        truth_tools.scene_truth(_session(privileged_scene_info=False), {})
    assert truth_tools.scene_truth(_session(privileged_scene_info=False), {}, host_bench=True)['table']['height'] == .925
    assert truth_tools.scene_truth(_session(privileged_scene_info=True), {})['table']['height'] == .925


def test_override_needs_a_source():
    with pytest.raises(ValueError):
        W.declared({'table_plane_override': {'table_top_z_m': .8}})
    plane = W.declared({'table_plane_override': {'table_top_z_m': .8, 'source': 'tape measure, bench 2'}})
    assert plane['kind'] == 'run_config_override' and plane['table_top_z_m'] == .8 and plane['source'] == 'tape measure, bench 2'


def test_dip_rule_uses_the_resolved_plane():
    heights = [1.30, 1.20, 1.30]                       # dips 0.10 m below both ends
    assert L.dip_refused(W.declared()['table_top_z_m'], heights)[0] is False       # 0.765 + 0.40 = 1.165 <= 1.20 -> allowed
    assert L.dip_refused(.9, heights)[0] is True
    assert L.dip_refused(None, heights)[0] is True                                  # T2 step 9: the height is a parameter


def test_executor_source_has_no_direct_scene_truth_call():
    source = (Path(__file__).parent / 'line_motion.py').read_text()
    assert 'scene_truth(' not in source and 'import truth_tools' not in source
    assert 'composed.scene.Table' in (Path(__file__).parent / 'adapter.py').read_text()   # kept for truth runs only


@pytest.mark.skipif(not LAYOUTS.is_dir(), reason='RoboDojo evaluation layouts not present')
def test_declared_constant_matches_every_readable_layout():
    top, thickness = W.DECLARED['table_top_z_m'], W.DECLARED['table_thickness_m']
    read = 0; different = []
    for path in sorted(LAYOUTS.glob('*.json')):
        try: table = json.loads(path.read_text()).get('Table')
        except Exception: continue          # Git LFS pointers (swap_T) are not JSON
        read += 1
        if table is None: continue           # scene default applies, checked below
        if abs(table['default_pos'][2] + table['scale'][2] / 2 - top) > 1e-9 or abs(table['scale'][2] - thickness) > 1e-9:
            different.append(path.name)
    assert read > 2000 and not different, different[:5]
    if SCENE_DEFAULT.is_file():
        import yaml
        table = yaml.safe_load(SCENE_DEFAULT.read_text())['Table']
        assert table['default_pos'][2] + table['scale'][2] / 2 == pytest.approx(top) and table['scale'][2] == pytest.approx(thickness)


# --- E1: depth estimate -------------------------------------------------------------------------------------------------
def _synthetic_depth(table_z, tilt_deg=0., noise_m=0., box=True, seed=0):
    """Head camera 1.31 m up looking 30 degrees below... the same pose as the RoboDojo head camera; table plus a box and floor."""
    import numpy as np
    rng = np.random.default_rng(seed); K = np.array([[288.13, 0, 320.], [0, 288.13, 240.], [0, 0, 1.]])
    T = np.array([[1., 0, 0, 0], [0, -.8660254, .5, -.41], [0, -.5, -.8660254, 1.308], [0, 0, 0, 1.]])
    v, u = np.mgrid[0:480, 0:640]; rays = np.stack([(u - 320.) / 288.13, (v - 240.) / 288.13, np.ones_like(u, float)], -1) @ T[:3, :3].T
    origin = T[:3, 3]; n = np.array([np.sin(np.radians(tilt_deg)), 0., np.cos(np.radians(tilt_deg))])
    t_table = (table_z * n[2] - origin @ n) / (rays @ n); hit = origin + rays * t_table[..., None]
    on_table = (np.abs(hit[..., 0]) < .7) & (hit[..., 1] > -.6) & (hit[..., 1] < .5) & (t_table > 0)
    t_floor = (0. - origin[2]) / rays[..., 2]; depth = np.where(on_table, t_table, np.where(t_floor > 0, t_floor, np.nan))
    if box:
        t_box = (table_z + .12 - origin[2]) / rays[..., 2]; top = origin + rays * t_box[..., None]
        depth = np.where((np.abs(top[..., 0] - .1) < .08) & (np.abs(top[..., 1]) < .08), t_box, depth)
    return (depth + rng.normal(0, noise_m, depth.shape) if noise_m else depth).astype(np.float32), K, T


@pytest.mark.parametrize('table_z,tilt,noise,tolerance', [(.765, 0., 0., 2e-4), (.812, 0., .002, 1.5e-3), (.765, 1.0, .001, 4e-3)])
def test_depth_estimate_finds_the_table(table_z, tilt, noise, tolerance):
    depth, K, T = _synthetic_depth(table_z, tilt, noise)
    plane = W.estimate_from_depth(depth, K, T)
    assert plane.get('refused') is None and plane['kind'] == 'depth_estimate'
    assert abs(plane['table_top_z_m'] - (table_z + (0 if not tilt else plane['plane_centre_m'][0] * -__import__('math').tan(__import__('math').radians(tilt))))) < tolerance
    assert abs(plane['tilt_from_vertical_deg'] - tilt) < .2


def test_depth_estimate_refuses_a_tilted_calibration():
    depth, K, T = _synthetic_depth(.765, tilt_deg=8.)
    free = W.estimate_from_depth(depth, K, T)            # no expected height: the floor is the densest height, a wrong answer
    assert free.get('refused') is None and abs(free['table_top_z_m']) < .01
    guarded = W.estimate_from_depth(depth, K, T, expected_z=.765)
    assert guarded['table_top_z_m'] is None and guarded['refused'] in ('plane_tilted_against_calibration_vertical', 'largest_horizontal_plane_too_small')


def test_apply_estimate_only_changes_the_dip_rule_when_asked(tmp_path):
    import numpy as np
    depth, K, T = _synthetic_depth(.80)
    head = tmp_path / 'obs-1' / 'head'; head.mkdir(parents=True); np.savez(head / 'depth.npz', depth=depth)
    (head / 'calibration.json').write_text(json.dumps({'intrinsic_cv': K.tolist(), 'cam2world_cv': T.tolist(), 'source': 'synthetic'}))
    from motion_options import MotionOptions
    def session(**config):   # T2 step 9: the executor's table plane is a declared option of the backend, not a session attribute
        options = MotionOptions(); options.set_table_plane(W.declared())
        return types.SimpleNamespace(config=config, backend=types.SimpleNamespace(motion=options))
    def z(s): return s.backend.motion.table_top_z_m
    kept = session(); report = W.apply_estimate(kept, head)
    assert report['used_for_dip_rule'] is False and z(kept) == .765 and abs(report['estimate']['table_top_z_m'] - .80) < 5e-4
    used = session(table_plane_source='depth_estimate'); report = W.apply_estimate(used, head)
    assert report['used_for_dip_rule'] is True and abs(z(used) - .80) < 5e-4 and used.backend.motion.table_plane['kind'] == 'depth_estimate'
    assert report['executor_table_top_z_m'] == z(used) and report['executor_table_plane_kind'] == 'depth_estimate'
    truth = session(table_plane_source='depth_estimate', privileged_scene_info=True)
    assert W.apply_estimate(truth, head)['used_for_dip_rule'] is False and z(truth) == .765
    missing = session(table_plane_source='depth_estimate'); report = W.apply_estimate(missing, tmp_path / 'nowhere')
    assert report['used_for_dip_rule'] is False and z(missing) == .765 and 'fallback' in report
    bare = types.SimpleNamespace(config={'table_plane_source': 'depth_estimate'})   # line executor not installed: nothing to change
    assert W.apply_estimate(bare, head)['used_for_dip_rule'] is False


def test_scene_truth_todos_guard(tmp_path):
    with pytest.raises(truth_tools.SceneTruthNotAllowed):
        truth_tools.scene_truth_todos(_session(privileged_scene_info=False), tmp_path, {})


# --- A3: private-marker test ------------------------------------------------------------------------------------------
def _marker_run(tmp_path):
    import gzip
    import private_marker as M
    marker = M.enable(tmp_path)
    for name in ('public/observations/obs-1/head', 'action-results', 'receipts', 'private-drive-diagnostics'): (tmp_path / name).mkdir(parents=True)
    row = M.tag({'kind': 'contact', 'actor0': '/World/table'}, 'contact_report')
    with gzip.open(tmp_path / 'private-drive-diagnostics/physics.jsonl.gz', 'wt') as stream: stream.write(json.dumps(row) + '\n')
    (tmp_path / 'public/observations/obs-1/packet.json').write_text(json.dumps({'observation_id': 'obs-1'}))
    (tmp_path / 'action-results/action-1.json').write_text(json.dumps({'execution_status': 'reached'}))
    tools = M.wrap(types.SimpleNamespace(invoke=lambda name, arguments: arguments.get('result', {'ok': True})))
    return M, marker, row, tools


def test_private_marker_passes_when_private_rows_stay_private(tmp_path):
    M, marker, row, tools = _marker_run(tmp_path)
    tools.invoke('move_pose', {})
    report = M.scan(tmp_path)
    assert report['passed'] is True and report['private_files_with_marker']['private-drive-diagnostics'] == 1 and report['tool_results_checked'] == 1


def test_private_marker_catches_a_leak_through_a_tool_result_or_a_file(tmp_path):
    import numpy as np
    M, marker, row, tools = _marker_run(tmp_path)
    tools.invoke('move_pose', {'result': {'action_result': {'debug': [row]}}})                  # a private row passed on whole
    assert M.scan(tmp_path)['tool_results_with_marker'] == [{'tool': 'move_pose', 'at': 1}]
    (tmp_path / "second").mkdir(); M, marker, row, tools = _marker_run(tmp_path / "second"); tools.invoke('move_pose', {})
    (tmp_path / 'second/receipts/action-0001.json').write_text(json.dumps({'contacts': [row]}))
    np.savez_compressed(tmp_path / 'second/public/observations/obs-1/head/extra.npz', note=np.frombuffer(marker.encode(), np.uint8))
    report = M.scan(tmp_path / 'second')
    assert report['passed'] is False and sorted(report['visible_files_with_marker']) == ['public/observations/obs-1/head/extra.npz', 'receipts/action-0001.json']


def test_private_marker_needs_its_positive_control(tmp_path):
    import private_marker as M
    M.enable(tmp_path); (tmp_path / 'public').mkdir(); tools = M.wrap(types.SimpleNamespace(invoke=lambda n, a: {}))
    tools.invoke('observe', {})
    assert M.scan(tmp_path)['passed'] is False        # nothing was tagged: "not found" would prove nothing
    M.STATE['marker'] = None
    assert M.tag({'a': 1}, 'x') == {'a': 1} and M.scan(tmp_path) == {'enabled': False}
