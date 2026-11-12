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
    return types.SimpleNamespace(config=config, environment=env, robots={})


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
    low = types.SimpleNamespace(line_table_z=W.declared()['table_top_z_m'])        # 0.765 + 0.40 = 1.165 <= 1.20 -> allowed
    assert L.dip_refused(low, heights)[0] is False
    assert L.dip_refused(types.SimpleNamespace(line_table_z=.9), heights)[0] is True
    assert L.dip_refused(types.SimpleNamespace(line_table_z=None), heights)[0] is True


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
