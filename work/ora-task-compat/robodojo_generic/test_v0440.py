"""v0.4.40 offline tests: spatial guidance (--spatial-guidance first|pointer)."""
import sys
from pathlib import Path

import pytest

import spatial_guidance as sg

HERE = Path(__file__).resolve().parent
ALL = {'observe', 'mark_point', 'geometry_query', 'align_plan', 'scene_read', 'move_pose', 'run_program'}


def test_sources_follow_the_mode():
    sensors = sg.text('pointer', True, ALL - {'scene_read'})
    assert 'depth.npz' in sensors and 'geometry_query' in sensors and 'scene_read' not in sensors
    no_depth = sg.text('pointer', False, ALL - {'scene_read', 'mark_point', 'geometry_query', 'align_plan'})
    assert 'epth' not in no_depth and 'mark_point' not in no_depth and 'scene_read' not in no_depth
    open_ = sg.text('first', True, ALL)
    assert 'the tool `scene_read`' in open_ and 'depth.npz' in open_
    # only depth tools that are offered are named
    assert 'align_plan' not in sg.text('pointer', True, {'mark_point'}) and 'the tool `mark_point` returns' in sg.text('pointer', True, {'mark_point'})


def test_both_levels_share_the_source_lines_and_differ_in_the_lead():
    a, b = sg.text('first', True, ALL), sg.text('pointer', True, ALL)
    assert a.startswith('Spatial information first.') and b.startswith('Where spatial information is.')
    assert [l for l in a.splitlines() if l.startswith('* ')] == [l for l in b.splitlines() if l.startswith('* ')]
    assert 'In your report, state which values you used and where they came from.' in a
    assert 'Look at them when you need them.' in b and 'before deciding' not in b


def test_the_text_holds_no_rule_and_no_scoring_word():
    for level in sg.LEVELS:
        t = sg.text(level, True, ALL).lower()
        for word in ('must', 'will not be run', 'score', 'success', 'reward', 'truth`' if False else 'ground truth'):
            assert word not in t
    with pytest.raises(ValueError): sg.text('other', True, ALL)


def test_switch_reaches_config_text_and_group_name():
    launch = (HERE/'launch_formal.py').read_text(); cli = (HERE/'formal_cli.py').read_text()
    assert "'--spatial-guidance',choices=('first','pointer'),default=None" in launch
    assert "spatial_guidance.level_for_launch(args.spatial_guidance,bool(args.privileged_scene_info),args.mode in ('smoke','formal'))" in launch   # v0.4.47
    assert 'spatial_guidance.for_tools(tools)' in cli
    sys.path.insert(0, str(HERE.parent/'tools'))
    import comparison_table as ct
    assert ct.group({'privileged_scene_info': True, 'spatial_guidance': 'first'}) == 'coordinates open, spatial guidance: first'
    assert ct.group({'depth_camera': False, 'spatial_guidance': 'pointer'}) == 'sensors only, depth off, spatial guidance: pointer'   # v0.4.46: the mode comes first
    assert ct.group({'depth_camera': False}) == 'sensors only, depth off'


def test_off_by_default_changes_nothing():
    class S: config = {}
    class T:
        session = S()
        def definitions(self): return []
    assert sg.for_tools(T()) is None


def test_required_reading_is_gone():
    assert not (HERE/'required_read.py').exists()
    for name in ('launch_formal.py', 'formal_cli.py', 'formal_worker.py', 'formal_tools.py'):
        text = (HERE/name).read_text()
        assert 'require_read' not in text and 'read_gate' not in text and '--require-read' not in text


def test_scene_read_wording():
    import truth_tools
    d = truth_tools.definitions(lambda name, description, properties: {'name': name, 'description': description})[0]['description']
    manual = (HERE/'PRIVILEGED_MANUAL.txt').read_text(); src = (HERE/'truth_tools.py').read_text()
    for t in (d, manual):
        for word in ('PRIVILEGED', 'ORACLE', 'oracle', 'ground-truth', 'ground truth', 'handles', 'slots'):
            assert word not in t
    assert 'none for its separate compartments' in d and 'Mesh shapes are not returned' in d
    assert "'source': 'simulator direct read'" in src
