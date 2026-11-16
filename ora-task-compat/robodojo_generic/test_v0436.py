"""v0.4.36 offline tests: required reading (--require-read) and the 512 MiB conversation-file limit."""
import sys
from pathlib import Path

import pytest

import required_read

HERE = Path(__file__).resolve().parent
OFFERED = {'observe', 'mark_point', 'geometry_query', 'align_plan', 'scene_truth', 'move_pose', 'move_to', 'set_gripper',
           'grasp_and_verify', 'carry_to', 'place_and_release', 'run_program', 'wait_ticks', 'finish_episode', 'recover_pose'}


def test_nothing_moves_before_the_first_reading():
    g = required_read.Gate('scene', OFFERED)
    assert g.fresh is False
    held = g.refusal('move_pose', g.fresh)
    assert held['skipped'] and held['code'] == 'scene_reading_required' and held['physics_advanced'] is False
    assert 'scene_truth' in held['reason'] and g.skipped == 1


def test_calls_that_move_nothing_are_never_held():
    g = required_read.Gate('depth', OFFERED)
    for name in ('observe', 'wait_ticks', 'finish_episode', 'mark_point', 'scene_truth'):
        assert g.refusal(name, False) is None


def test_reading_in_one_reply_opens_the_next_and_not_the_same():
    g = required_read.Gate('scene', OFFERED)
    # reply 1: scene_truth, then a move in the same reply -> state was read before the reply
    may = g.fresh
    g.started('scene_truth'); g.finished('scene_truth', {'objects': []})
    assert g.refusal('move_pose', may) is not None
    # reply 2: two moves then a reading
    may = g.fresh; assert may
    for name in ('move_pose', 'set_gripper'):
        assert g.refusal(name, may) is None; g.started(name); g.finished(name, {'success': True})
    assert g.fresh is False
    g.started('scene_truth'); g.finished('scene_truth', {'objects': []})
    # reply 3 may move; reply 4 may not (reply 3 ended on a move)
    may = g.fresh; assert g.refusal('carry_to', may) is None; g.started('carry_to'); g.finished('carry_to', {})
    assert g.refusal('move_pose', g.fresh) is not None


def test_failed_reading_or_other_kind_does_not_count():
    g = required_read.Gate('depth', OFFERED)
    g.started('mark_point'); g.finished('mark_point', {'success': False})
    assert g.fresh is False
    g.started('scene_truth'); g.finished('scene_truth', {'objects': []})
    assert g.fresh is False
    g.started('geometry_query'); g.finished('geometry_query', {'points': []})
    assert g.fresh is True and g.readings == 1


def test_reading_inside_a_program_counts_after_its_moves():
    g = required_read.Gate('depth', OFFERED)
    g.fresh = True
    g.started('run_program'); assert g.fresh is False
    g.started('move_pose'); g.finished('move_pose', {})
    g.started('align_plan'); g.finished('align_plan', {'candidates': []})
    g.finished('run_program', {'success': True})
    assert g.fresh is True


def test_text_names_only_offered_tools_and_no_advice_words():
    g = required_read.Gate('depth', OFFERED - {'align_plan'})
    text = g.text()
    assert text.startswith('REQUIRED DEPTH READING:') and 'align_plan' not in text and 'mark_point or geometry_query' in text
    assert 'surface_pinch' not in text and 'run_program' in text and 'depth_reading_required' in text
    for word in ('should', 'must', 'best', 'recommend'): assert word not in text.lower()
    assert required_read.Gate('scene', OFFERED).text().startswith('REQUIRED SCENE READING:')


def test_gate_needs_its_reading_tools():
    with pytest.raises(ValueError): required_read.Gate('scene', OFFERED - {'scene_truth'})
    with pytest.raises(ValueError): required_read.Gate('other', OFFERED)


def test_off_by_default_and_wired():
    worker = (HERE / 'formal_worker.py').read_text(); cli = (HERE / 'formal_cli.py').read_text(); launch = (HERE / 'launch_formal.py').read_text()
    assert "may_move=read_gate.fresh if read_gate is not None else True" in worker and 'read_gate.refusal(name,may_move)' in worker
    assert "tools.read_gate.text()" in cli
    assert "--require-read scene needs --privileged-scene-info" in launch and "--require-read depth needs the depth camera" in launch
    assert "if args.require_read:config['require_read']=args.require_read" in launch


def test_conversation_file_limit_is_512_mib():
    sys.path.insert(0, str(HERE.parents[1] / 'ora-codex-cli' / 'runtime'))
    import native_codex as nc
    assert nc.file_size_limit({'conversation': {'thread_id': None}}) == 512 * 1024 * 1024
    assert nc.file_size_limit({}) == 16 * 1024 * 1024


def test_group_name_carries_the_rule():
    sys.path.insert(0, str(HERE.parents[0] / 'tools'))
    import comparison_table as ct
    assert ct.group({'model_backends': 'disabled', 'require_read': 'depth'}) == 'sensors only, no perception models, depth reading required'
    assert ct.group({'model_backends': 'disabled', 'privileged_scene_info': True, 'require_read': 'scene'}) == 'coordinates open, scene reading required'
    assert ct.group({'model_backends': 'disabled', 'privileged_scene_info': True}) == 'coordinates open'
