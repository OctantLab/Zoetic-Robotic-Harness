"""v0.4.36 offline tests that still apply: the 512 MiB conversation-file limit and the group name of runs made with
--require-read (the switch existed in v0.4.36-v0.4.39 and was removed in v0.4.40)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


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
