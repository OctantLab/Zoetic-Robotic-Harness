"""v0.4.47 offline tests: a task run with a model that opens spatial information always carries spatial guidance."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spatial_guidance as sg

HERE = Path(__file__).resolve().parent


def test_open_coordinates_take_level_first_when_none_is_named():
    assert sg.level_for_launch(None, True) == ('first', 'default_with_open_coordinates')


def test_a_named_level_stands_in_every_mode():
    assert sg.level_for_launch('pointer', True) == ('pointer', 'command_line')
    assert sg.level_for_launch('first', True) == ('first', 'command_line')
    assert sg.level_for_launch('pointer', False) == ('pointer', 'command_line')


def test_sensors_only_stays_off_unless_named():
    assert sg.level_for_launch(None, False) == (None, None)


def test_checks_without_a_model_are_not_touched():
    assert sg.level_for_launch(None, True, with_model=False) == (None, None)


def test_unknown_level_is_refused():
    with pytest.raises(ValueError): sg.level_for_launch('always', True)


def test_the_launcher_records_who_set_the_level_and_the_text_is_unchanged():
    launch = (HERE / 'launch_formal.py').read_text()
    assert "config['spatial_guidance']=level;config['spatial_guidance_set_by']=set_by" in launch
    assert "if args.spatial_guidance:config['spatial_guidance']=args.spatial_guidance" not in launch
    # the paragraph the model reads is the one of v0.4.40
    assert sg.FIRST.startswith('Spatial information first. Every time you read an observation')
    assert sg.FIRST.endswith('Sources available in this run:')
    text = sg.text('first', True, {'scene_read', 'mark_point'})
    assert '`scene_read`' in text and 'must' not in text.lower()
