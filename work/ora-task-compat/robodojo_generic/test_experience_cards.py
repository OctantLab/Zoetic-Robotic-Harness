"""Experience cards (record and check): the script side of card generation.

The card text itself is written by a summarising model; these tests pin what the script accepts and rejects, and
that a card's status never claims more than the user said.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import experience_cards as cards


def record(rid, kinds):
    return {'record_id': rid, 'subtask': {'kinds_from_tools': kinds}, 'coordinate_scrub': 'scrubbed'}   # v0.4.35: a card may only cite checked records


def records():
    return {r['record_id']: r for r in (record('t/run-a/round-0001', ['夹取']), record('t/run-a/round-0002', ['夹取', '移动']),
                                        record('t/run-b/round-0001', ['移动']))}


def card(**changes):
    item = {'en': 'In these records the fingers were closed in several short moves.', 'zh': '这些记录里夹爪分几次合上。',
            'evidence': ['t/run-a/round-0001', 't/run-a/round-0002'], 'seen_in': 2, 'out_of': 2}
    item.update(changes.pop('item', {}))
    base = {'schema': cards.SCHEMA, 'kind': 'grasp', 'title_en': 'close on an object', 'title_zh': '合上夹爪', 'status': 'candidate',
            'records': 2, 'task_runs': 1, 'sections': {'how_executed': [item]}}
    base.update(changes)
    return base


def test_a_plain_card_passes():
    assert cards.check(card(), records()) == []


def test_evidence_must_exist_and_be_of_the_kind():
    assert any('no such record' in p for p in cards.check(card(item={'evidence': ['t/run-z/round-0009'], 'seen_in': 1}), records()))
    assert any('is not a record of kind grasp' in p for p in cards.check(card(item={'evidence': ['t/run-b/round-0001'], 'seen_in': 1}), records()))


def test_advice_scoring_and_coordinates_are_rejected():
    assert any('advice' in p for p in cards.check(card(item={'en': 'You should close the fingers slowly.'}), records()))
    assert any('advice' in p for p in cards.check(card(item={'en': 'Closing in short moves works well.'}), records()))
    assert any('scoring' in p for p in cards.check(card(item={'en': 'This gives a higher reward.'}), records()))
    assert any('coordinates' in p for p in cards.check(card(item={'en': 'The cup was at [0.41, 0.12, 0.78].'}), records()))


def test_counts_must_be_counted():
    assert any('seen_in / out_of' in p for p in cards.check(card(item={'seen_in': 3, 'out_of': 2}), records()))
    assert any('more evidence than seen_in' in p for p in cards.check(card(item={'seen_in': 1}), records()))


def test_size_limit():
    long = {'how_executed': [dict(card()['sections']['how_executed'][0], en='The fingers were closed. ' * 12) for _ in range(6)]}
    assert any('limit' in p for p in cards.check(card(sections=long), records()))


def test_status_is_only_what_the_user_said():
    assert any('unknown status' in p for p in cards.check(card(status='approved_for_models'), records()))
    assert any("without the user's words" in p for p in cards.check(card(status='wording_approved'), records()))
    ok = card(status='wording_approved', review={'date': '2026-11-15', 'user_words': '都放行'})
    assert cards.check(ok, records()) == []
    zh = cards.text_zh(ok)
    assert '还没有交给任何模型' in zh and '都放行' in zh
    assert '还没有经用户放行' in cards.text_zh(card())


def test_text_for_a_model_says_records_not_rules_and_carries_counts():
    en = cards.text_en(card())
    assert 'Records, not rules' in en and '(2 of 2)' in en
    assert '用户' not in en and 'status' not in en.lower()


def test_user_text_says_a_count_is_not_a_ranking():
    assert '次数多不等于做法好' in cards.text_zh(card())


def test_brief_keeps_rare_ways_and_forbids_ranking():
    brief = (Path(cards.__file__).parent / 'experience_card_brief.md').read_text()
    assert 'seen rarely' in brief and 'not how good it is' in brief
    assert 'You are not the model that runs the robot' in brief


def test_extract_lists_only_records_of_the_kind(tmp_path):
    full = {'record_id': 't/run-a/round-0001', 'source': {'mode': 'sensor_only', 'single_run_memory': False, 'no_task_hints': False},
            'task': {'sentence': 'put it in'}, 'situation': {'control_steps_left': 10, 'model_saw': 'a', 'model_on_previous_step': 'b'},
            'subtask': {'kinds_from_tools': ['夹取'], 'model_next_action': 'c', 'model_judgement': 'd'},
            'target_state': {'object': None, 'now': None, 'wanted_after': 'e'}, 'constraints': {'model_uncertainty': 'f'},
            'execution': {'calls': []}, 'motion': {'actions': []}, 'effect': {'model_next_round': None, 'self_verdict': None}}
    other = json.loads(json.dumps(full)); other['record_id'] = 't/run-b/round-0001'; other['subtask']['kinds_from_tools'] = ['移动']
    text = cards.extract({r['record_id']: r for r in (full, other)}, 'grasp')
    assert 't/run-a/round-0001' in text and 't/run-b/round-0001' not in text and '1 records from 1 task runs' in text


def new_ways(**changes):
    way = {'kind': 'grasp', 'en': 'The model closed the fingers, opened them a little and closed again.', 'zh': '合上后松一点再合上。',
           'evidence': ['t/run-a/round-0002'], 'seen_in': 1, 'out_of': 2, 'nearest_on_card_en': 'none'}
    way.update(changes.pop('way', {}))
    step = {'en': 'Pick up: closed in two moves.', 'zh': '夹取：分两次合上。', 'evidence': ['t/run-a/round-0001']}
    base = {'schema': cards.NEW_SCHEMA, 'records': 3, 'task_runs': 2, 'ways': [way],
            'per_run': [{'run': 't/run-a', 'steps': [step]}, {'run': 't/run-b', 'steps': [dict(step, evidence=['t/run-b/round-0001'])]}]}
    base.update(changes)
    return base


def test_new_ways_pass_and_a_way_seen_once_is_kept():
    assert cards.check_new(new_ways(), records()) == []
    assert '3 条里' not in cards.text_new_zh(new_ways()) and '2 条里 1 条' in cards.text_new_zh(new_ways())
    assert '次数是见过几次，不是好不好' in cards.text_new_zh(new_ways())


def test_new_ways_get_the_same_checks_as_cards():
    assert any('advice' in p for p in cards.check_new(new_ways(way={'en': 'This is the best way to close.'}), records()))
    assert any('coordinates' in p for p in cards.check_new(new_ways(way={'en': 'It was at [0.41, 0.12, 0.78].'}), records()))
    assert any('no such record' in p for p in cards.check_new(new_ways(way={'evidence': ['t/run-q/round-0001']}), records()))
    assert any('nearest_on_card_en' in p for p in cards.check_new(new_ways(way={'nearest_on_card_en': ''}), records()))


def test_every_task_run_of_the_batch_is_listed():
    one = new_ways(); one['per_run'] = one['per_run'][:1]
    assert any('t/run-b is missing' in p for p in cards.check_new(one, records()))
    assert cards.check_new(new_ways(ways=[]), records()) == []


def test_new_ways_brief_does_not_judge():
    brief = (Path(cards.__file__).parent / 'experience_new_ways_brief.md').read_text()
    assert 'even if it was seen once' in brief and 'it is not judged' in brief and 'Do not invent differences' in brief


def test_pointer_is_the_wording_the_user_agreed_and_stays_short():
    import hashlib
    assert len(cards.POINTER) <= cards.POINTER_LIMIT
    assert 'records, not rules' in cards.POINTER and 'it is not ruled out' in cards.POINTER
    assert not cards.SCORING_WORDS.search(cards.POINTER) and not cards.COORDINATES.search(cards.POINTER)
    assert hashlib.sha256(cards.POINTER.encode()).hexdigest() == '8090c61f0b07665bdb1d4cae1e09b5d08dec65f8c04ef779037cb6bde2194fb8'


def test_other_ways_sit_next_to_the_cards_and_the_index_names_them():
    released = new_ways(status='wording_approved', review={'date': '2026-11-15', 'user_words': '并入'})
    en = cards.text_other_en([released], 'grasp')
    assert en.startswith('# grasp: other ways seen\n') and '(1 of 2)' in en and 'not how good it is' in en
    assert not cards.ADVICE.search(en) and not cards.SCORING_WORDS.search(en) and '用户' not in en
    assert cards.other_kinds([released]) == ['grasp'] and cards.other_name('grasp') == 'grasp.other-ways.md' and cards.other_name('other') == 'other.md'
    listed = cards.index([card()], records(), [released])
    assert '; 1 other way seen in later runs -> grasp.other-ways.md' in listed
    assert 'other-ways' not in cards.index([card()], records())                 # no released new-ways file, no line
    assert '并入' in cards.text_other_zh([released], 'grasp')


def test_only_released_new_ways_are_rendered(tmp_path):
    root = tmp_path / 'records/t/run-a'; root.mkdir(parents=True)
    full = {'record_id': 't/run-a/round-0001', 'subtask': {'kinds_from_tools': ['夹取']}, 'coordinate_scrub': 'clean'}
    (root / 'records.jsonl').write_text(json.dumps(full) + '\n' + json.dumps(dict(full, record_id='t/run-a/round-0002')) + '\n')
    way = {'kind': 'grasp', 'en': 'The fingers were closed twice.', 'zh': '合了两次。', 'evidence': ['t/run-a/round-0002'], 'seen_in': 1, 'out_of': 2, 'nearest_on_card_en': 'none'}
    step = {'en': 'Pick up: closed twice.', 'zh': '夹取：合两次。', 'evidence': ['t/run-a/round-0001']}
    new = {'schema': cards.NEW_SCHEMA, 'records': 2, 'task_runs': 1, 'ways': [way], 'per_run': [{'run': 't/run-a', 'steps': [step]}]}
    one = card(); (tmp_path / 'card.json').write_text(json.dumps(one)); (tmp_path / 'new.json').write_text(json.dumps(new))
    argv = ['render', '--records', str(tmp_path / 'records'), '--card', str(tmp_path / 'card.json'), '--out', str(tmp_path / 'out'),
            '--other-ways', str(tmp_path / 'new.json'), '--other-records', str(tmp_path / 'records')]
    assert cards.main(argv) == 1 and not (tmp_path / 'out').exists()                 # still a candidate: nothing is written
    new.update(status='wording_approved', review={'date': '2026-11-15', 'user_words': '并入'}); (tmp_path / 'new.json').write_text(json.dumps(new))
    assert cards.main(argv) == 0
    assert sorted(p.name for p in (tmp_path / 'out').iterdir()) == ['grasp.md', 'grasp.other-ways.md', 'grasp.other-ways.zh.md', 'grasp.zh.md', 'index.md']
