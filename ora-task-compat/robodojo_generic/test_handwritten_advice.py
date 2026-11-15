"""Hand-written advice register (tools/handwritten_advice.py): offline, no simulator, no model.

The register must say exactly what the code says. A new, changed or removed ``guide`` passage fails here until the
register is updated, so advice cannot reach a model without having a card in the experience library.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import handwritten_advice as H

HERE = Path(__file__).resolve().parent


def test_register_matches_the_code():
    assert H.check() == []


def test_counts_and_start_status():
    data = H.load()
    assert len(data['spans']) + len(data['not_advice']) == len(H.code_spans()) == 39
    assert len(data['items']) == 27
    assert {item['status'] for item in data['items']} == {'unverified'}        # nobody has verified or approved anything yet
    assert all(item['source'] == 'hand-written' for item in data['items'])


def test_every_passage_is_switched_off_by_clean_mode():
    """What the register lists is exactly what clean mode leaves out: resolving the marks removes each passage."""
    import prompt_mode
    try:
        prompt_mode.CLEAN = True
        for path in sorted(HERE.glob('*.txt')):
            rendered = H.norm(prompt_mode.render(path.read_text()))
            for span in H.code_spans():
                if span['file'] == path.name and span['kind'] == 'manual' and not span['clean']:
                    assert span['text'] not in rendered or H.norm(path.read_text()).count(span['text']) > 1, span
    finally:
        prompt_mode.CLEAN = False


def copy_source(tmp_path):
    source = tmp_path / 'source'; source.mkdir()
    for path in list(HERE.glob('*.txt')) + [p for p in HERE.glob('*.py') if not p.name.startswith('test_')]:
        shutil.copy(path, source / path.name)
    return source


def test_new_advice_in_python_is_reported(tmp_path):
    source = copy_source(tmp_path)
    path = source / 'formal_worker.py'
    path.write_text(path.read_text() + "\nEXTRA = prompt_mode.guide('; always lift first')\n")
    problems = H.check(source)
    assert any('in the code but not registered' in p and 'always lift first' in p for p in problems)


def test_changed_wording_in_a_manual_is_reported(tmp_path):
    source = copy_source(tmp_path)
    path = source / 'POLICY_MANUAL.txt'
    path.write_text(path.read_text().replace('Plan your own approach.', 'Plan a careful approach.'))
    problems = H.check(source)
    assert any('in the code but not registered' in p and 'careful' in p for p in problems)
    assert any('registered but not in the code' in p and 'Plan your own approach.' in p for p in problems)


def test_reflowed_lines_are_not_a_change(tmp_path):
    source = copy_source(tmp_path)
    path = source / 'THIN_OBJECT_MANUAL.txt'
    path.write_text(path.read_text().replace('Lift slowly and a short distance first;', 'Lift slowly and a short\n  distance first;'))
    assert H.check(source) == []


def test_only_the_user_approves_or_retires(tmp_path):
    data = H.load(); data['items'][0]['status'] = 'approved'
    register = tmp_path / 'register.json'; register.write_text(json.dumps(data, ensure_ascii=False))
    assert any('decision recorded as made by the user' in p for p in H.check(register=register))
    data['items'][0]['decision'] = {'by': 'user', 'date': '2026-11-14', 'note': 'test'}
    register.write_text(json.dumps(data, ensure_ascii=False))
    assert H.check(register=register) == []


def test_cards_carry_the_original_wording():
    text = H.cards()
    assert 'Plan your own approach.' in text and '没验证过' in text and '人工撰写' in text
    assert text.count('\n## hw-') == 27
