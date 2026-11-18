"""v0.4.50 offline tests, ledger (Codex review of v0.4.49: item 02 twice, the folder regression of v0.4.46, lower bounds)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'tools'))
import run_ledger as L
from test_ledger import _audit, _run


def run_of(tmp_path): return _run(tmp_path, with_full_tool_log=True)


def files(folder): return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(Path(folder).rglob('*')) if p.is_file()}


def stream(run):
    found = sorted((run / 'private-cli-audit').glob('*/events.jsonl')); assert len(found) == 1
    return found[0]


# ---- item 02, first way: the last line of the audit stream was cut off -----------------------------------------------------
def test_a_cut_off_last_line_does_not_empty_the_ledger(tmp_path):
    run = run_of(tmp_path); assert L.build(run)['totals']['requests'] == 2
    path = stream(run); text = path.read_text(); assert text.endswith('\n')
    path.write_text(text + text.splitlines()[-1][:25])                       # a further line, written half
    index = L.build(run)
    assert index['totals']['requests'] == 2 and index['totals']['whole_task_run']['requests'] == 2
    assert index['checks']['every_audit_line_readable'] is False and index['rounds'][0]['checks']['every_audit_line_readable'] is False
    assert json.loads((run / 'ledger/round-0000.json').read_text())['audit_stream_unreadable_lines'] == 1


def test_a_stream_that_lost_a_request_is_not_put_over_the_ledger_that_has_it(tmp_path):
    run = run_of(tmp_path); L.build(run); before = files(run / 'ledger')
    path = stream(run); lines = path.read_text().splitlines()
    # half of the stream is gone. Written beside and renamed: the data container's mount does not shorten a file rewritten in place
    L.put(path, '\n'.join(lines[:len(lines) // 2]) + '\n' + lines[len(lines) // 2][:20])
    with pytest.raises(L.WouldLoseRecords) as problem: L.build(run)
    assert 'existing ledger is kept' in str(problem.value) and files(run / 'ledger') == before
    assert sorted(p.name for p in run.iterdir() if p.name.startswith('ledger')) == ['ledger']
    done = subprocess.run([sys.executable, str(HERE.parent / 'tools/run_ledger.py'), str(run)], capture_output=True, text=True)
    assert done.returncode == 3 and json.loads(done.stdout)['written'] is False and files(run / 'ledger') == before
    smaller = L.build(run, replace_smaller=True)                             # said in so many words: then it is done
    assert L.ledger_size(smaller) < L.ledger_size(json.loads(before['index.json']))


# ---- item 02, second way: the only model call never returned and the audit folder was archived ------------------------------
def one_failed_call(tmp_path):
    run = run_of(tmp_path)
    for path in (run / 'calls').glob('*.json'): path.unlink()
    for path in (run / 'public/history').glob('round-*.json'): path.unlink()
    (run / 'model-attempts.json').write_text(json.dumps({'model_calls_started': 1, 'model_calls_returned': 0}))
    return run


def test_a_run_whose_only_call_failed_keeps_its_ledger_when_the_audit_folder_is_archived(tmp_path):
    run = one_failed_call(tmp_path); first = L.build(run)
    assert first['totals']['whole_task_run']['model_calls'] == 1 and first['totals']['whole_task_run']['requests'] == 2 and first['rounds'] == []
    before = files(run / 'ledger')
    shutil.rmtree(run / 'private-cli-audit'); (run / 'slim-record.json').write_text(json.dumps([{'tier': 'lean'}]))
    source = L.audit_source(run)
    assert source['complete'] is False and source['model_calls'] == 0 and source['model_calls_started'] == 1 and source['model_calls_in_existing_ledger'] == 1
    with pytest.raises(L.SourceMissing): L.build(run)
    assert files(run / 'ledger') == before
    done = subprocess.run([sys.executable, str(HERE.parent / 'tools/run_ledger.py'), str(run)], capture_output=True, text=True)
    assert done.returncode == 3 and files(run / 'ledger') == before


def test_a_fresh_run_whose_first_call_wrote_nothing_still_gets_its_empty_ledger(tmp_path):
    run = one_failed_call(tmp_path); shutil.rmtree(run / 'private-cli-audit'); (run / 'private-cli-audit').mkdir()
    index = L.build(run)                                                     # nothing was taken away: no archive, no slimming record, no ledger
    assert index['rounds'] == [] and index['totals']['whole_task_run']['model_calls'] == 0 and (run / 'ledger/index.json').is_file()


# ---- the folder regression of v0.4.46 ----------------------------------------------------------------------------------------
def test_files_of_others_in_the_target_folder_stay(tmp_path):
    run = run_of(tmp_path); target = tmp_path / 'export'; target.mkdir()
    (target / 'review-note.md').write_text('mine'); (target / 'pictures').mkdir(); (target / 'pictures/a.png').write_bytes(b'png')
    (target / 'round-0007.json').write_text('{}')                            # a round file of an earlier, longer ledger: the builder's own, goes
    L.build(run, target); first = files(target)
    assert first['review-note.md'] == b'mine' and first['pictures/a.png'] == b'png' and 'round-0007.json' not in first
    assert 'index.json' in first and 'round-0000.json' in first
    L.build(run, target); again = files(target)                              # a second build over the first
    assert again['review-note.md'] == b'mine' and again['pictures/a.png'] == b'png'
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith('export')) == ['export']        # no folder left beside it


def test_the_recovered_summary_beside_a_ledger_stays(tmp_path):
    run = run_of(tmp_path); L.build(run); L.put(run / 'ledger/recovered-summary.json', '{"kept": true}')
    L.build(run)
    assert json.loads((run / 'ledger/recovered-summary.json').read_text()) == {'kept': True}


def test_a_failure_while_putting_in_place_puts_the_old_entries_back(tmp_path, monkeypatch):
    run = run_of(tmp_path); L.build(run); (run / 'ledger/note.txt').write_text('n'); before = files(run / 'ledger')
    real = L.os.replace; seen = []
    def failing(source, target):
        seen.append(str(target))
        if str(target).endswith('ledger/index.json') and '.building-' in str(source): raise OSError('disk')
        return real(source, target)
    monkeypatch.setattr(L.os, 'replace', failing)
    with pytest.raises(OSError): L.build(run)
    monkeypatch.setattr(L.os, 'replace', real)
    assert files(run / 'ledger') == before and sorted(p.name for p in run.iterdir() if p.name.startswith('ledger.re')) == []


# ---- item 03: a call outside the rounds whose usage is a lower bound ---------------------------------------------------------
def test_usage_that_the_summary_marks_incomplete_is_a_lower_bound(tmp_path):
    run = run_of(tmp_path)
    part = {'input_tokens': 1000, 'cached_input_tokens': 0, 'output_tokens': 7, 'reasoning_tokens': 1, 'total_tokens': 1007}
    _audit(run, 'failed-call', [([], [], part)], None, 2_000_000.)
    usage_file = run / 'private-cli-audit/failed-call/token_usage.json'; usage = json.loads(usage_file.read_text())
    usage['complete_by_field'] = {f: False for f in L.TOKEN_FIELDS}; usage_file.write_text(json.dumps(usage))
    whole = L.build(run)['totals']['whole_task_run']['tokens']
    assert whole['input_tokens'] == 'unknown' and whole['known_sum']['input_tokens'] == 1250 and whole['rows_without_numbers'] >= 1
    row = L.summary_tokens({'known_totals': part, 'complete_by_field': {**{f: True for f in L.TOKEN_FIELDS}, 'output_tokens': False}})
    assert row['output_tokens'] == 'unknown' and row['input_tokens'] == 1000 and row['known_sum']['output_tokens'] == 7
    assert L.summary_tokens({'known_totals': part}) == L.tokens(part)        # no coverage statement: as before
