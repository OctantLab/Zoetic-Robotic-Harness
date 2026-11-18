"""v0.4.50 (Codex review of v0.4.49): item 11 (who was given which result), item 03 (cost scope of the replay page,
lower bounds in the recovered summary), spatial read counts and the model column of the comparison table.
Offline, no simulator, no model."""
import builtins
import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))

FULL = {'grip_state': 'holding', 'lift_requested_m': .1, 'lift_achieved_m': .0995, 'finger_sum_m': .0565, 'holding_estimate': True}


def _run(tmp_path, *, returned=None, rounds=2, attempts='all', prompt=True):
    """A run whose round 0 has a program (observe, grasp) and a direct grasp; ``returned`` is what the program returned."""
    run = tmp_path / 't' / 'formal-x'
    for folder in ('public/history', 'program-runs/p0', 'receipts', 'ledger/texts'): (run / folder).mkdir(parents=True)
    (run / 'config.json').write_text(json.dumps({'task': 't', 'layout_id': 1, 'robot': 'b601'}))
    (run / 'task-instruction.json').write_text(json.dumps({'instruction': 'stack'}))
    (run / 'program-runs/p0/record.json').write_text(json.dumps({'calls': [{'name': 'observe', 'arguments': {}, 'result': {}},
                                                                           {'name': 'grasp_and_verify', 'arguments': {'arm': 'left'}, 'result': FULL}]}))
    program = {'program_id': 'p0', 'termination': 'completed', 'calls': [{'tool': 'observe'}, {'tool': 'grasp_and_verify', 'grip_state': 'holding'}]}
    if returned is not None: program['result'] = returned
    results = [{'name': 'run_program', 'arguments': {'source': 'x'}, 'result': program}, {'name': 'grasp_and_verify', 'arguments': {'arm': 'right'}, 'result': FULL}]
    for n in range(rounds):
        (run / f'public/history/round-{n:04d}.json').write_text(json.dumps({'round': n, 'report': {'observation': 'o'}, 'tool_results': results if n == 0 else []}))
    if prompt and rounds > 1:
        body = json.dumps({'round': 1, 'previous_tool_results': results}).encode(); digest = hashlib.sha256(body).hexdigest()
        (run / 'ledger/texts' / f'{digest}.txt').write_bytes(body)
        (run / 'ledger/round-0001.json').write_text(json.dumps({'host_input': {'prompt': {'sha256': digest, 'file': f'texts/{digest}.txt'}}}))
    if attempts == 'all': (run / 'model-attempts.json').write_text(json.dumps({'rounds_started': list(range(rounds))}))
    elif attempts == 'one_more': (run / 'model-attempts.json').write_text(json.dumps({'rounds_started': list(range(rounds + 1))}))
    (run / 'private-cli-home').mkdir(); (run / 'private-tool-calls.jsonl').write_text('{}\n')
    return run


def _calls(record, level):
    return [c for c in record['execution']['calls'] if c['level'] == level]


# ---- item 11 ---------------------------------------------------------------------------------------------------------------
def test_what_a_program_returned_counts_as_given_to_the_model_with_where_it_was_found(tmp_path):
    import experience_records as er, experience_cards as ec
    run = _run(tmp_path, returned=[{'observed': True}, {'grip_state': 'holding', 'lift_achieved_m': .0995, 'finger_sum_m': .0565}])
    record = er.build(run, keep_coordinates=True)[0][0]
    grasp = _calls(record, 'in_program')[1]
    assert grasp['to_model']['state'] == 'sent' and 'sha256 checked' in grasp['to_model']['evidence']
    assert grasp['model_received'] == {'grip_state': 'holding'}
    assert set(grasp['returned_by_program']) == {'lift_achieved_m', 'finger_sum_m'}
    assert grasp['returned_by_program']['lift_achieved_m']['found_at'] == 'ledger/round-0001.json prompt previous_tool_results[0].result.result[1].lift_achieved_m'
    seen = next(m for m in record['effect']['measured_on_the_spot'] if m['level'] == 'in_program' and m['tool'] == 'grasp_and_verify')
    assert seen['lift_achieved_m'] == .0995 and seen['finger_sum_m'] == .0565
    only = record['effect']['measured_inside_programs']['items'][0]
    assert 'lift_achieved_m' not in only and 'finger_sum_m' not in only and only['holding_estimate'] is True
    line = next(l for l in ec.block(record).splitlines() if 'grasp_and_verify (in_program)' in l)
    assert 'returned by its own program' in line and '0.0995' in line.split('NOT given')[0] and '0.0995' not in line.split('NOT given')[1]
    assert '程序在自己的返回结果里交给模型' in er.markdown([record], {'rounds': 1, 'receipts': 0, 'receipts_not_linked': 0})


def test_without_the_recorded_prompt_the_history_record_of_the_return_is_used(tmp_path):
    import experience_records as er
    run = _run(tmp_path, returned={'log_line': 'lift_achieved_m=0.0995 ok'}, prompt=False)
    grasp = _calls(er.build(run, keep_coordinates=True)[0][0], 'in_program')[1]
    assert grasp['to_model']['state'] == 'sent' and 'public/history/round-0001.json' in grasp['to_model']['evidence']
    assert grasp['returned_by_program']['lift_achieved_m']['found_at'].startswith('public/history/round-0000.json tool_results[0].result.result.log_line')


def test_results_of_the_last_round_were_never_sent_to_the_model(tmp_path):
    import experience_records as er, experience_cards as ec
    records, _ = er.build(_run(tmp_path, rounds=1, prompt=False), keep_coordinates=True); record = records[0]
    top, inside = _calls(record, 'top'), _calls(record, 'in_program')
    assert [c['from'] for c in top] == ['after_last_model_input'] * 2 and all(c['to_model']['state'] == 'not_sent' for c in top + inside)
    assert [c['from'] for c in inside] == ['seen_by_program'] * 2                       # the program did receive them
    assert inside[1]['model_received'] is None and inside[1]['model_line_prepared'] == {'grip_state': 'holding'}
    assert record['effect']['measured_on_the_spot'] == []
    after = record['effect']['measured_after_last_model_input']
    assert after['from'] == 'after_last_model_input' and {(m['tool'], m['level']) for m in after['items']} == {('grasp_and_verify', 'in_program'), ('run_program', 'top'), ('grasp_and_verify', 'top')}
    text = ec.block(record)
    assert 'model was given' not in text and text.count("produced after the model's last input; never sent to the model") == 4
    assert '没有交给任何模型' in er.markdown(records, {'rounds': 1, 'receipts': 0, 'receipts_not_linked': 0})


def test_a_round_started_without_a_reply_still_received_the_feedback_and_no_record_is_not_known(tmp_path):
    import experience_records as er
    sent = er.build(_run(tmp_path / 'a', rounds=1, prompt=False, attempts='one_more'), keep_coordinates=True)[0][0]
    assert all(c['to_model']['state'] == 'sent' for c in sent['execution']['calls']) and 'round 1 was started' in sent['execution']['calls'][0]['to_model']['evidence']
    unknown = er.build(_run(tmp_path / 'b', rounds=1, prompt=False, attempts=None), keep_coordinates=True)[0][0]
    assert {c['to_model']['state'] for c in unknown['execution']['calls']} == {'not_known'}
    assert [c['from'] for c in _calls(unknown, 'top')] == ['delivery_not_known'] * 2 and unknown['effect']['measured_delivery_not_known']['items']


def test_the_records_still_open_no_private_file(tmp_path, monkeypatch):
    import experience_records as er
    run = _run(tmp_path, returned={'lift_achieved_m': .0995}); opened = []
    for method in ('read_text', 'read_bytes'):
        real = getattr(Path, method)
        monkeypatch.setattr(Path, method, lambda self, *a, _real=real, **k: (opened.append(str(self)), _real(self, *a, **k))[1])
    real_open = builtins.open
    monkeypatch.setattr(builtins, 'open', lambda path, *a, **k: (opened.append(str(path)), real_open(path, *a, **k))[1])
    er.build(run)
    inside = [str(Path(p).relative_to(run)) for p in opened if str(p).startswith(str(run))]
    assert any(p.startswith('ledger/texts/') for p in inside) and 'model-attempts.json' in inside
    assert not any(part.startswith('private') for p in inside for part in Path(p).parts)


# ---- item 03 ---------------------------------------------------------------------------------------------------------------
def test_recovered_summary_marks_a_sum_with_missing_numbers_as_a_lower_bound(tmp_path):
    import run_ledger as L
    run = tmp_path / 'formal-r'; (run / 'calls').mkdir(parents=True)
    full = lambda i: {'input_tokens': i, 'cached_input_tokens': 0, 'output_tokens': 10, 'reasoning_tokens': 0, 'total_tokens': i + 10}
    (run / 'calls/000.json').write_text(json.dumps({'message': {'usage': {'requests_attempted': 2, 'requests': [full(100), full(200)],
        'known_totals': full(300) | {'output_tokens': 20, 'total_tokens': 320}, 'complete_by_field': {f: True for f in L.TOKEN_FIELDS}}}}))
    gap = {'output_tokens': 5}                                   # the provider returned no input count for this request
    (run / 'calls/001.json').write_text(json.dumps({'message': {'usage': {'requests_attempted': 2, 'requests': [full(50), gap],
        'known_totals': {'input_tokens': 50, 'output_tokens': 15}, 'complete_by_field': {'input_tokens': False, 'output_tokens': True}}}}))
    totals = L.summary_from_call_records(run)['totals']
    assert totals['tokens_by_field']['input_tokens'] == {'known_sum': 350, 'lower_bound': True, 'requests_without_the_field': 1, 'calls_with_a_gap': 1}
    assert totals['tokens_by_field']['output_tokens'] == {'known_sum': 35, 'lower_bound': False, 'requests_without_the_field': 0, 'calls_with_a_gap': 0}
    assert totals['tokens']['input_tokens'] == 'unknown' and totals['tokens']['known_sum']['input_tokens'] == 350 and totals['tokens']['output_tokens'] == 35
    assert totals['tokens_are_lower_bound'] is True


def test_replay_header_shows_the_whole_task_run_when_the_ledger_has_it(tmp_path):
    import run_replay as R
    run = tmp_path / 'formal-w'; (run / 'ledger').mkdir(parents=True)
    (run / 'ledger/index.json').write_text(json.dumps({'totals': {'whole_task_run': {'model_calls': 39, 'model_calls_without_a_round': 2, 'requests': 81,
                                                                                     'tokens': {'total_tokens': 10_592_627}}}}))
    text = R.token_cost(run, 'token 合计 9,587,220', 9_587_220)
    assert text.startswith('token 合计 10,592,627') and '整次任务运行' in text and '其中已返回的轮次 9,587,220' in text and '2 次没有成为一轮' in text
    (run / 'ledger/index.json').write_text(json.dumps({'totals': {'tokens': {'total_tokens': 9_587_220}}}))
    (run / 'model-attempts.json').write_text(json.dumps({'model_calls_started': 38, 'model_calls_returned': 37}))
    text = R.token_cost(run, 'token 合计 9,587,220', 9_587_220)
    assert text.startswith('token 合计 9,587,220') and '只算已返回的轮次' in text and '开始 38 次、返回 37 次' in text


# ---- spatial read counts and the model column ------------------------------------------------------------------------------
def _table_run(tmp_path, name, rows, model=None, switches=None):
    run = tmp_path / name; run.mkdir(parents=True)
    (run / 'config.json').write_text(json.dumps({'task': 't', 'layout_id': 36, 'model_backends': 'disabled', 'privileged_scene_info': True,
                                                 'scene_truth_todos': True, **(switches or {})}))
    if model: (run / 'request.json').write_text(json.dumps({'model': model}))
    (run / 'private-tool-calls.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return run


def test_spatial_reads_count_successful_calls_and_keep_refusals_apart(tmp_path):
    import comparison_table as ct
    rows = [{'tool': 'scene_read_all', 'status': 'ok', 'result': {'objects': [{'label': 'sample'}]}},          # Codex control: a full query
            {'tool': 'scene_read', 'status': 'ValueError', 'result': {'raised': 'ValueError'}},                 # and a refused short one
            {'tool': 'scene_truth', 'status': 'ok', 'result': {'success': False, 'code': 'unknown_labels'}},   # refused as a result
            {'tool': 'scene_truth', 'status': 'ok', 'result': {'objects': []}},
            {'tool': 'scene_truth_todos', 'status': 'ok', 'result': {'files': []}},
            {'tool': 'mark_point', 'status': 'ok', 'result': {'point': 1}}, {'tool': 'align_plan', 'status': 'SchemaViolation', 'result': {'raised': 'SchemaViolation'}}]
    tools = ct.row(_table_run(tmp_path, 'formal-a', rows))['tools']
    assert (tools['scene_read'], tools['scene_read_all'], tools['depth_tools']) == (1, 2, 1)
    assert tools['spatial_refused_or_failed'] == {'scene_read': 2, 'scene_read_all': 0, 'depth_tools': 1}
    assert tools['read_counts_source'] == 'private-tool-calls.jsonl'
    assert 'scene_read_all' in ct.markdown([ct.row(_table_run(tmp_path, 'formal-b', rows))]).splitlines()[0]


def test_old_runs_are_counted_from_the_timing_log_and_say_so(tmp_path):
    import comparison_table as ct
    run = tmp_path / 'formal-old'; run.mkdir(); (run / 'config.json').write_text(json.dumps({'task': 't'}))
    (run / 'private-tool-timing.jsonl').write_text(json.dumps({'tool': 'scene_truth_todos', 'status': 'ok'}) + '\n' + json.dumps({'tool': 'scene_truth', 'status': 'ValueError'}) + '\n')
    tools = ct.row(run)['tools']
    assert (tools['scene_read'], tools['scene_read_all'], tools['spatial_refused_or_failed']['scene_read']) == (0, 1, 1)
    assert tools['read_counts_source'].startswith('private-tool-timing.jsonl (status only')


def test_runs_with_different_models_are_not_one_group(tmp_path):
    import comparison_table as ct
    # Codex example (host/model-in-comparison.json): arrange_largest_number layout 29, full information, three models
    rows = {m: ct.row(_table_run(tmp_path, f'formal-{n}', [], model=m)) for n, m in enumerate(('deepseek-flash', 'gpt-6.1-terra', 'gpt-6-astra'))}
    rows[None] = ct.row(_table_run(tmp_path, 'formal-none', []))
    assert rows['gpt-6-astra']['group'] == rows[None]['group'] == 'full information'                    # default-model names unchanged
    assert rows[None]['model'] == 'gpt-6-astra' and rows[None]['model_source'].startswith('default')
    assert len({r['group'] for r in rows.values()}) == 3 and rows['deepseek-flash']['group'] == 'full information, model deepseek-flash'
    table = ct.markdown(list(rows.values()))
    assert '| model |' in table.splitlines()[0] and 'gpt-6.1-terra' in table
