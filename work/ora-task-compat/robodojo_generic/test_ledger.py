"""C-0 offline tests: the complete tool-call record written by TaskTools.invoke, and the run ledger built from a run's records.

Run: PYTHONPATH=$R/ORA:$R/work $R/ora-runtime/robodojo-runtime/env/bin/python -m pytest -q -p no:cacheprovider test_ledger.py
"""
import base64
import hashlib
import json
import sys
import time
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))
import run_ledger as L  # noqa: E402


def _tools(tmp_path, behaviour):
    from formal_tools import TaskTools
    import backend_isaac
    session = types.SimpleNamespace(_clock=lambda: 100); backend_isaac.attach(session)   # T2 step 2: TaskTools.invoke reads time via session.backend
    fake = types.SimpleNamespace(run=tmp_path, session=session,
                                 publisher=types.SimpleNamespace(started=time.monotonic()), _invoke_policy=behaviour)
    return lambda name, arguments: TaskTools.invoke(fake, name, arguments)


def test_every_tool_call_is_recorded_with_arguments_and_result(tmp_path):
    invoke = _tools(tmp_path, lambda name, arguments: {'success': True, 'echo': arguments})
    assert invoke('carry_to', {'arm': 'left', 'target_m': [0.1, 0.2, 0.9]}) == {'success': True, 'echo': {'arm': 'left', 'target_m': [0.1, 0.2, 0.9]}}
    rows = [json.loads(line) for line in (tmp_path / 'private-tool-calls.jsonl').read_text().splitlines()]
    timing = [json.loads(line) for line in (tmp_path / 'private-tool-timing.jsonl').read_text().splitlines()]
    assert len(rows) == len(timing) == 1 and rows[0]['tool'] == timing[0]['tool'] == 'carry_to' and rows[0]['status'] == 'ok'
    assert rows[0]['arguments'] == {'arm': 'left', 'target_m': [0.1, 0.2, 0.9]} and rows[0]['result']['success'] is True
    assert rows[0]['finished_unix_s'] >= rows[0]['started_unix_s'] and set(timing[0]) == {'tool', 'status', 'wall_s', 'sim_s', 'project_s'}


def test_a_refused_tool_call_is_recorded_and_still_raises(tmp_path):
    def refuse(name, arguments):
        error = ValueError('tool_disabled'); error.code = 'tool_disabled'; raise error
    with pytest.raises(ValueError): _tools(tmp_path, refuse)('place_plan', {})
    row = json.loads((tmp_path / 'private-tool-calls.jsonl').read_text())
    assert row['status'] == 'ValueError' and row['result'] == {'raised': 'ValueError', 'code': 'tool_disabled', 'message': 'tool_disabled'}


def _audit(run, session, requests, final, started):
    """A minimal audited CLI call in the real layout: events.jsonl + blobs/, one gateway request per entry."""
    folder = run / 'private-cli-audit' / session; (folder / 'blobs').mkdir(parents=True); events = []
    def add(kind, payload, at, **context):
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode(); digest = hashlib.sha256(data).hexdigest()
        (folder / 'blobs' / digest).write_bytes(data)
        events.append({'kind': kind, 'blob': {'sha256': digest, 'bytes': len(data)}, 'context': context, 'time_ns': int(at * 1e9), 'seq': len(events)})
    image = base64.b64encode(b'jpeg-bytes').decode()
    add('native_approved_input', {'model': 'm', 'system': 'MANUAL ' * 200, 'prompt': json.dumps({'round': 0, 'latest_observation': {'observation_id': 'obs-1'},
        'available_tools': [{'name': 'observe'}], 'earlier_rounds': []}), 'images': [{'label': 'rgb.jpg', 'mime_type': 'image/jpeg', 'data_b64': image}], 'output_schema': {}}, started, session=session)
    totals = {field: 0 for field in L.TOKEN_FIELDS}
    for number, (items, output, usage) in enumerate(requests, 1):
        add('native_gateway_received', {'input': items}, started + number, request_number=number, route='/r')
        add('native_response_status', {'status': 200}, started + number + .1, request_number=number)
        stream = 'event: response.created\ndata: {"type":"response.created"}\n\nevent: response.completed\ndata: ' + json.dumps(
            {'type': 'response.completed', 'response': {'id': f'resp{number}', 'status': 'completed', 'output': output}}, separators=(',', ':')) + '\n\n'
        half = len(stream) // 2
        add('native_response_chunk', stream[:half].encode(), started + number + .2, request_number=number, chunk=0)
        add('native_response_chunk', stream[half:].encode(), started + number + .3, request_number=number, chunk=1)
        add('native_stream_terminal', {'done': True}, started + number + .5, request_number=number)
        add('native_token_usage', {**usage, 'request_number': number}, started + number + .6, request_number=number)
        for field in totals: totals[field] += usage.get(field, 0)
    add('native_final_output', final, started + 50, session=session)
    add('native_process_exit', {'returncode': 0}, started + 51, session=session)
    (folder / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events) + '\n')
    usage_file = {'requests_attempted': len(requests), 'known_totals': totals}
    (folder / 'token_usage.json').write_text(json.dumps(usage_file))
    return usage_file


def _run(tmp_path, with_full_tool_log):
    run = tmp_path / 'formal-test'; (run / 'calls').mkdir(parents=True); (run / 'public/history').mkdir(parents=True)
    observation = run / 'public/observations/obs-1'; (observation / 'head').mkdir(parents=True); (observation / 'head/rgb.jpg').write_bytes(b'jpeg-bytes')
    start = 1_000_000.0
    (observation / 'packet.json').write_text(json.dumps({'captured_unix_s': start - 5, 'project_seconds': 1.0}))   # project time 0 = start - 6
    (run / 'config.json').write_text(json.dumps({'task': 't', 'robot': 'b601', 'privileged_scene_info': True, 'harness_release': 'x'}))
    (run / 'request.json').write_text(json.dumps({'model': 'm', 'mode': 'formal'}))
    user = {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'prompt'}, {'type': 'input_image', 'image_url': 'data:image/jpeg;base64,' + base64.b64encode(b'jpeg-bytes').decode()}]}
    call = {'type': 'function_call', 'name': 'exec_command', 'call_id': 'c1', 'arguments': json.dumps({'cmd': 'cat /observations/latest.json /work/notes.md'})}
    answer = {'type': 'function_call_output', 'call_id': 'c1', 'output': 'Output:\n' + 'x' * 1000}
    reasoning = {'type': 'reasoning', 'content': [{'type': 'reasoning_text', 'text': 'think'}], 'encrypted_content': 'e'}
    reply = {'report': {'judgement': 'j'}, 'tool_calls': [{'name': 'run_program', 'arguments': '{}'}, {'name': 'move_pose', 'arguments': '{}'}, {'name': 'observe', 'arguments': '{}'}]}
    message = {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': json.dumps(reply)}]}
    usage = _audit(run, 's0', [([user], [reasoning, call], {'input_tokens': 100, 'cached_input_tokens': 0, 'output_tokens': 10, 'reasoning_tokens': 4, 'total_tokens': 110}),
                               ([user, reasoning, call, answer], [message], {'input_tokens': 150, 'cached_input_tokens': 100, 'output_tokens': 20, 'total_tokens': 170})], reply, start)
    (run / 'calls/000.json').write_text(json.dumps({'output': reply, 'message': {'audit_session': 's0', 'usage': usage,
        'call_timing': {'started_at': '1970-01-12T13:46:40+00:00', 'finished_at': '1970-01-12T13:47:31+00:00', 'elapsed_seconds': 51.0}}}))
    (run / 'public/history/round-0000.json').write_text(json.dumps({'round': 0, 'report': reply['report'], 'tool_results': [
        {'name': 'run_program', 'arguments': {'source': 'p'}, 'result': {'termination': 'completed'}},
        {'name': 'move_pose', 'arguments': {}, 'result': {'success': False}},
        {'name': 'observe', 'arguments': {}, 'result': {'skipped': True}}]}))
    rows = [('carry_to', 60), ('scene_truth', 61), ('run_program', 62), ('move_pose', 63)]
    (run / 'private-tool-timing.jsonl').write_text(''.join(json.dumps({'tool': tool, 'status': 'ok', 'wall_s': .5, 'sim_s': 0., 'project_s': at + 6}) + '\n' for tool, at in rows))
    (run / 'private-tool-events.jsonl').write_text(json.dumps({'type': 'tool_result', 'tool': 'move_pose', 'arguments': {'a': 1}, 'result': {'r': 2}, 'started': start + 62.5, 'finished': start + 63.0}) + '\n')
    if with_full_tool_log:
        (run / 'private-tool-calls.jsonl').write_text(''.join(json.dumps({'tool': tool, 'status': 'ok', 'arguments': {'n': tool}, 'result': {'ok': tool},
            'started_unix_s': start + at - .5, 'finished_unix_s': start + at, 'wall_s': .5, 'sim_s': 0.}) + '\n' for tool, at in rows))
    return run


def test_ledger_joins_requests_commands_tokens_and_tools(tmp_path):
    run = _run(tmp_path, with_full_tool_log=False); index = L.build(run)
    assert all(index['checks'].values()), index['checks']
    assert index['information_mode'] == 'sim_direct_read' and index['memory'] == {'single_run_memory_hindsight': False, 'todos_run_memory_hindsight': False}
    totals = index['totals']
    assert (totals['rounds'], totals['requests'], totals['commands'], totals['tools_requested'], totals['tools_executed'], totals['tools_skipped_by_host']) == (1, 2, 1, 3, 2, 1)
    assert totals['tokens']['input_tokens'] == 250 and totals['tokens']['cached_input_tokens'] == 100
    assert totals['tokens']['reasoning_tokens'] == 'unknown'          # the second request did not report it: never filled with 0
    assert totals['tokens']['known_sum']['reasoning_tokens'] == 4 and totals['tokens']['rows_without_numbers'] == 1
    record = json.loads((run / 'ledger/round-0000.json').read_text())
    assert record['host_input']['images'][0]['observation_file'] == '/observations/obs-1/head/rgb.jpg'
    assert record['host_input']['system']['file'].startswith('texts/') and (run / 'ledger' / record['host_input']['system']['file']).read_text().startswith('MANUAL')
    assert [len(r['received_new']) for r in record['requests']] == [1, 3] and record['requests'][1]['earlier_context_rewritten'] is False
    command = record['commands'][0]
    assert command['command'] == 'cat /observations/latest.json /work/notes.md' and command['paths_mentioned'] == ['/observations/latest.json', '/work/notes.md']
    assert command['output']['chars'] == 1008 and command['output_delivered_in_request'] == 2
    assert record['reasoning'] == {'items': 1, 'with_readable_text': 1, 'encrypted_only': 0}
    assert [(row['tool'], row['level']) for row in record['host_tool_log']] == [('carry_to', 'inside_program'), ('scene_truth', 'inside_program'), ('run_program', 'top'), ('move_pose', 'top')]
    # older runs: calls a program made to harness tools have a name and timing only
    assert totals['host_tool_calls_without_recorded_arguments_and_result'] == 2 and record['host_tool_log'][3]['arguments'] == {'a': 1}
    assert record['tools_executed'][2]['run_by_host'] is False
    assert record['continues_previous_round'] is False and record['first_request_cached_share'] == 0.0     # first round: nothing to continue


def test_ledger_uses_the_complete_tool_record_when_the_run_has_one(tmp_path):
    run = _run(tmp_path, with_full_tool_log=True); index = L.build(run)
    assert all(index['checks'].values()) and index['totals']['host_tool_calls_without_recorded_arguments_and_result'] == 0
    record = json.loads((run / 'ledger/round-0000.json').read_text())
    assert record['host_tool_log'][0]['arguments'] == {'n': 'carry_to'} and record['host_tool_log'][0]['level'] == 'inside_program'


def test_a_rewritten_context_is_flagged(tmp_path):
    run = _run(tmp_path, with_full_tool_log=True)
    folder = run / 'private-cli-audit/s0'; events = [json.loads(line) for line in (folder / 'events.jsonl').read_text().splitlines()]
    second = [e for e in events if e['kind'] == 'native_gateway_received'][1]
    data = json.dumps({'input': [{'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'summary of earlier turns'}]}]}).encode()
    second['blob'] = {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}; (folder / 'blobs' / second['blob']['sha256']).write_bytes(data)
    (folder / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events) + '\n')
    index = L.build(run, write=False)
    assert index['rounds'][0]['earlier_context_rewritten'] is True


def test_a_resumed_conversation_with_null_keys_added_still_counts_as_continued(tmp_path):
    # v0.4.20: on resume the CLI writes reasoning items with "content": null; id and encrypted content are unchanged.
    inside = {'type': 'reasoning', 'id': 'rs_1', 'summary': [], 'encrypted_content': 'e'}
    assert L.mark(inside) == L.mark({**inside, 'content': None})
    assert L.mark(inside) != L.mark({**inside, 'encrypted_content': 'other'}) and L.mark(inside) != L.mark({**inside, 'content': []})
    run = _run(tmp_path, with_full_tool_log=True)
    first = json.loads((run / 'calls/000.json').read_text())
    user = {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'prompt'}, {'type': 'input_image', 'image_url': 'data:image/jpeg;base64,' + base64.b64encode(b'jpeg-bytes').decode()}]}
    call = {'type': 'function_call', 'name': 'exec_command', 'call_id': 'c1', 'arguments': json.dumps({'cmd': 'cat /observations/latest.json /work/notes.md'})}
    answer = {'type': 'function_call_output', 'call_id': 'c1', 'output': 'Output:\n' + 'x' * 1000}
    reasoning = {'type': 'reasoning', 'content': [{'type': 'reasoning_text', 'text': 'think'}], 'encrypted_content': 'e'}
    resumed = [user, {**reasoning, 'summary': None}, call, answer, {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'next round'}]}]
    usage = _audit(run, 's1', [(resumed, [], {'input_tokens': 200, 'cached_input_tokens': 150, 'output_tokens': 5, 'total_tokens': 205})], first['output'], 1_000_100.0)
    (run / 'calls/001.json').write_text(json.dumps({'output': first['output'], 'message': {'audit_session': 's1', 'usage': usage, 'call_timing': first['message']['call_timing']}}))
    (run / 'public/history/round-0001.json').write_text(json.dumps({'round': 1, 'report': {}, 'tool_results': []}))
    index = L.build(run, write=False)
    assert [r['continues_previous_round'] for r in index['rounds']] == [False, True], index['rounds'][1]


def test_a_request_without_any_response_is_named_with_the_time_waited(tmp_path):
    # v0.4.20 (sensor-memory-A): one request got no response for about 16 minutes before the CLI sent the next one.
    run = _run(tmp_path, with_full_tool_log=True)
    folder = run / 'private-cli-audit/s0'; events = [json.loads(line) for line in (folder / 'events.jsonl').read_text().splitlines()]
    kept = [e for e in events if not (e['context'].get('request_number') == 1 and e['kind'] != 'native_gateway_received')]
    L.put(folder / 'events.jsonl', '\n'.join(json.dumps(e) for e in kept) + '\n')      # shorter than before: replace the file whole
    index = L.build(run, write=False); row = index['rounds'][0]
    assert row['requests_without_response'] == {'count': 1, 'waited_s': 1.0}, row['requests_without_response']
    assert index['totals']['requests_without_response'] == 1 and index['totals']['seconds_waited_on_requests_without_response'] == 1.0


def test_ledger_files_are_replaced_whole(tmp_path):
    target = tmp_path / 'index.json'; target.write_text('x' * 500)
    L.put(target, '{"a": 1}')
    assert target.read_text() == '{"a": 1}' and not (tmp_path / 'index.json.tmp').exists()
