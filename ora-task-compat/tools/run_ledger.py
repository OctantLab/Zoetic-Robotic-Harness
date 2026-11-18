"""Per-round ledger of one finished task run (check-list item C-0, module M13). Host only; read-only on the run's records.

Usage: run_ledger.py <run directory> [--out DIR] [--check-only] [--summary-from-calls]
Exit: 0 built and every check true; 2 built, a check is false; 3 not built: the audit stream is not in the run folder
(a slimmed run), nothing written and an existing ledger kept.

A task run already records everything the model received and produced, but in four places: the hash-chained audit of each
CLI call (private-cli-audit/<session>/), the round history (public/history/round-*.json), the call records (calls/NNN.json)
and the tool timing log. This tool joins them into one file per round of analysis and execution:

  <run>/ledger/index.json        run level: configuration, totals, the list of rounds, checks, what is not recorded
  <run>/ledger/round-NNNN.json   one round: what the host sent, every single request (what was new in its input, what the
                                 model produced, commands and their outputs, time, tokens), the reply, the tools the host ran
  <run>/ledger/texts/<sha256>.txt  long texts stored once and referenced by hash (manual, prompt, command outputs)

Nothing here changes what a model sees, and nothing is estimated: token numbers are the provider's; a number the provider
did not return is written as "unknown", never 0. Images are referenced by hash (and by the observation file with the same
hash when there is one), not copied.
"""
import base64
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

INLINE_CHARS = 600
TOKEN_FIELDS = ('input_tokens', 'cached_input_tokens', 'output_tokens', 'reasoning_tokens', 'total_tokens')
PUBLIC_PATH = re.compile(r'/(?:observations|task|robot|calibration|history|work|memory|experience)(?:/[\w.\-:@+]+)*')
sha = lambda data: hashlib.sha256(data).hexdigest()


def load(path, default=None):
    try: return json.loads(Path(path).read_text())
    except Exception: return default


def jsonl(path):
    try: return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    except Exception: return []


class Texts:
    """Long texts are written once under texts/ and referenced by hash."""

    def __init__(self, folder, write=True): self.folder, self.write, self.stored = Path(folder), write, {}

    def ref(self, text):
        if text is None: return None
        text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
        data = text.encode(); digest = sha(data)
        if len(text) <= INLINE_CHARS: return {'chars': len(text), 'sha256': digest, 'text': text}
        if digest not in self.stored:
            self.stored[digest] = len(data)
            if self.write:
                self.folder.mkdir(parents=True, exist_ok=True); (self.folder / f'{digest}.txt').write_bytes(data)
        return {'chars': len(text), 'sha256': digest, 'file': f'texts/{digest}.txt', 'preview': text[:200]}


def event_lines(path):
    """(events, unreadable): every line of an audit stream that parses, and how many did not.

    v0.4.50 (Codex review of v0.4.49, item 02): jsonl() gives [] as soon as one line does not parse. A stream whose last
    line was cut off while being written (15 complete lines, 2 requests) was therefore read as no events at all, and the
    ledger built from it said 0 requests. The complete lines are kept and the damage is counted."""
    events = []; unreadable = 0
    try: lines = Path(path).read_text(errors='replace').splitlines()
    except Exception: return [], 0
    for line in lines:
        if not line.strip(): continue
        try: item = json.loads(line)
        except Exception: unreadable += 1; continue
        if isinstance(item, dict): events.append(item)
        else: unreadable += 1
    return events, unreadable


class Session:
    """One audited CLI call: events in order, blobs by hash."""

    def __init__(self, folder):
        self.folder = Path(folder); self.events, self.unreadable_lines = event_lines(self.folder / 'events.jsonl')

    def blob(self, event): return (self.folder / 'blobs' / event['blob']['sha256']).read_bytes()

    def first(self, kind):
        event = next((e for e in self.events if e['kind'] == kind), None)
        return None if event is None else self.blob(event)

    def by_request(self, kind):
        out = {}
        for event in self.events:
            if event['kind'] == kind: out.setdefault(event['context'].get('request_number'), []).append(event)
        return out


def image_ref(part, observation_images):
    url = part.get('image_url') or ''
    url = url.get('url', '') if isinstance(url, dict) else url
    if url.startswith('data:') and ',' in url:
        data = base64.b64decode(url.split(',', 1)[1]); digest = sha(data)
        return {'kind': 'image', 'bytes': len(data), 'sha256': digest, 'observation_file': observation_images.get(digest)}
    return {'kind': 'image', 'reference': url[:200]}


def view(item, texts, observation_images):
    """Compact, complete description of one item of a request's input or of a response's output."""
    kind = item.get('type') or 'message'; out = {'type': kind}
    if item.get('role'): out['role'] = item['role']
    for key in ('name', 'call_id', 'status'):
        if item.get(key) is not None: out[key] = item[key]
    content = item.get('content')
    if kind == 'reasoning':
        readable = [part.get('text', '') for part in (content or []) + (item.get('summary') or []) if isinstance(part, dict) and part.get('text')]
        out['readable_text'] = [texts.ref(text) for text in readable]
        out['encrypted_content_present'] = bool(item.get('encrypted_content'))
        return out
    if isinstance(content, list):
        out['parts'] = [image_ref(part, observation_images) if part.get('type') in ('input_image', 'image_url') else
                        {'kind': part.get('type', 'text'), **(texts.ref(part.get('text', '')) or {})} for part in content if isinstance(part, dict)]
    elif isinstance(content, str): out['parts'] = [{'kind': 'text', **texts.ref(content)}]
    if kind in ('custom_tool_call', 'function_call'):
        raw = item.get('input') if kind == 'custom_tool_call' else item.get('arguments')
        out['input'] = texts.ref(raw or ''); out['command'] = command_text(raw)
        out['paths_mentioned'] = sorted(set(PUBLIC_PATH.findall(out['command'] or raw or '')))
    if kind in ('custom_tool_call_output', 'function_call_output'):
        value = item.get('output'); parts = value if isinstance(value, list) else [{'type': 'input_text', 'text': value if isinstance(value, str) else json.dumps(value)}]
        text = ''.join(part.get('text', '') for part in parts if isinstance(part, dict) and part.get('type') != 'input_image')
        out['output'] = texts.ref(text)
        images = [image_ref(part, observation_images) for part in parts if isinstance(part, dict) and part.get('type') == 'input_image']
        if images: out['images'] = images
    if kind == 'additional_tools': out['tools'] = texts.ref(json.dumps(item.get('tools'), ensure_ascii=False))
    return out


def command_text(raw):
    """The shell command inside a CLI tool call, when it can be read out; otherwise None (the raw input is kept anyway)."""
    if not raw: return None
    try:
        value = json.loads(raw)
        if isinstance(value, dict) and isinstance(value.get('cmd'), (str, list)): return value['cmd'] if isinstance(value['cmd'], str) else ' '.join(value['cmd'])
    except Exception: pass
    match = re.search(r'cmd\s*:\s*("(?:[^"\\]|\\.)*")', raw)
    if match:
        try: return json.loads(match.group(1))
        except Exception: return None
    return None


def completed_response(chunks):
    """The provider's final response object from the streamed chunks (output items and status), or None."""
    # The final event sits at the end of the stream: read chunks backwards until it is complete (a reply can have >10,000 chunks).
    tail = []; marker = b'event: response.'
    for chunk in reversed(chunks):
        tail.append(chunk() if callable(chunk) else chunk)
        joined = b''.join(reversed(tail))
        if any(marker + kind in joined for kind in (b'completed', b'failed', b'incomplete')): break
    stream = b''.join(reversed(tail)).decode('utf-8', 'replace'); found = None
    for line in stream.split('\n'):
        if not line.startswith('data: ') or '"response.' not in line[:80]: continue
        if any(f'"type":"response.{kind}"' in line[:60] or f'"type": "response.{kind}"' in line[:60] for kind in ('completed', 'failed', 'incomplete')):
            try: found = json.loads(line[6:]).get('response')
            except Exception: pass
    return found


def tokens(usage):
    usage = usage or {}
    return {field: (usage[field] if isinstance(usage.get(field), (int, float)) else 'unknown') for field in TOKEN_FIELDS}


def summary_tokens(usage):
    """Tokens of one model call from its own summary (token_usage.json, or usage in calls/NNN.json).

    v0.4.50 (Codex review of v0.4.49, item 03): the summary says per field whether every request reported it
    (complete_by_field). Where it did not, known_totals is a lower bound: the field is written 'unknown' with the known
    part beside it, in the shape add_tokens() already carries (known_sum, rows_without_numbers)."""
    usage = usage or {}; known = usage.get('known_totals') or {}; complete = usage.get('complete_by_field')
    row = tokens(known)
    if not isinstance(complete, dict): return row
    partial = [f for f in TOKEN_FIELDS if complete.get(f) is False]
    if partial:
        row['known_sum'] = {f: (known[f] if isinstance(known.get(f), (int, float)) else 0) for f in TOKEN_FIELDS}
        row['rows_without_numbers'] = 1
        for f in partial: row[f] = 'unknown'
    return row


def add_tokens(rows):
    """Sum per field. A field is 'unknown' as soon as one row did not report it; the sum of the rows that did is kept
    beside it (known_sum, with the number of rows it leaves out), so a single failed request does not hide the rest."""
    total = {}; known = {}
    for field in TOKEN_FIELDS:
        values = [row.get(field, 'unknown') for row in rows]
        numbers = [v for v in values if isinstance(v, (int, float))]
        total[field] = sum(numbers) if len(numbers) == len(values) else 'unknown'      # no rows: nothing was sent, 0
        # a row that is itself a sum with gaps (a round) contributes what it knows
        known[field] = sum(numbers) + sum(row['known_sum'][field] for row in rows if not isinstance(row.get(field), (int, float)) and 'known_sum' in row)
    missing = sum(row.get('rows_without_numbers', 0 if all(isinstance(row.get(f), (int, float)) for f in TOKEN_FIELDS) else 1) for row in rows)
    if missing: total['known_sum'] = known; total['rows_without_numbers'] = missing
    return total


def mark(item):
    """Identity of one conversation item for the "same conversation continued" comparison.

    Keys whose value is null are left out (v0.4.20): when the CLI resumes a conversation it writes reasoning items with
    "content": null, while inside the round that produced them the key is absent; id and encrypted content are the same.
    The strict comparison called that a rewrite in about half the rounds of the memory-on task runs of sensor-memory-A.
    """
    if isinstance(item, dict): item = {key: value for key, value in item.items() if value is not None}
    return sha(json.dumps(item, sort_keys=True).encode())


def put(path, text):
    """Write through a temporary file and rename: the data container's mount does not shorten an existing file on rewrite."""
    # v0.4.35 (Codex review 2026-11-16, R02): the folder used to be made only inside the loop over finished rounds, so a task
    # run whose first model call failed (no round at all) could not write its index and ended with no ledger.
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp'); temporary.write_text(text); os.replace(temporary, path)


def round_record(run, index, call, texts, observation_images):
    message = call.get('message', {}); session_id = message.get('audit_session')
    session = Session(run / 'private-cli-audit' / str(session_id))
    record = {'schema': 'zoetic.ledger.round.v1', 'round': index, 'audit_session': session_id, 'call': message.get('call_timing')}
    approved = json.loads(session.first('native_approved_input') or b'{}')
    prompt = approved.get('prompt'); body = None
    try: body = json.loads(prompt) if isinstance(prompt, str) else None
    except Exception: body = None
    images = []
    for image in approved.get('images') or []:
        data = base64.b64decode(image.get('data_b64', '')); digest = sha(data)
        images.append({'label': image.get('label'), 'mime_type': image.get('mime_type'), 'bytes': len(data), 'sha256': digest,
                       'observation_file': observation_images.get(digest)})
    record['host_input'] = {'model': approved.get('model'), 'episode_id': approved.get('episode_id'),
        'system': texts.ref(approved.get('system')), 'prompt': texts.ref(prompt), 'images': images,
        'output_schema_sha256': sha(json.dumps(approved.get('output_schema'), sort_keys=True).encode()),
        'other_fields': sorted(set(approved) - {'model', 'episode_id', 'system', 'prompt', 'images', 'output_schema'}),
        'prompt_fields': None if not isinstance(body, dict) else {
            'round': body.get('round'), 'observation_id': (body.get('latest_observation') or {}).get('observation_id'),
            'run_status': body.get('run_status'), 'earlier_rounds_listed': len(body.get('earlier_rounds') or []),
            'previous_tool_results': [entry.get('name') for entry in body.get('previous_tool_results') or []],
            'tools_offered': [tool.get('name') for tool in body.get('available_tools') or []]}}
    received = session.by_request('native_gateway_received'); usage = session.by_request('native_token_usage')
    status = session.by_request('native_response_status'); terminal = session.by_request('native_stream_terminal')
    chunks = session.by_request('native_response_chunk'); headers = session.by_request('native_gateway_request_headers')
    requests, previous, outputs_by_call, thread = [], [], {}, None; first_signatures = None
    for number in sorted(received, key=lambda n: (n is None, n)):
        event = received[number][0]; raw = session.blob(event)
        try: request = json.loads(raw)
        except Exception: request = {}
        items = request.get('input') or request.get('messages') or []
        signatures = [mark(item) for item in items]
        if first_signatures is None: first_signatures = signatures
        rewritten = signatures[:len(previous)] != previous
        new = items if rewritten else items[len(previous):]
        previous = signatures
        for item in new:
            if item.get('type') in ('custom_tool_call_output', 'function_call_output'): outputs_by_call[item.get('call_id')] = number
        response = completed_response([(lambda e=e: session.blob(e)) for e in chunks.get(number, [])])
        produced = [view(item, texts, observation_images) for item in (response or {}).get('output') or []]
        if headers.get(number) and thread is None:
            thread = (json.loads(session.blob(headers[number][0])).get('forwarded') or {}).get('thread-id')
        http = json.loads(session.blob(status[number][0])).get('status') if status.get(number) else 'unknown'
        end = terminal[number][0]['time_ns'] if terminal.get(number) else None
        requests.append({'request_number': number, 'route': event['context'].get('route'), 'started_unix_s': event['time_ns'] / 1e9,
            'duration_s': 'unknown' if end is None else round((end - event['time_ns']) / 1e9, 3), 'http_status': http,
            'response_status': (response or {}).get('status', 'unknown'), 'response_id': (response or {}).get('id'),
            'tokens': tokens(json.loads(session.blob(usage[number][0])) if usage.get(number) else None),
            'request_body': {'sha256': event['blob']['sha256'], 'bytes': event['blob']['bytes'], 'input_items': len(items),
                             'instructions': texts.ref(request.get('instructions')) if request.get('instructions') else None,
                             'tools_declared': len(request.get('tools') or [])},
            'earlier_context_rewritten': bool(rewritten and number != min(n for n in received if n is not None)),
            'received_new': [view(item, texts, observation_images) for item in new], 'produced': produced})
    # v0.4.20: a request with no response on record (none of status, stream end, token count) is named as such, with the time
    # until the CLI's next request (or the end of the call) as the wait; timing comparisons can then leave it out.
    finished = unix(((message.get('call_timing') or {}).get('finished_at')) or '')
    for position, request in enumerate(requests):
        silent = request['http_status'] == 'unknown' and request['response_status'] == 'unknown' and request['duration_s'] == 'unknown'
        request['response_on_record'] = not silent
        if silent:
            following = requests[position + 1]['started_unix_s'] if position + 1 < len(requests) else finished
            request['waited_without_response_s'] = 'unknown' if following is None else round(max(0., following - request['started_unix_s']), 3)
    waits = [request['waited_without_response_s'] for request in requests if not request['response_on_record']]
    record['requests_without_response'] = {'count': len(waits),
        'waited_s': 'unknown' if any(w == 'unknown' for w in waits) else round(sum(waits), 3)}
    record['cli_thread_id'] = thread
    record['_signatures'] = {'first': first_signatures or [], 'last': previous}
    conversation = session.first('native_conversation')
    record['conversation'] = json.loads(conversation) if conversation else None
    record['requests'] = requests
    commands = []
    for request in requests:
        for item in request['produced']:
            if item['type'] in ('custom_tool_call', 'function_call'):
                answered = outputs_by_call.get(item.get('call_id'))
                output = next((entry.get('output') for later in requests if later['request_number'] == answered
                               for entry in later['received_new'] if entry.get('call_id') == item.get('call_id') and 'output' in entry), None)
                commands.append({'request_number': request['request_number'], 'tool': item.get('name'), 'command': item.get('command'),
                                 'input': item.get('input'), 'paths_mentioned': item.get('paths_mentioned', []), 'output': output,
                                 'output_delivered_in_request': answered})
    record['commands'] = commands
    reasoning = [item for request in requests for item in request['produced'] if item['type'] == 'reasoning']
    record['reasoning'] = {'items': len(reasoning), 'with_readable_text': sum(bool(item['readable_text']) for item in reasoning),
                           'encrypted_only': sum(not item['readable_text'] and item['encrypted_content_present'] for item in reasoning)}
    final = session.first('native_final_output')
    record['reply'] = call.get('output') if call.get('output') is not None else (json.loads(final) if final else None)
    record['process'] = {'exit': json.loads(session.first('native_process_exit') or b'null'),
                         'stderr_bytes': len(session.first('native_cli-stderr_txt') or b'')}
    history = load(run / 'public/history' / f'round-{index:04d}.json', {})
    record['tools_executed'] = [{'name': entry.get('name'), 'arguments': entry.get('arguments'), 'result': entry.get('result')}
                                for entry in history.get('tool_results') or []]
    record['tokens'] = {**add_tokens([request['tokens'] for request in requests]), 'requests': len(requests)}
    audit_usage = load(session.folder / 'token_usage.json', {}); call_usage = message.get('usage') or {}
    known = lambda source: {field: source.get('known_totals', {}).get(field) for field in TOKEN_FIELDS}
    mine = {field: (value if value != 'unknown' else None) for field, value in record['tokens'].items() if field in TOKEN_FIELDS}
    record['audit_stream_unreadable_lines'] = session.unreadable_lines
    record['checks'] = {'every_audit_line_readable': session.unreadable_lines == 0,
                        'requests_equal_audit_count': len(requests) == audit_usage.get('requests_attempted'),
        'tokens_equal_audit_totals': all(mine[f] == known(audit_usage)[f] for f in TOKEN_FIELDS if known(audit_usage)[f] is not None and mine[f] is not None),
        'tokens_equal_call_record': all(mine[f] == known(call_usage)[f] for f in TOKEN_FIELDS if known(call_usage)[f] is not None and mine[f] is not None),
        'every_request_has_final_response': all(request['response_status'] != 'unknown' for request in requests),
        'every_command_has_output': all(command['output'] is not None for command in commands),
        'reply_equals_audited_final_output': (json.loads(final) if final else None) == call.get('output')}
    return record


def unix(stamp):
    from datetime import datetime
    try: return datetime.fromisoformat(stamp).timestamp()
    except Exception: return None


def host_tool_log(run, records):
    """Every tool call the host ran, top-level and inside a model-submitted program, placed in its round by time.

    New runs: private-tool-calls.jsonl has name, arguments, result and times for every call. Older runs only have the timing
    log (every call: name, status, durations) and the ORA tool event log (arguments and results of the atomic tools only);
    for those, calls a program made to other tools carry 'arguments_and_result': 'not_recorded'."""
    full = jsonl(run / 'private-tool-calls.jsonl'); timing = jsonl(run / 'private-tool-timing.jsonl'); events = jsonl(run / 'private-tool-events.jsonl')
    origins = sorted(p['captured_unix_s'] - p['project_seconds'] for p in (load(f, {}) for f in (run / 'public/observations').glob('*/packet.json'))
                     if isinstance(p.get('captured_unix_s'), (int, float)) and isinstance(p.get('project_seconds'), (int, float)))
    origin = origins[len(origins) // 2] if origins else None
    rows = [{'tool': r.get('tool'), 'status': r.get('status'), 'wall_s': r.get('wall_s'), 'sim_s': r.get('sim_s'),
             'finished_unix_s': r.get('finished_unix_s') if full else (None if origin is None else origin + r.get('project_s', 0)),
             **({'arguments': r.get('arguments'), 'result': r.get('result'), 'source': 'private-tool-calls.jsonl'} if full else {})}
            for r in (full or timing)]
    if not full:
        free = list(events)
        for row in rows:
            match = next((e for e in free if e.get('tool') == row['tool'] and row['finished_unix_s'] is not None
                          and abs(e.get('finished', 0) - row['finished_unix_s']) < 1.0), None)
            if match: free.remove(match); row.update(arguments=match.get('arguments'), result=match.get('result'), source='private-tool-events.jsonl')
    starts = [unix((record['call'] or {}).get('started_at')) for record in records]
    placed = {record['round']: [] for record in records}; unplaced = []
    for row in rows:
        stamp = row['finished_unix_s']
        owner = None if stamp is None else next((records[i]['round'] for i in range(len(records) - 1, -1, -1) if starts[i] is not None and starts[i] <= stamp), None)
        (placed[owner] if owner is not None else unplaced).append(row)
    for record in records:
        log = placed[record['round']]; expected = [entry['name'] for entry in record['tools_executed']]; cursor = 0; inside = []
        skipped = lambda i: isinstance(record['tools_executed'][i].get('result'), dict) and record['tools_executed'][i]['result'].get('skipped') is True
        for i in range(len(expected)):
            if skipped(i): record['tools_executed'][i].update(run_by_host=False, timing='not_run (skipped by the host after an earlier failure in this round)')
            else: record['tools_executed'][i]['run_by_host'] = True
        for row in log:
            while cursor < len(expected) and skipped(cursor): cursor += 1
            want = expected[cursor] if cursor < len(expected) else None
            if want is not None and row['tool'] == want:
                row['level'] = 'top'; row['top_index'] = cursor
                for inner in inside: inner['level'] = 'inside_program' if want == 'run_program' else 'unknown'; inner['top_index'] = cursor
                inside = []
                if 'arguments' not in row: row['arguments_and_result'] = 'see tools_executed[%d]' % cursor
                record['tools_executed'][cursor]['timing'] = {k: row[k] for k in ('status', 'wall_s', 'sim_s', 'finished_unix_s')}; cursor += 1
            else: row['level'] = 'pending'; inside.append(row)
        for row in log:
            if row.get('level') == 'pending': row['level'] = 'unknown'
            if 'arguments' not in row and 'arguments_and_result' not in row: row['arguments_and_result'] = 'not_recorded'
        for entry in record['tools_executed']: entry.setdefault('timing', 'unknown')
        record['host_tool_log'] = log
        record['host_tool_log_summary'] = {'calls': len(log), 'top': sum(r['level'] == 'top' for r in log),
            'inside_program': sum(r['level'] == 'inside_program' for r in log), 'level_unknown': sum(r['level'] == 'unknown' for r in log),
            'arguments_and_result_not_recorded': sum(r.get('arguments_and_result') == 'not_recorded' for r in log)}
    return {'rows': len(rows), 'unplaced': len(unplaced), 'source': 'private-tool-calls.jsonl' if full else 'private-tool-timing.jsonl + private-tool-events.jsonl'}


def information_mode(config):
    if config.get('scene_truth_todos'): return 'sim_direct_read_plus_source'
    if config.get('privileged_scene_info'): return 'sim_direct_read'
    return 'sensor_only'


class SourceMissing(RuntimeError):
    """The audit stream a ledger is built from is not in the run folder any more (v0.4.46); nothing was written."""


class WouldLoseRecords(SourceMissing):
    """The ledger just built holds fewer model calls or requests than the one already there (v0.4.50); the old one is kept."""


def ledger_size(index):
    """(model calls, requests known) of a ledger index, old or new layout."""
    index = index or {}; totals = index.get('totals') or {}; whole = totals.get('whole_task_run') or {}
    rounds = index.get('rounds') or []; outside = index.get('model_calls_without_a_round') or []
    calls = whole.get('model_calls') if isinstance(whole.get('model_calls'), int) else len(rounds) + len(outside)
    requests = whole.get('requests_known_sum')
    if not isinstance(requests, int):
        requests = sum(r.get('requests', 0) for r in rounds if isinstance(r.get('requests'), int)) \
                 + sum(u.get('requests_attempted', 0) for u in outside if isinstance(u.get('requests_attempted'), int))
    return calls, requests


def audit_source(run, calls=None):
    """Whether the per-request audit stream of every recorded model call is still in the run folder.

    v0.4.46 (Codex review 2026-11-17, item 02): a run slimmed to the lean tier keeps calls/NNN.json but not
    private-cli-audit/. Building its ledger again then found no request at all and wrote that over the existing ledger:
    the five old ledgers among the 44 slimmed task runs (11, 6, 41, 151 and 211 requests) would each have become 0
    requests, and the command still left with 0."""
    run = Path(run); calls = sorted((run / 'calls').glob('*.json')) if calls is None else calls
    wanted = [str(s) for s in ((load(p, {}) or {}).get('message', {}).get('audit_session') for p in calls) if s]
    gone = [s for s in wanted if not (run / 'private-cli-audit' / s / 'events.jsonl').is_file()]
    slim = load(run / 'slim-record.json', {}) or {}
    if isinstance(slim, list):                     # one entry per slimming pass; the last one says where the run stands
        slim = next((entry for entry in reversed(slim) if isinstance(entry, dict)), {})
    packed = (run / 'private-cli-audit.tar.zst').is_file()
    # v0.4.50 (Codex review of v0.4.49, item 02): a run whose only model call never returned has no calls/NNN.json, so
    # "every recorded call has its stream" was true with nothing to check; with the audit folder archived the build then
    # wrote 0 calls over a ledger that held 1 call and 2 requests, and left with 0. The calls that were started
    # (model-attempts.json, kept by every tier) and the ledger already there are asked as well.
    root = run / 'private-cli-audit'
    on_disk = sum(1 for p in root.iterdir() if p.is_dir() and (p / 'events.jsonl').is_file()) if root.is_dir() else 0
    started = (load(run / 'model-attempts.json', {}) or {}).get('model_calls_started')
    started = started if isinstance(started, int) else None
    before = ledger_size(load(run / 'ledger' / 'index.json')) if (run / 'ledger' / 'index.json').is_file() else None
    # "nothing left" needs a sign that something was there: an archive, a slimming record, or a ledger that holds calls.
    # A fresh run whose first call failed before the CLI wrote anything has none of these and still gets its (empty) ledger.
    taken_away = packed or bool(slim.get('tier')) or bool(before and before[0] > 0)
    nothing_left = on_disk == 0 and taken_away and ((started or 0) > 0 or bool(before and before[0] > 0))
    missing = bool(gone) or nothing_left
    return {'complete': not missing, 'model_calls': len(wanted), 'calls_without_audit_stream': len(gone),
            'model_calls_started': 'unknown' if started is None else started, 'audit_streams_in_run_folder': on_disk,
            'model_calls_in_existing_ledger': before[0] if before else None,
            'state': 'present' if not missing else ('packed' if packed else 'removed'),
            'how_to_restore': 'zstd -dc --long=27 private-cli-audit.tar.zst | tar -xf -   (in the run folder)' if missing and packed else None,
            'slim_tier': slim.get('tier'), 'existing_ledger': (run / 'ledger' / 'index.json').is_file()}


def _usage_by_field(usage):
    """Per token field of one model call's usage record: the known sum, and how many requests lack the field (v0.4.50,
    Codex review of v0.4.49, item 03b). From the per-request rows when they are there; else from known_totals with
    complete_by_field (the count of requests without the field is then 'unknown'). A field is exact only when no request
    lacks it; otherwise its sum is a lower bound. A number the provider did not return is never counted as 0."""
    requests = usage.get('requests') if isinstance(usage.get('requests'), list) else None
    totals = usage.get('known_totals') if isinstance(usage.get('known_totals'), dict) else {}
    complete = usage.get('complete_by_field') if isinstance(usage.get('complete_by_field'), dict) else {}
    out = {}
    for field in TOKEN_FIELDS:
        if requests is not None:
            known = [r.get(field) for r in requests if isinstance(r, dict) and type(r.get(field)) is int and r[field] >= 0]
            missing = len(requests) - len(known)
            out[field] = {'known_sum': sum(known), 'requests_without_the_field': missing, 'lower_bound': missing > 0}
        elif isinstance(totals.get(field), (int, float)) and complete.get(field) is True:
            out[field] = {'known_sum': totals[field], 'requests_without_the_field': 0, 'lower_bound': False}
        else:       # no per-request rows: complete_by_field false or absent, or no usage at all
            out[field] = {'known_sum': totals.get(field) if isinstance(totals.get(field), (int, float)) else 0,
                          'requests_without_the_field': 'unknown', 'lower_bound': True}
    return out


def _tokens_from_fields(fields):
    """The ledger's token row: exact numbers where complete, 'unknown' with known_sum beside them otherwise (as add_tokens)."""
    row = {f: (v['known_sum'] if not v['lower_bound'] else 'unknown') for f, v in fields.items()}
    if any(v['lower_bound'] for v in fields.values()):
        row['known_sum'] = {f: v['known_sum'] for f, v in fields.items()}; row['rows_without_numbers'] = 1
    return row


def _sum_fields(per_call):
    """Totals per field over model calls: known sum, lower_bound, how many requests and calls lack the field."""
    out = {}
    for field in TOKEN_FIELDS:
        cells = [c[field] for c in per_call]
        missing = [c['requests_without_the_field'] for c in cells]
        out[field] = {'known_sum': sum(c['known_sum'] for c in cells), 'lower_bound': any(c['lower_bound'] for c in cells),
                      'requests_without_the_field': 'unknown' if any(m == 'unknown' for m in missing) else sum(missing),
                      'calls_with_a_gap': sum(c['lower_bound'] for c in cells)}
    return out


def summary_from_call_records(run):
    """What can still be said about a run whose audit stream is gone, from calls/NNN.json alone. The per-request detail
    (what was sent, what came back, commands, outputs) cannot be recovered and is written as unknown, never as 0.
    v0.4.50: a call whose usage lacks a field for some requests no longer counts its known part as exact; per field the
    totals say the known sum and whether it is a lower bound (``tokens_by_field``), and ``tokens`` writes such a field
    as 'unknown' with ``known_sum`` beside it."""
    run = Path(run); rows = []; per_call = []
    for path in sorted((run / 'calls').glob('*.json')):
        message = (load(path, {}) or {}).get('message', {}); usage = message.get('usage') or {}
        attempted = usage.get('requests_attempted')
        fields = _usage_by_field(usage); per_call.append(fields)
        rows.append({'round': int(path.stem) if path.stem.isdigit() else path.stem, 'audit_session': message.get('audit_session'),
                     'requests': attempted if isinstance(attempted, int) else 'unknown', 'tokens': _tokens_from_fields(fields),
                     'tokens_by_field': fields,
                     'elapsed_seconds': (message.get('call_timing') or {}).get('elapsed_seconds', 'unknown')})
    known = [r['requests'] for r in rows if isinstance(r['requests'], int)]
    by_field = _sum_fields(per_call)
    return {'schema': 'zoetic.ledger.recovered-summary.v1', 'run': run.name,
            'source': 'calls/NNN.json only (the usage each returned model call reported); the audit stream is not in the run folder',
            'covers': 'model calls that returned and were recorded; a call that never returned has no file here',
            'rounds': rows, 'totals': {'rounds': len(rows), 'requests': sum(known) if len(known) == len(rows) else 'unknown',
                                       'requests_known_sum': sum(known), 'rounds_without_request_count': len(rows) - len(known),
                                       'tokens': add_tokens([r['tokens'] for r in rows]), 'tokens_by_field': by_field,
                                       'tokens_are_lower_bound': any(v['lower_bound'] for v in by_field.values()),
                                       'tokens_note': 'per field: known_sum is exact only when lower_bound is false; a number the provider '
                                                      'did not return is unknown, not 0'},
            'request_detail': 'unknown: not recoverable (what was sent, what came back, commands and their outputs)',
            'audit_source': audit_source(run), 'generated_unix_s': time.time()}


def build(run, out=None, write=True, replace_smaller=False):
    """Build the ledger. With write=True it is first written into a folder beside the target and put in place only when
    complete (v0.4.46), so a build that stops half-way cannot leave a mixed or shortened ledger; a run whose audit stream
    is gone raises SourceMissing before anything is touched."""
    run = Path(run); final = Path(out) if out else run / 'ledger'
    source = audit_source(run)
    if not source['complete']:
        raise SourceMissing(f"{run.name}: the audit stream of {source['calls_without_audit_stream'] or 'every started call (' + str(source['model_calls_started']) + ' started, ' + str(source['model_calls_in_existing_ledger']) + ' in the existing ledger)'} of {source['model_calls']} returned model calls is not in the run folder "
                            f"({source['state']}{'; slimmed to tier ' + str(source['slim_tier']) if source['slim_tier'] else ''}). Nothing was written"
                            + ('; the existing ledger is kept as it is' if (final / 'index.json').is_file() else '')
                            + ('. Restore with: ' + source['how_to_restore'] if source['how_to_restore'] else '. Counts that can still be read: run_ledger.py <run> --summary-from-calls'))
    out = final.with_name(final.name + f'.building-{os.getpid()}') if write else final
    if write and out.exists(): shutil.rmtree(out)
    try:
        index = _build(run, out, write)
    except BaseException:
        if write: shutil.rmtree(out, ignore_errors=True)
        raise
    if write:
        # v0.4.50 (Codex review of v0.4.49, item 02): whatever the reason, a ledger that holds fewer model calls or fewer
        # requests than the one already there is not put in its place
        old = load(final / 'index.json') if (final / 'index.json').is_file() else None
        if old is not None and not replace_smaller:
            had, got = ledger_size(old), ledger_size(index)
            if got[0] < had[0] or got[1] < had[1]:
                shutil.rmtree(out, ignore_errors=True)
                raise WouldLoseRecords(f"{run.name}: the ledger built now holds {got[0]} model calls and {got[1]} requests; the one already there holds "
                                       f"{had[0]} and {had[1]}. Nothing was written and the existing ledger is kept as it is "
                                       "(run_ledger.py <run> --replace-smaller puts the smaller one in place)")
        publish(out, final)
    return index


def owned(name):
    """Entries of a ledger folder that the builder writes; anything else in that folder is not its to move or remove."""
    return name in ('index.json', 'texts') or re.fullmatch(r'round-\d{4,}\.json', name) is not None


def publish(built, final):
    """Put a complete build in place. v0.4.46 moved the whole target folder aside and removed it, and with it every file
    somebody else had put there (a review note beside an exported ledger; recovered-summary.json). v0.4.50 moves and
    removes only the builder's own entries (index.json, round-NNNN.json, texts/); a failure half-way puts them back."""
    if not final.exists():
        os.replace(built, final); return
    aside = final.with_name(final.name + f'.replaced-{os.getpid()}')
    if aside.exists(): shutil.rmtree(aside)
    aside.mkdir(); moved = []; placed = []
    try:
        for entry in sorted(final.iterdir()):
            if owned(entry.name): os.replace(entry, aside / entry.name); moved.append(entry.name)
        for entry in sorted(built.iterdir()):
            os.replace(entry, final / entry.name); placed.append(entry.name)
    except BaseException:
        for name in placed:
            target = final / name
            if target.is_dir(): shutil.rmtree(target, ignore_errors=True)
            elif target.exists(): target.unlink()
        for name in moved: os.replace(aside / name, final / name)
        shutil.rmtree(aside, ignore_errors=True)
        raise
    shutil.rmtree(aside, ignore_errors=True); shutil.rmtree(built, ignore_errors=True)


def _build(run, out, write):
    config = load(run / 'config.json', {}); request = load(run / 'request.json', {})
    observation_images = {}
    for path in sorted((run / 'public/observations').glob('*/*/rgb.jpg')):
        observation_images.setdefault(sha(path.read_bytes()), '/' + str(path.relative_to(run / 'public')))
    texts = Texts(out / 'texts', write); rounds = []; used = set()
    calls = sorted((run / 'calls').glob('*.json'))
    records = []
    for path in calls:
        call = load(path, {}); record = round_record(run, int(path.stem), call, texts, observation_images)
        used.add(record['audit_session']); records.append(record)
    tool_log = host_tool_log(run, records)
    earlier = None
    for record in records:
        marks = record.pop('_signatures'); first = record['requests'][0]['tokens'] if record['requests'] else {}
        # True when this round's first request starts with everything the previous round's last request contained (one conversation)
        record['continues_previous_round'] = bool(earlier) and marks['first'][:len(earlier)] == earlier
        numbers = isinstance(first.get('input_tokens'), (int, float)) and isinstance(first.get('cached_input_tokens'), (int, float)) and first['input_tokens'] > 0
        record['first_request_cached_share'] = round(first['cached_input_tokens'] / first['input_tokens'], 4) if numbers else 'unknown'
        earlier = marks['last']
    requested = sum(len(record['tools_executed']) for record in records)
    executed = sum(entry.get('run_by_host', True) for record in records for entry in record['tools_executed'])
    for record in records:
        if write:
            out.mkdir(parents=True, exist_ok=True)
            put(out / f"round-{record['round']:04d}.json", json.dumps(record, indent=1, ensure_ascii=False))
        rounds.append({'round': record['round'], 'file': f"round-{record['round']:04d}.json", 'audit_session': record['audit_session'],
            'elapsed_seconds': (record['call'] or {}).get('elapsed_seconds', 'unknown'), 'requests': len(record['requests']),
            'requests_without_response': record['requests_without_response'],
            'commands': len(record['commands']), 'tokens': record['tokens'], 'tools_executed': [entry['name'] for entry in record['tools_executed']],
            'host_tool_log': record['host_tool_log_summary'],
            'conversation': record['conversation'], 'continues_previous_round': record['continues_previous_round'],
            'first_request_cached_share': record['first_request_cached_share'], 'reasoning': record['reasoning'], 'earlier_context_rewritten': any(r['earlier_context_rewritten'] for r in record['requests']),
            'checks_passed': all(record['checks'].values()), 'checks': record['checks']})
    audit_root = run / 'private-cli-audit'
    unmatched = []
    for folder in sorted(p for p in audit_root.iterdir() if p.is_dir()) if audit_root.is_dir() else []:
        if folder.name in used: continue
        usage = load(folder / 'token_usage.json', {})
        unmatched.append({'audit_session': folder.name, 'call': load(folder / 'call_timing.json'),
                          'requests_attempted': usage.get('requests_attempted', 'unknown'), 'tokens': summary_tokens(usage),
                          'audit_stream_unreadable_lines': event_lines(folder / 'events.jsonl')[1]})
    lost = [u['requests_attempted'] for u in unmatched]
    returned_requests = sum(r['requests'] for r in rounds)
    whole = {'model_calls': len(rounds) + len(unmatched), 'model_calls_without_a_round': len(unmatched),
             'requests': returned_requests + sum(lost) if all(isinstance(n, int) for n in lost) else 'unknown',
             'requests_known_sum': returned_requests + sum(n for n in lost if isinstance(n, int)),
             'tokens': add_tokens([r['tokens'] for r in rounds] + [u['tokens'] for u in unmatched]),
             'note': 'rounds that returned plus model calls that never became a round; a number the provider did not return stays unknown (known_sum beside it)'}
    index = {'schema': 'zoetic.ledger.run.v1', 'run': run.name, 'task': config.get('task'), 'robot': config.get('robot') or request.get('robot'),
        'layout_id': config.get('layout_id'), 'mode': request.get('mode'), 'model': request.get('model') or config.get('policy_model'),
        'reasoning_effort': request.get('effort'), 'harness_release': config.get('harness_release'), 'harness_commit': config.get('harness_commit'),
        'information_mode': information_mode(config), 'toolset': config.get('toolset'),
        'memory': {'single_run_memory_hindsight': bool(config.get('single_run_memory_hindsight')),
                   'todos_run_memory_hindsight': bool(config.get('todos_run_memory_hindsight'))},
        'rounds': rounds, 'model_calls_without_a_round': unmatched,
        'totals': {'rounds': len(rounds), 'requests': sum(r['requests'] for r in rounds), 'commands': sum(r['commands'] for r in rounds),
                   'tools_requested': requested, 'tools_executed': executed, 'tools_skipped_by_host': requested - executed, 'host_tool_calls': tool_log['rows'],
                   'host_tool_calls_inside_programs': sum(r['host_tool_log']['inside_program'] for r in rounds),
                   'host_tool_calls_without_recorded_arguments_and_result': sum(r['host_tool_log']['arguments_and_result_not_recorded'] for r in rounds),
                   'tokens': add_tokens([r['tokens'] for r in rounds]),
                   'requests_without_response': sum(r['requests_without_response']['count'] for r in rounds),
                   'seconds_waited_on_requests_without_response': 'unknown' if any(r['requests_without_response']['waited_s'] == 'unknown' for r in rounds)
                       else round(sum(r['requests_without_response']['waited_s'] for r in rounds), 3),
                   'tokens_of_calls_without_a_round': add_tokens([u['tokens'] for u in unmatched]) if unmatched else None,
                   # v0.4.46 (Codex review 2026-11-17, item 03): everything above counts the rounds that returned. A model call
                   # that never became a round (the CLI process failed) still sent requests and used tokens:
                   # sweep_blocks/formal-04027fb9 had 4 such requests, so the run cost 81 requests and 10,548,238 input tokens
                   # while the totals above (and the comparison table) said 77 and 9,549,044. Both are now written.
                   'scope_of_the_fields_above': 'rounds that returned a reply',
                   'whole_task_run': whole},
        'checks': {'all_round_checks_passed': all(r['checks_passed'] for r in rounds),
                   'every_host_tool_call_placed_in_a_round': tool_log['unplaced'] == 0 and tool_log['rows'] == sum(r['host_tool_log']['calls'] for r in rounds),
                   'every_top_level_tool_found_in_host_log': executed == sum(r['host_tool_log']['top'] for r in rounds),
                   'no_host_tool_call_of_unknown_level': not any(r['host_tool_log']['level_unknown'] for r in rounds),
                   'rounds_equal_history_files': len(rounds) == len(list((run / 'public/history').glob('round-*.json'))),
                   'no_model_call_outside_rounds': not unmatched,
                   'every_audit_line_readable': all(r['checks'].get('every_audit_line_readable', True) for r in rounds)
                                                and not any(u['audit_stream_unreadable_lines'] for u in unmatched)},
        'host_private_files_not_copied': [name for name in ('private-offline-evaluation.json', 'private-physics.jsonl.gz', 'private-tool-events.jsonl') if (run / name).exists()],
        'action_receipts': len(list((run / 'receipts').glob('action-*.json'))),
        'not_recorded': ['model-internal reasoning when the provider returns only encrypted content (see reasoning.encrypted_only per round)',
                         'an exact log of files the model opened: only its commands, the paths they mention, and their outputs'],
        'sources': ['private-cli-audit/<session>/events.jsonl + blobs', 'calls/NNN.json', 'public/history/round-NNNN.json',
                    tool_log['source'], 'public/observations/*/packet.json (time origin)', 'config.json', 'request.json'],
        'long_texts': {'files': len(texts.stored), 'bytes': sum(texts.stored.values())}, 'generated_unix_s': time.time()}
    if write: put(out / 'index.json', json.dumps(index, indent=1, ensure_ascii=False))
    return index


if __name__ == '__main__':
    arguments = [a for a in sys.argv[1:] if not a.startswith('--')]
    out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else None
    if out in arguments: arguments.remove(out)
    if '--summary-from-calls' in sys.argv:
        # counts that survive the lean tier; written beside an existing ledger as its own file, never as index.json
        summary = summary_from_call_records(arguments[0])
        if '--check-only' not in sys.argv:
            target = (Path(out) if out else Path(arguments[0]) / 'ledger') / 'recovered-summary.json'
            put(target, json.dumps(summary, indent=1, ensure_ascii=False))
        print(json.dumps({k: summary[k] for k in ('run', 'source', 'totals', 'request_detail', 'audit_source')}, ensure_ascii=False)); sys.exit(0)
    try: result = build(arguments[0], out, write='--check-only' not in sys.argv, replace_smaller='--replace-smaller' in sys.argv)
    except SourceMissing as problem:
        print(json.dumps({'written': False, 'error': str(problem), 'audit_source': audit_source(arguments[0])}, ensure_ascii=False)); sys.exit(3)
    # exit 2 when a check of the built ledger is false (it used to be 0 whatever the checks said); the ledger is written
    # all the same, because a failed check is a fact about the task run (for example a request without a response)
    failed = sorted(name for name, good in result['checks'].items() if not good)
    print(json.dumps({'checks_failed': failed, 'run': result['run'], 'model': result['model'], 'information_mode': result['information_mode'],
                      'totals': result['totals'], 'checks': result['checks'], 'long_texts': result['long_texts'],
                      'reasoning': {'readable': sum(r['reasoning']['with_readable_text'] for r in result['rounds']),
                                    'encrypted_only': sum(r['reasoning']['encrypted_only'] for r in result['rounds'])},
                      'rounds_with_failed_checks': [r['round'] for r in result['rounds'] if not r['checks_passed']]}, ensure_ascii=False))
    sys.exit(2 if failed else 0)
