"""run_program: a policy-written closed-loop program of this run's own tool calls (harness v0.4).

The policy submits Python source. It runs in an OS sandbox (bubblewrap: no network, no host files,
read-only interpreter, stdlib only) and can do exactly one thing to the outside world: ask the host
to invoke one of the tools the policy already has, through the same validated, audited entry
(`TaskTools.invoke`) and the same action channel. It adds no information and no permission; it
removes the model round trip between tool calls so the policy can write loops that react to
results (approach until a measured condition holds, retry with an adjusted pose, repeat a
pick-and-place for several objects).

Every program, each call it made and each result are saved under the run's `program-runs/`.
"""
from contextlib import nullcontext
import json
import os
import select
import selectors
import subprocess
import time
import uuid
from pathlib import Path

from prompt_mode import guide


def _atomic_write_text(path, text, *, mode=0o644):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex[:8] + '.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PYTHON = ROOT / '.tools/python/cpython-3.11-linux-x86_64-gnu'
MAX_SOURCE_CHARS = 20000
MAX_CALLS = 80
THINK_TIMEOUT_S = 20        # program compute time between two tool calls
STOP_GRACE_S = 2            # after the host stops a program: one bounded wait for it to hand back result and log
WALL_LIMIT_S = 1200
RESULT_CHARS = 24000
LOG_LINES = 60
BLOCKED = ('run_program', 'finish_episode')

RUNNER = r'''
import json, os, sys, resource, traceback, math
_in = os.fdopen(os.dup(0), 'r', buffering=1); _out = os.dup(1)
sys.stdin = open(os.devnull); sys.stdout = open(os.devnull, 'w'); sys.stderr = sys.stdout
for _name, _value in (('RLIMIT_AS', 1 << 30), ('RLIMIT_CPU', 120), ('RLIMIT_NPROC', 0), ('RLIMIT_FSIZE', 0)):
    try: resource.setrlimit(getattr(resource, _name), (_value, _value))
    except Exception: pass
if os.path.isfile('/lib/skills.py') and '/lib' not in sys.path:
    sys.path.insert(0, '/lib')
def _send(obj):
    view = memoryview((json.dumps(obj, allow_nan=False, default=str) + '\n').encode())
    while view:
        written = os.write(_out, view)
        view = view[written:]
_job = json.loads(_in.readline()); _logs = []
def log(*parts):
    _logs.append(' '.join(str(p) for p in parts)[:400])
    if len(_logs) > 400: del _logs[:200]
class Result(dict):
    # A missing key reads as an empty Result instead of raising: tools do not all return the same fields
    # (primitives nest under action_result.result, composites report reached / grip_state at top level).
    def __missing__(self, key): return Result()
def _wrap(value):
    if isinstance(value, dict): return Result((k, _wrap(v)) for k, v in value.items())
    if isinstance(value, list): return [_wrap(v) for v in value]
    return value
def call(name, arguments=None):
    _send({'call': str(name), 'arguments': arguments or {}})
    reply = json.loads(_in.readline())
    if reply.get('stop'): raise SystemExit(reply['stop'])
    return _wrap(reply['result'])
def status(r):
    # One uniform reading of any tool result.
    res = r.get('action_result') or {}; inner = res.get('result') or {}
    es = inner.get('execution_status'); state = res.get('state')
    out = {'execution_status': es, 'failure_code': inner.get('failure_code') or (res.get('error') or {}).get('code')}
    if state: out['action_state'] = state
    for key in ('reached', 'grip_state', 'gripper_opened', 'retreated', 'released', 'refused', 'skipped', 'no_op', 'success', 'code', 'reason', 'remaining_m', 'error_xyz_m', 'stop_reason', 'executed', 'completed_all_stages', 'stopped_at_stage'):
        if r.get(key) is not None: out[key] = r[key]
    # v0.4.21: for a result that went through the action channel, ok needs a status from the success set. The list of
    # failure words used until v0.4.20 missed planner_failed (221 of 7,935 recorded actions) and aborted, and the channel
    # marks such an action state "completed" (handled), so both read as ok. An action with no inner result (refused by
    # the execution layer, v0.4.20) is ok only if its state is "completed".
    acted = bool(res)
    done = (es in ('reached', 'completed')) if es is not None else (state in (None, 'completed'))
    bad = (acted and not done) or r.get('refused') or r.get('skipped') or r.get('success') is False or r.get('reached') is False or r.get('released') is False or r.get('gripper_opened') is False or r.get('retreated') is False
    # v0.4.32 (Codex review F01): a multi-stage tool that did not execute, or did not complete all its stages, is not ok.
    bad = bad or r.get('executed') is False or r.get('completed_all_stages') is False
    out['ok'] = not bad
    return out
_ns = {'call': call, 'status': status, 'log': log, 'print': log, 'math': math, 'json': json, 'result': None, '__name__': 'program'}
try:
    exec(compile(_job['source'], 'program', 'exec'), _ns)
    _send({'done': True, 'result': _ns.get('result'), 'log': _logs})
except SystemExit as exc:
    _send({'done': True, 'stopped': str(exc), 'result': _ns.get('result'), 'log': _logs})
except BaseException:
    _send({'done': True, 'error': traceback.format_exc(limit=6)[-1500:], 'result': _ns.get('result'), 'log': _logs})
'''


def definitions(definition, atomic=False):
    fields = 'execution_status' if atomic else 'execution_status / reached / grip_state'
    return [definition('run_program', 'Run a short Python program that calls your own tools in a loop, with no model round trip between the '
                       'calls. Inside the program: call(name, arguments) invokes one of your tools (any except run_program and finish_episode) '
                       'and returns the same result dict that tool would return to you; status(result) gives a uniform summary with an ok flag; log(text) keeps a line for the report; assign a JSON-'
                       'serialisable value to the variable `result` to get it back. Only the Python standard modules math and json are '
                       f'available; there is no file or network access. Limits: {MAX_CALLS} tool calls, {THINK_TIMEOUT_S} s of computation between calls, {WALL_LIMIT_S} s in total. '
                       + guide('Use it for closed loops: step toward a pose until a measured value (finger positions, pose error) '
                               'satisfies your condition; retry a grasp with adjusted poses; pick, carry and place '
                               'several objects in sequence, checking each result before the next step. Tool results inside the program are exactly '
                               f'as reliable as when you call the tools yourself: check {fields} before continuing, '
                               'and stop the program (leave the loop) when a step fails. ')
                       + 'When a limit is reached the host ends the program: the next call() does not return'
                       + guide(', so keep `result` up to date as you go') + '. The program consumes simulation ticks and wall time like '
                       'the same calls made one by one.',
                       {'purpose': {'type': 'string', 'description': 'One sentence: what the program is meant to achieve and how it decides to stop.'},
                        'source': {'type': 'string', 'description': f'Python source, at most {MAX_SOURCE_CHARS} characters.'},
                        'max_tool_calls': {'type': 'integer', 'minimum': 1, 'maximum': MAX_CALLS}}, ['purpose', 'source'])]


def notes(atomic=False):
    status_fields = ('(ok, execution_status, failure_code, action_state)' if atomic else
                     '(ok, execution_status, failure_code, action_state, reached, grip_state, gripper_opened, retreated, remaining_m ...)')
    composite_clause = ('' if atomic else
                        ', composite tools (grasp_and_verify, carry_to, place_and_release) report reached / grip_state / gripper_opened at top level')
    return ('run_program lets you send a whole closed-loop sequence in one round. '
            + guide('Typical pattern: r = call("move_pose", {...}); st = status(r); if not st["ok"]: stop and report st. ',
                    'Syntax: r = call("move_pose", {...}); st = status(r). ')
            + 'status(r) reads any tool result the same way '
            + status_fields + ': primitive tools nest their outcome under '
            'action_result.result (an action the execution layer refused has no result there, only action_result.state "failed" and an error code; status reads that as not ok)'
            + composite_clause
            + ', and a repeated identical gripper command returns no_op with no action_result. A missing field reads as an empty value, not an error. '
            + guide('Read the measured state from the result (action_result.result.after.<arm>.pose_xyz_xyzw, gripper_finger_qpos) rather than '
                    'assuming the command was met. Keep programs short and put the numbers you need into `result`; long open-loop scripts that '
                    'ignore failures waste the simulation tick budget.',
                    'The measured state after an action is under action_result.result.after.<arm> (pose_xyz_xyzw, gripper_finger_qpos).'))


def sandbox_command(runner_path, skills_path=None):
    cmd = ['bwrap', '--die-with-parent', '--unshare-all', '--new-session', '--cap-drop', 'ALL', '--clearenv']
    for path in ('/usr', '/lib', '/lib64'):
        if path == '/lib' and skills_path is not None:
            sp = Path(skills_path)
            if sp.is_file() and not sp.is_symlink():
                cmd += ['--tmpfs', '/lib']
                for sub in ('x86_64-linux-gnu', 'locale', 'terminfo'):
                    if (Path('/usr/lib') / sub).exists():
                        cmd += ['--symlink', f'/usr/lib/{sub}', f'/lib/{sub}']
                cmd += ['--ro-bind', str(sp.resolve()), '/lib/skills.py', '--remount-ro', '/lib']
                continue
        if Path(path).exists(): cmd += ['--ro-bind', path, path]
    cmd += ['--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp', '--dir', '/etc']
    if Path('/etc/ld.so.cache').exists(): cmd += ['--ro-bind', '/etc/ld.so.cache', '/etc/ld.so.cache']
    cmd += ['--ro-bind', str(PYTHON), '/opt/python', '--ro-bind', str(runner_path), '/runner.py', '--chdir', '/tmp',
            '--setenv', 'PATH', '/opt/python/bin', '--setenv', 'LD_LIBRARY_PATH', '/opt/python/lib',
            '--setenv', 'PYTHONDONTWRITEBYTECODE', '1',
            '/opt/python/bin/python3.11', '-I', '-S', '-B', '-u', '/runner.py']
    return cmd


def _read_line(proc, timeout):
    """One protocol line from the sandbox, or None on timeout / EOF."""
    deadline = time.monotonic() + timeout; buf = proc._program_buffer
    while b'\n' not in buf:
        left = deadline - time.monotonic()
        if left <= 0: return None
        ready, _, _ = select.select([proc.stdout], [], [], min(left, .5))
        if not ready:
            if proc.poll() is not None: return None
            continue
        chunk = os.read(proc.stdout.fileno(), 1 << 16)
        if not chunk: return None
        buf += chunk
        if len(buf) > 8 << 20: return None
    line, _, rest = bytes(buf).partition(b'\n'); proc._program_buffer = bytearray(rest)
    return line


def _write_line(proc, payload, timeout, pump=None):
    """Send one protocol line to the sandbox within ``timeout`` seconds while concurrently draining stdout.

    Uses ``selectors.DefaultSelector`` across stdin (write) and stdout (read) so payloads >64 KiB cannot
    deadlock against concurrent child pipe writes."""
    data = memoryview((payload + '\n').encode())
    in_fd = proc.stdin.fileno()
    os.set_blocking(in_fd, False)
    out_fd = proc.stdout.fileno() if getattr(proc, 'stdout', None) is not None else None
    if out_fd is not None:
        os.set_blocking(out_fd, False)
        if not hasattr(proc, '_program_buffer'):
            proc._program_buffer = bytearray()
    selector = selectors.DefaultSelector()
    selector.register(in_fd, selectors.EVENT_WRITE, 'in')
    if out_fd is not None:
        selector.register(out_fd, selectors.EVENT_READ, 'out')
    deadline = time.monotonic() + timeout
    try:
        while data:
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            events = selector.select(timeout=min(left, .5))
            if pump:
                pump()
            if not events:
                if proc.poll() is not None:
                    raise BrokenPipeError('program exited')
                continue
            for key, _ in events:
                if key.data == 'out':
                    try:
                        chunk = os.read(out_fd, 65536)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(out_fd)
                    else:
                        if len(proc._program_buffer) < (8 << 20):
                            proc._program_buffer.extend(chunk)
                else:
                    try:
                        written = os.write(in_fd, data)
                        data = data[written:]
                    except BlockingIOError:
                        continue
    finally:
        selector.close()
    return True


def _brief(name, value):
    """Compact per-call line for the report returned to the policy."""
    row = {'tool': name}
    if not isinstance(value, dict): return row
    res = value.get('action_result') or {}; inner = res.get('result') or {}
    for key in ('execution_status', 'failure_code'):
        if inner.get(key) is not None: row[key] = inner[key]
    if res.get('state') in ('failed', 'cancelled'):
        row['action_state'] = res['state']
        if (res.get('error') or {}).get('code') and 'failure_code' not in row: row['failure_code'] = res['error']['code']
    for key in ('reached', 'grip_state', 'gripper_opened', 'retreated', 'released', 'refused', 'skipped', 'success', 'code', 'remaining_m', 'error_xyz_m', 'stop_reason'):
        if value.get(key) is not None: row[key] = value[key]
    # v0.4.29: next to retreated=false the line showed only stop_reason, which for place_and_release is how the descent
    # ended (arrange_largest_number/formal-1e135d5d round 11: "retreated": false, "stop_reason": "reached_clearance").
    if value.get('retreated') is False:
        for key in ('retreat_move_status', 'retreat_measured_m'):
            if value.get(key) is not None: row[key] = value[key]
    # v0.4.51 (user 2026-11-17: receipts always carry the most accurate number): the numbers behind the statuses above.
    for key in BRIEF_NUMBERS:
        if value.get(key) is not None: row[key] = value[key]
    width = value.get('object_width_estimate')
    if isinstance(width, dict) and width.get('computed_width_m') is not None: row['computed_width_m'] = width['computed_width_m']
    cost = value.get('recover_cost')
    if isinstance(cost, dict):
        row['recover_cost'] = {k: cost[k] for k in ('estimated_ticks', 'ticks_left_before', 'largest_joint_travel_rad') if k in cost}
    arms = _arm_numbers(inner)
    if arms: row['arms'] = arms
    line = inner.get('line_motion')
    if isinstance(line, dict):
        executed = line.get('executed') if isinstance(line.get('executed'), dict) else {}
        for key, found in (('planned_fraction', line.get('planned_fraction')), ('executed_stream_fraction', executed.get('stream_fraction')),
                           ('measured_max_off_segment_m', line.get('measured_max_off_segment_m'))):
            if found is not None: row[key] = found
    return row


#: Composite and pinch result fields copied into the brief line next to their statuses (v0.4.51).
BRIEF_NUMBERS = ('reason', 'lift_requested_m', 'lift_achieved_m', 'finger_sum_m', 'finger_excess_over_drive_target_m', 'end_m',
                 'orientation_change_deg', 'xy_error_m', 'approach_z', 'distance_m', 'reached_z_m', 'height_above_floor_m',
                 'stopped_above_floor_m', 'finger_gap_at_start_m', 'finger_gap_now_m', 'finger_gap_before_open_m',
                 'finger_gap_after_open_m', 'finger_opened_by_m', 'controlled_point_now_m', 'retreat_requested_m',
                 'retreat_measured_m', 'retreat_shortfall_m', 'completed_all_stages', 'stopped_at_stage', 'measured_finger_sum_m')


def _arm_numbers(inner):
    """Per targeted arm of a primitive action receipt: measured error to the commanded target, gripper error and fingers."""
    import math
    arms = inner.get('arms') if isinstance(inner.get('arms'), dict) else {}
    after = inner.get('after') if isinstance(inner.get('after'), dict) else {}
    out = {}
    for arm, detail in arms.items():
        if not isinstance(detail, dict) or not detail.get('targeted'): continue
        row = {}; error = detail.get('pose_error')
        if isinstance(error, dict):
            row['position_error_m'] = error.get('translation_m', 'unknown')
            rad = error.get('orientation_rad')
            row['rotation_error_deg'] = round(math.degrees(rad), 4) if isinstance(rad, (int, float)) else 'unknown'
        if detail.get('gripper_error') is not None or detail.get('gripper_outcome') is not None:
            row['gripper_error_normalized'] = detail.get('gripper_error', 'unknown')
            fingers = (after.get(arm) or {}).get('gripper_finger_qpos') if isinstance(after.get(arm), dict) else None
            row['finger_qpos_m'] = fingers if fingers is not None else 'unknown'
        if row: out[arm] = row
    return out


def run_program(tools, arguments, pump=None):
    """Execute one policy program. ``pump`` is called while waiting so the simulator UI stays responsive."""
    source = arguments['source']
    if len(source) > MAX_SOURCE_CHARS: raise ValueError('program source too long')
    limit = int(min(MAX_CALLS, arguments.get('max_tool_calls', MAX_CALLS)))
    run = tools.run; identifier = uuid.uuid4().hex[:12]
    folder = run / 'program-runs' / identifier; folder.mkdir(parents=True, mode=0o700)
    runner = folder / 'runner.py'
    _atomic_write_text(runner, RUNNER)
    _atomic_write_text(folder / 'source.py', source)
    pub_root = getattr(getattr(tools, 'publisher', None), 'public', None)
    skills_path = (Path(pub_root) / 'lib' / 'skills.py') if pub_root is not None else None
    if skills_path is not None and (not skills_path.is_file() or skills_path.is_symlink()):
        skills_path = None
    command = sandbox_command(runner, skills_path=skills_path)
    _atomic_write_text(folder / 'launch.json', json.dumps({'command': command, 'purpose': arguments.get('purpose'), 'max_tool_calls': limit}, indent=1))
    allowed = {d['name'] for d in tools.definitions()} - set(BLOCKED)
    started = time.monotonic(); calls = []; termination = None; final = {}; host_stop = None; stop_ignored = False
    clock0 = tools.session.backend.physics_step()
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, close_fds=True)
    proc._program_buffer = bytearray()
    composite = getattr(tools, 'composite', None) or getattr(tools, 'primitives', None)
    lazy = tools.lazy_publish() if hasattr(tools, 'lazy_publish') else nullcontext()
    try:
        with lazy:
            if not _write_line(proc, json.dumps({'source': source}), THINK_TIMEOUT_S, pump): termination = 'program_not_reading'
            while termination is None:
                line = _read_line(proc, THINK_TIMEOUT_S)
                if pump: pump()
                if line is None:
                    termination = 'program_exited_without_result' if proc.poll() is not None else 'compute_timeout'; break
                try: message = json.loads(line)
                except ValueError: termination = 'protocol_error'; break
                # v0.4.23 (Codex review 4): a line that is valid JSON but not an object (a list, a number) raised AttributeError
                # here and the program record was never written.
                if not isinstance(message, dict): termination = 'protocol_error'; break
                if message.get('done'):
                    final = message; termination = 'error' if message.get('error') else ('stopped' if message.get('stopped') else 'completed')
                    # The total time limit also applies to the program's own last stretch: a result that arrives after it is
                    # kept but the program is not reported as completed.
                    if termination == 'completed' and time.monotonic() - started > WALL_LIMIT_S: host_stop = 'wall_limit'; termination = 'stopped'
                    break
                name = str(message.get('call')); args = message.get('arguments')
                stop = None
                if len(calls) >= limit: stop = 'tool_call_limit'
                elif time.monotonic() - started > WALL_LIMIT_S: stop = 'wall_limit'
                elif tools.session.is_terminal: stop = 'episode_terminal'
                if stop:
                    # v0.4.21: the host's stop is final. Until v0.4.20 the loop went on reading, so a program that caught the
                    # exception raised by call() could keep asking (each request getting a fresh compute timeout) and end as
                    # "completed". Now: tell it once, wait a bounded moment for its result and log, then end and kill it.
                    host_stop = stop
                    told = _write_line(proc, json.dumps({'stop': stop}), STOP_GRACE_S)
                    line = _read_line(proc, STOP_GRACE_S) if told else None
                    try: message = json.loads(line) if line else {}
                    except ValueError: message = {}
                    if not isinstance(message, dict): message = {}
                    if message.get('done'): final = message
                    else: stop_ignored = True
                    termination = 'stopped'; break
                t0 = time.monotonic(); tick0 = tools.session.backend.physics_step()
                tools.last_issued_action_ids = []
                if name not in allowed or not isinstance(args, dict):
                    value = {'success': False, 'error': 'tool_refused', 'code': 'tool_not_available_in_program' if name not in allowed else 'arguments_not_object',
                             'physics_advanced': False}
                    issued_ids = []
                else:
                    if composite is not None: composite.interrupt_round = None  # the program decides what to do after a failed step
                    try: value = tools.invoke(name, args)
                    except Exception as exc:
                        value = {'success': False, 'error': 'tool_refused; check schema, approved paths and current observation',
                                 'code': str(getattr(exc, 'code', type(exc).__name__)), 'field': str(getattr(exc, 'field', '')),
                                 'physics_advanced': bool(tools.session.backend.physics_step() - tick0)}
                    issued_ids = list(getattr(tools, 'last_issued_action_ids', ()))
                calls.append({'name': name, 'arguments': args, 'result': value, 'issued_action_ids': issued_ids,
                              'wall_s': round(time.monotonic() - t0, 3),
                              'physics_steps': tools.session.backend.physics_step() - tick0})
                if pump: pump()
                try: payload = json.dumps({'result': value}, allow_nan=False, default=str)
                except ValueError: payload = json.dumps({'result': {'success': False, 'error': 'result_not_serialisable'}})
                if not _write_line(proc, payload, THINK_TIMEOUT_S, pump):
                    # The tool ran and its result is in the record, but the program did not read it in time.
                    termination = 'program_not_reading'; break
    except BrokenPipeError:
        termination = termination or 'program_exited_without_result'
    finally:
        try: proc.kill()
        except Exception: pass
        try: proc.wait(timeout=5)
        except Exception: pass
        if composite is not None: composite.interrupt_round = None
    result_text = json.dumps(final.get('result'), default=str)
    log_lines = final.get('log'); log_lines = log_lines if isinstance(log_lines, list) else ([] if log_lines is None else [str(log_lines)])
    out = {'program_id': identifier, 'termination': termination, 'tool_calls_made': len(calls), 'tool_call_limit': limit,
           'calls': [_brief(c['name'], c['result']) for c in calls][-MAX_CALLS:],
           'result': final.get('result') if len(result_text) <= RESULT_CHARS else {'truncated': result_text[:RESULT_CHARS]},
           'log': log_lines[-LOG_LINES:], 'error': final.get('error'), 'stopped': host_stop or final.get('stopped'),
           **({'stop_ignored_by_program': True} if stop_ignored else {}),
           'physics_steps': tools.session.backend.physics_step() - clock0, 'wall_seconds': round(time.monotonic() - started, 2),
           'physics_advanced': tools.session.backend.physics_step() != clock0,
           'note': 'each call went through the same tool entry as your own calls; per-call results are not repeated here beyond status lines',
           'observation_id': tools.publisher.current.get('observation_id')}
    _atomic_write_text(folder / 'record.json', json.dumps({'arguments': {k: v for k, v in arguments.items() if k != 'source'}, 'calls': calls,
                                                           'final': final, 'returned': out}, indent=1, default=str))
    return out
