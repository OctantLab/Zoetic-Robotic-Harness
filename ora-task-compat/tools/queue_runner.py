"""Experiment queue for the generic harness (v0.3).

Usage: queue_runner.py <name>           # reads _ops/<name>.queue.txt, one job per line: "<task> <seed> [launch flags]"
Files (all under the data container, _ops/): <name>.queue.txt (append while running), <name>.state.json,
<name>.log.txt, <name>.STOP (touch to stop launching), <name>.max (optional override of parallel lanes).

Differences from the v0.2 session script (which burned through a whole queue when the GPU was full):
- lanes and GPU-memory need come from the robot profile of each job (ARX: 2 lanes, ~10.8 GiB each);
- a job is launched only if free VRAM covers its need; the launcher itself also refuses (exit 3) and the
  job is then put back, not consumed;
- circuit breaker: two consecutive jobs that die within 5 minutes stop the queue;
- every job's outcome is logged even if this runner is restarted (finished runs are found from launch-status.json).
"""
import json, os, subprocess, sys, time
from pathlib import Path
from ops_paths import ROOT, PY, LAUNCH, PROFILES, ops_dir

name = sys.argv[1]; OPS = ops_dir()
Q, STATE, LOG, STOP, MAXF = (OPS/f'{name}{s}' for s in ('.queue.txt', '.state.json', '.log.txt', '.STOP', '.max'))
QUICK_DEATH_S = 300
ORPHAN_GRACE_S = 180


def log(msg):
    with LOG.open('a') as f: f.write(time.strftime('%Y-%m-%dT%H:%M:%S ') + msg + '\n')
    print(msg, flush=True)


def profile_of(job):
    parts = job.split(); robot = parts[parts.index('--robot') + 1] if '--robot' in parts else 'b601'
    p = json.loads((PROFILES/f'{robot}.json').read_text()); models = not ('--model-backends' in parts and parts[parts.index('--model-backends') + 1] == 'disabled')
    r = p['resources']
    return {'robot': robot, 'need_mib': int((r['vram_gib_with_models'] if models else r['vram_gib'])*1024 + 1024),
            'lanes': r['max_parallel_with_models'] if models else r['max_parallel']}


def free_mib():
    try: return int(subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()[0])
    except Exception: return 0


def jobs():
    return [l.strip() for l in Q.read_text().splitlines() if l.strip() and not l.startswith('#')] if Q.exists() else []


def write_state(value):
    """Temporary file + rename (v0.4.21): the data container's mount does not shorten a file that is rewritten, so a state
    that got shorter (a run finished) kept the old tail and could not be parsed when the queue was started again."""
    temporary = STATE.with_name(STATE.name + '.tmp'); temporary.write_text(json.dumps(value)); os.replace(temporary, STATE)


def read_state():
    """The first JSON value in the file: also reads state files written before v0.4.21 that carry an old tail."""
    return json.JSONDecoder().raw_decode(STATE.read_text().lstrip())[0]


def started_at(pid, proc_root='/proc'):
    """The kernel's start time of a process (field 22 of /proc/<pid>/stat), which tells a recorded process from a later one
    that got the same pid. None when it cannot be read."""
    try: return (Path(proc_root)/str(pid)/'stat').read_text().rsplit(')', 1)[1].split()[19]
    except (OSError, ValueError, IndexError): return None


def alive(run, status, proc_root='/proc', launcher=None):
    """True while the launcher recorded for this run, or any process started for it, still exists (v0.4.22, Codex review Q1).

    v0.4.23 (Codex review R1): the launcher writes its status with its pid only after it has waited for the GPU lock and
    for free memory (up to 30 minutes), and no worker exists until then. A queue restarted in that time found neither and
    declared a waiting, living launcher dead: lane freed, STOP could report "finished", and the launcher started its worker
    later anyway. Now the queue keeps the launcher's pid and start time in its own state (`launcher`), the launcher writes a
    "starting" status before it waits, and a run for which no identity is recorded at all is never declared dead.

    A restarted runner holds no process handle for runs an earlier instance started. When such a run's launcher had died
    without writing its final status, the entry stayed "running" for ever, kept its lane and made STOP wait. The launcher
    is recognised by its recorded pid still being a launch_formal process; workers and model services carry the run
    directory in their command line. A reused pid that again belongs to a launcher only delays the detection."""
    def cmdline(pid):
        try: return (Path(proc_root)/str(pid)/'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except (OSError, ValueError): return ''
    known = False
    for who in (status or {}, launcher or {}):
        pid = who.get('pid')
        if not pid: continue
        known = True; recorded = who.get('pid_start'); now = started_at(pid, proc_root)
        if 'launch_formal' in cmdline(pid) and (recorded is None or now is None or str(recorded) == str(now)): return True
    try: entries = [e.name for e in Path(proc_root).iterdir() if e.name.isdigit()]
    except OSError: return True     # cannot tell: never declare a run dead on missing information
    if any(str(run) in cmdline(pid) for pid in entries): return True
    return not known                # no launcher identity recorded anywhere (state written before v0.4.23): cannot tell


state = read_state() if STATE.exists() else {'next': 0, 'requeued': [], 'running': {}, 'quick_deaths': 0}
procs = {}
log(f'RUNNER start queue={name} next={state["next"]} requeued={len(state["requeued"])}')
while True:
    # outcomes (also for jobs started by an earlier runner instance)
    for run, info in list(state['running'].items()):
        st = Path(run)/'launch-status.json'; p = procs.get(run)
        try: status = json.loads(st.read_text())
        except Exception: status = {}
        done = status.get('state') in ('exited', 'refused') or (p is not None and p.poll() is not None)
        if not done and p is None and time.time() - info['started'] > ORPHAN_GRACE_S and not alive(run, status, launcher=info):
            # Not restarted automatically: what the run did before its launcher died has to be looked at first.
            log(f'ORPHANED {info["job"]} run={run} (no launcher or worker process left, status "{status.get("state")}"); lane freed, job not restarted')
            state['running'].pop(run); write_state(state); continue
        if not done: continue
        rc = status.get('returncode', p.returncode if p is not None else None); lived = time.time() - info['started']
        if status.get('state') == 'refused':
            state['requeued'].append(info['job']); log(f'REFUSED {info["job"]} ({status.get("reason")}) -> put back')
        else:
            log(f'DONE {info["job"]} rc={rc} run={run} lived_s={int(lived)}')
            state['quick_deaths'] = state['quick_deaths'] + 1 if (rc not in (0, 2) and lived < QUICK_DEATH_S) else 0
        state['running'].pop(run); procs.pop(run, None); write_state(state)
    if state['quick_deaths'] >= 2 and not STOP.exists():
        STOP.touch(); log('STOP circuit breaker: two consecutive jobs died within 5 minutes; fix the cause, delete the .STOP file and restart')
    pending = state['requeued'] or jobs()[state['next']:]
    if not STOP.exists() and pending:
        job = pending[0]; need = profile_of(job)
        lanes = int(MAXF.read_text().strip()) if MAXF.exists() else min([need['lanes']] + [profile_of(i['job'])['lanes'] for i in state['running'].values()])
        if len(state['running']) < lanes and free_mib() >= need['need_mib']:
            parts = job.split()
            # A job may name its own mode ("--mode calibration ..."); the default is a formal policy run with the admission chain waived.
            mode = parts[parts.index('--mode') + 1] if '--mode' in parts else 'formal'
            if '--mode' in parts: i = parts.index('--mode'); parts = parts[:i] + parts[i + 2:]
            cmd = [str(PY), '-B', str(LAUNCH), '--mode', mode, '--task', parts[0], '--layout-id', parts[1], '--parallel',
                   *(['--waive-admission'] if mode in ('formal', 'smoke') else []), *parts[2:]]
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            run = None
            for _ in range(600):
                line = p.stdout.readline()
                if line.startswith('RUN '): run = line.split()[1]; break
                if not line and p.poll() is not None: break
            if state['requeued']: state['requeued'].pop(0)
            else: state['next'] += 1
            if run is None:
                state['quick_deaths'] += 1; log(f'DONE {job} rc={p.poll()} run=None (failed before creating a run)')
            else:
                state['running'][run] = {'job': job, 'started': time.time(), 'pid': p.pid, 'pid_start': started_at(p.pid)}
                procs[run] = p; log(f'START {job} run={run}')
            write_state(state); time.sleep(90); continue
    if not state['running'] and (STOP.exists() or not pending):
        log('IDLE queue finished' if not STOP.exists() else 'STOPPED'); break
    time.sleep(20)
