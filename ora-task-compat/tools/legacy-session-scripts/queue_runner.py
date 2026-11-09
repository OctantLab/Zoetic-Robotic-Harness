"""Keep up to 2 generic formal runs active; take jobs from queue.txt ("task seed [extra args]") in order.

Lines may be appended while running. Done/started lines are tracked in queue-state.json.
Touch queue.STOP to stop launching new jobs (running jobs continue).
"""
import json, os, subprocess, time
from pathlib import Path

S = Path('/tmp/zrh-archive/scratchpad')
ROOT = Path('/srv/zrh')
T = os.environ.get('QUEUE_TAG', '')
Q, STATE, LOG, STOP = S/f'queue{T}.txt', S/f'queue{T}-state.json', S/f'queue{T}-log.txt', S/f'queue{T}.STOP'
PY = ROOT/'ora-runtime/robodojo-runtime/env/bin/python'; L = ROOT/'work/ora-task-compat/robodojo_generic/launch_formal.py'
MAX_FILE = S/f'queue{T}-max.txt'


def max_parallel():
    try: return max(1, min(4, int(MAX_FILE.read_text().strip())))
    except Exception: return 2


def log(msg):
    with LOG.open('a') as f: f.write(time.strftime('%Y-%m-%dT%H:%M:%S ') + msg + '\n')


def free_vram_mib():
    try:return int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.split()[0])
    except Exception:return 0


def min_free_mib():
    try:return int((S/f'queue{T}-minfree.txt').read_text().strip())
    except Exception:return int(os.environ.get('QUEUE_MIN_FREE_MIB','0'))


def active_workers():
    out = subprocess.run(['pgrep', '-f', 'robodojo_generic/formal_worker.py'], capture_output=True, text=True).stdout.split()
    return len(out)


state = json.loads(STATE.read_text()) if STATE.exists() else {'started': 0}
procs = []
log(f'RUNNER (re)start max={max_parallel()} started={state["started"]}')
while True:
    for p, job in list(procs):
        if p.poll() is not None:
            out = p.stdout.read(); run = next((l.split()[1] for l in out.splitlines() if l.startswith('RUN ')), None)
            log(f'DONE {job} rc={p.returncode} run={run}'); procs.remove((p, job))
    jobs = [l.strip() for l in Q.read_text().splitlines() if l.strip() and not l.startswith('#')] if Q.exists() else []
    if not STOP.exists() and state['started'] < len(jobs) and active_workers() < max_parallel() and free_vram_mib() >= min_free_mib():
        job = jobs[state['started']]; parts = job.split()
        cmd = [str(PY), '-B', str(L), '--mode', 'formal', '--task', parts[0], '--layout-id', parts[1], '--parallel', '--waive-admission', *parts[2:]]
        procs.append((subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), job))
        state['started'] += 1; STATE.write_text(json.dumps(state)); log(f'START {job}')
        time.sleep(int(os.environ.get('QUEUE_STAGGER_S','90')))  # stagger model loading / Kit startup
        continue
    if (STOP.exists() or state['started'] >= len(jobs)) and not procs:
        if STOP.exists(): log('STOPPED'); break
    time.sleep(20)
