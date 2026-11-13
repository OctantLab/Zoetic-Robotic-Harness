"""Start ONE no-model B601 simulation that performs a single small push probe (host bench mode).

Usage:  sim_probe_launch.py --task push_T --layout-id 36 [--arm left] [--enable-active-probe] [--push-m 0.010]

Runs the main working copy's launch_formal.py unchanged (mode calibration, model back-ends disabled) and only swaps
the worker script for tools/sim_probe_worker.py.  Without --enable-active-probe the robot observes and plans but
does not touch anything.  Check GPU memory and COORDINATION.md before starting.
"""
import argparse, os, runpy, subprocess, sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument('--task', default='push_T'); ap.add_argument('--layout-id', default='36'); ap.add_argument('--arm', default='left')
ap.add_argument('--enable-active-probe', action='store_true'); ap.add_argument('--push-m', type=float, default=0.010)
ap.add_argument('--harness-dir', default='/srv/zrh/work/ora-task-compat/robodojo_generic')
a = ap.parse_args()
GEN = Path(a.harness_dir)
_call = subprocess.call

def call(cmd, *args, **kw):
    if isinstance(cmd, (list, tuple)) and len(cmd) > 2 and str(cmd[2]).endswith('formal_worker.py'):
        cmd = [cmd[0], cmd[1], str(PKG / 'tools/sim_probe_worker.py'), *cmd[3:]]
        env = dict(kw.get('env') or os.environ)
        env.update(ACTIVE_PROBE_DIR=str(PKG), ACTIVE_PROBE_HARNESS_DIR=str(GEN), ACTIVE_PROBE_ENABLE='1' if a.enable_active_probe else '0', ACTIVE_PROBE_PUSH_M=str(a.push_m))
        kw['env'] = env
    return _call(cmd, *args, **kw)

subprocess.call = call
sys.path.insert(0, str(GEN))
sys.argv = [str(GEN / 'launch_formal.py'), '--mode', 'calibration', '--task', a.task, '--layout-id', str(a.layout_id), '--parallel', '--robot', 'b601',
            '--model-backends', 'disabled', '--calibration-plans', 'active_probe', '--calibration-arms', a.arm]
os.chdir(GEN.parents[2])
runpy.run_path(str(GEN / 'launch_formal.py'), run_name='__main__')
