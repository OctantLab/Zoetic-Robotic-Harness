"""Worker wrapper: the stock formal_worker.py with one extra host bench plan, `active_probe`.

No shared harness file is edited.  The plan is attached to calibration_bench.Bench at start-up and then the
unchanged worker runs.  The probe code is sensor-only; the host-private snapshot is taken around it, here.
"""
import json, os, runpy, sys
from pathlib import Path

GEN = Path(os.environ['ACTIVE_PROBE_HARNESS_DIR']); PKG = Path(os.environ['ACTIVE_PROBE_DIR'])
sys.path.insert(0, str(GEN)); sys.path.append(str(PKG))
import calibration_bench
from adapters.harness_live import plan_active_probe


def _plan(self, arms):
    host = None
    try:
        from host_eval import live_recorder
        host = live_recorder.snapshot(self.s)
    except Exception as exc: host_err = repr(exc)
    result = plan_active_probe(self, arms)                 # sensor-only
    try:
        from host_eval import live_recorder
        after = live_recorder.snapshot(self.s)
        full = json.loads((self.run / 'active-probe-result.json').read_text())
        (self.run / 'private-active-probe-host.json').write_text(json.dumps({'note': 'HOST-PRIVATE simulator internal state; not for tools or models',
            'before': host, 'after': after, 'compare': live_recorder.compare(host, after, full)}, indent=1, default=float))
    except Exception as exc:
        (self.run / 'private-active-probe-host.json').write_text(json.dumps({'error': repr(exc)}))
    return result


calibration_bench.Bench.plan_active_probe = _plan
sys.argv[0] = str(GEN / 'formal_worker.py')
runpy.run_path(str(GEN / 'formal_worker.py'), run_name='__main__')
