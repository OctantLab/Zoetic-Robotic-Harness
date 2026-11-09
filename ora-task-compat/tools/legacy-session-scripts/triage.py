"""Host-only triage of a generic formal run: start problems, termination, reward, actions, refusals, object motion."""
import glob, gzip, json, os, re, sys
from collections import Counter
from pathlib import Path
import numpy as np

for run in map(Path, sys.argv[1:]):
    cfg = json.loads((run/'config.json').read_text()); print(f'===== {cfg["task"]} seed {cfg["layout_id"]} {run.name}')
    log = (run/'worker.log').read_text(errors='replace') if (run/'worker.log').exists() else ''
    for pat in ('did not settle', 'Unstable envs', 'cooking failure', 'triangulation data request failed', 'Traceback', 'RobodojoError', 'at capacity', 'runtime_fault'):
        n = log.count(pat)
        if n: print(f'  log: {pat} x{n}')
    tb = log.rfind('Traceback')
    if tb >= 0: print('  last traceback tail:', log[tb:tb+1500].splitlines()[-3:])
    rep = run/'trial-report.json'
    if rep.exists():
        t = json.loads(rep.read_text()); ev = t.get('offline_evaluation') or {}
        print('  termination', t.get('termination'), 'calls', t.get('model_calls'), 'reward', ev.get('original_reward'), 'error', (t.get('error') or '')[-300:])
        print('  tools', dict(Counter(t.get('tools_executed') or []).most_common()))
    acts = [json.load(open(f)).get('result', {}) for f in sorted(glob.glob(str(run/'action-results/*.json')), key=os.path.getmtime)]
    print('  actions', dict(Counter((a.get('action'), a.get('execution_status'), a.get('failure_code')) for a in acts).most_common()))
    errs = Counter()
    for f in glob.glob(str(run/'private-tool-errors/*.json')):
        e = json.load(open(f)); errs[(e['name'], e['error'][:140])] += 1
    if errs: print('  tool errors', dict(errs.most_common(8)))
    ev = [json.loads(l) for l in open(run/'private-tool-events.jsonl')] if (run/'private-tool-events.jsonl').exists() else []
    codes = Counter(((x.get('tool') or x.get('name')), (x.get('error') or {}).get('code') if isinstance(x.get('error'), dict) else None) for x in ev if x.get('error'))
    if codes: print('  tool refusals', dict(codes))
    gp = [x for x in ev if (x.get('tool') or x.get('name')) == 'grasp_plan']
    if gp:
        cs = [c for x in gp for c in (x.get('result') or {}).get('candidates', [])]
        print(f'  grasp_plan x{len(gp)} candidates {len(cs)} reachable {sum(bool((c.get("ik_reachability") or {}).get("reachable")) for c in cs)}')
    p = run/'private-physics.jsonl.gz'
    if p.exists():
        first, mx, last = {}, {}, {}
        try:
            for line in gzip.open(p, 'rt'):
                r = json.loads(line)
                for b in r.get('blocks', []):
                    q = np.asarray(b['position_m'], float); l = b['label']; first.setdefault(l, q)
                    mx[l] = max(mx.get(l, 0), float(q[2] - first[l][2]), float(np.linalg.norm(q[:2] - first[l][:2])) * 0); last[l] = q
        except (EOFError, OSError): pass
        moved = {l: (round(mx[l]*1000), round(float(np.linalg.norm(last[l][:2]-first[l][:2]))*1000), round(float(last[l][2]-first[l][2])*1000)) for l in first if mx[l] > .01 or np.linalg.norm(last[l][:2]-first[l][:2]) > .02}
        print('  objects moved (max_rise_mm, final_xy_mm, final_dz_mm):', moved or 'none')
    calls = sorted(glob.glob(str(run/'calls/*.json')))
    for f in calls[-2:]:
        print('  judgement', Path(f).stem, json.load(open(f))['output']['report'].get('judgement', '')[:300])
