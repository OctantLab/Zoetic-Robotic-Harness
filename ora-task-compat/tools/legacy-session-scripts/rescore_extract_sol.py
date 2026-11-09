"""Compact per-run action timeline for independent re-scoring (host-side, offline; uses private physics)."""
import glob, gzip, json, sys
from pathlib import Path
import numpy as np

G = Path('/srv/zrh/.isaac-test-data/work/ora-task-compat/generic')
OUT = G/'delivery-rescore-20261108/timelines'; OUT.mkdir(parents=True, exist_ok=True)
M = json.load(open('/tmp/zrh-archive/scratchpad/rescore-manifest-sol.json'))
R3 = lambda v: [round(float(x), 3) for x in v]


def short_args(name, a):
    if not isinstance(a, dict): return a
    if name in ('move_pose', 'move_to'):
        t = a.get('targets', {})
        return {arm: {k: (R3(v) if isinstance(v, list) and len(v) <= 4 and all(isinstance(x, (int, float)) for x in v) else v)
                      for k, v in (x.items() if isinstance(x, dict) else {}) if k in ('position_m', 'position_mode', 'orientation_xyzw', 'interaction', 'delta_m')}
                for arm, x in t.items()} if t else {k: v for k, v in a.items() if k != 'targets'}
    s = json.dumps(a, ensure_ascii=False)
    return a if len(s) < 300 else s[:300] + '…'


def physics(run):
    per, first, last, rows = {}, {}, {}, 0
    p = run/'private-physics.jsonl.gz'
    if not p.exists(): return per, first, last
    try:
        for l in gzip.open(p, 'rt'):
            row = json.loads(l); rows += 1; aid = row.get('action_id')
            bl = {b['label']: np.array(b['position_m']) for b in row.get('blocks', [])}
            for k, v in bl.items(): first.setdefault(k, v); last[k] = v
            if not aid: continue
            d = per.setdefault(aid, {'start': bl, 'zmax': {k: v[2] for k, v in bl.items()}, 'steps': [row['step'], row['step']]})
            d['end'] = bl; d['steps'][1] = row['step']
            for k, v in bl.items(): d['zmax'][k] = max(d['zmax'].get(k, v[2]), v[2])
            d['fingers'] = {a: R3(v.get('gripper_finger_qpos', [])) for a, v in row['robot']['end_effectors'].items()}
    except (EOFError, OSError): pass
    eff = {}
    for aid, d in per.items():
        moved = {}
        for k in d['end']:
            if k in d['start']:
                disp = float(np.linalg.norm(d['end'][k] - d['start'][k])); rise = float(d['zmax'][k] - d['start'][k][2])
                if disp > .005 or rise > .005:
                    moved[k] = {'disp_mm': round(disp*1000), 'max_rise_mm': round(rise*1000), 'end_z_vs_initial_mm': round((d['end'][k][2] - first[k][2])*1000)}
        eff[aid] = {'objects_moved': moved, 'sim_s': round((d['steps'][1]-d['steps'][0])*.004, 2), 'fingers_end': d.get('fingers')}
    return eff, first, last


def extract(cfg, item):
    run = G/item['task']/item['run']
    eff, first, last = physics(run)
    rounds = []
    for h in sorted((run/'public/history').glob('round-*.json')):
        try: x = json.loads(h.read_text())
        except Exception: continue
        tools = []
        for t in x.get('tool_results', []):
            res = t.get('result') or {}
            ar = res.get('action_result') if isinstance(res, dict) else None
            row = {'tool': t.get('name'), 'args': short_args(t.get('name'), t.get('arguments'))}
            if isinstance(res, dict) and 'error' in res: row['error'] = str(res['error'])[:200]
            if ar:
                inner = ar.get('result', ar)
                row.update(action_id=ar.get('action_id'), status=inner.get('execution_status') or ar.get('state'),
                           failure=inner.get('failure_code') or (ar.get('error') or {}).get('code'), wall_s=round(ar.get('wall_seconds') or 0, 1))
                if ar.get('action_id') in eff: row['effect'] = eff[ar['action_id']]
            elif isinstance(res, dict) and res.get('tool_result', {}).get('status') in ('refused', 'rejected'):
                row['status'] = res['tool_result']['status']
            tools.append(row)
        rep = x.get('report', {})
        rounds.append({'round': x.get('round'), 'judgement': rep.get('judgement', '')[:300], 'next_action': rep.get('next_action', '')[:200],
                       'previous_result': rep.get('previous_result', '')[:250], 'tools': tools})
    t = json.load(open(run/'trial-report.json'))
    secs = sorted((json.load(open(f))['started_at'], json.load(open(f))['elapsed_seconds']) for f in glob.glob(str(run/'private-cli-audit/*/call_timing.json')))
    out = {'config': cfg, 'task': item['task'], 'seed': item['seed'], 'run': item['run'],
           'instruction': json.load(open(run/'task-instruction.json'))['instruction'] if (run/'task-instruction.json').exists() else None,
           'termination': t.get('termination'), 'model_calls': t.get('model_calls'), 'original_reward': t['offline_evaluation']['original_reward'],
           'model_call_seconds_total': round(sum(s for _, s in secs)), 'model_call_seconds_median': round(float(np.median([s for _, s in secs])), 1) if secs else None,
           'objects_initial_m': {k: R3(v) for k, v in first.items()}, 'objects_final_m': {k: R3(v) for k, v in last.items()},
           'review_video_dir': str(run/'review-video'), 'grasp_journal': str(run/'public/memory/grasp-journal.md') if (run/'public/memory/grasp-journal.md').exists() else None,
           'rounds': rounds}
    p = OUT/f'{cfg}__{item["task"]}__s{item["seed"]}.json'
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return p


if __name__ == '__main__':
    n = 0
    for cfg, items in M.items():
        for it in items:
            try: extract(cfg, it); n += 1
            except Exception as e: print('FAIL', cfg, it, repr(e))
    print('wrote', n)
