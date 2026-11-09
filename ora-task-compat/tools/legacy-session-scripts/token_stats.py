"""Sum provider-reported CLI/LLM tokens per experiment batch from every native session audit (includes retried/voided calls)."""
import glob, json, os, time, re
from collections import defaultdict
from pathlib import Path
B = Path('/srv/zrh/.isaac-test-data/work/ora-task-compat')
runs = [Path(p).parent for p in glob.glob(str(B/'*/formal-*/request.json')) + glob.glob(str(B/'*/smoke-*/request.json'))
        + glob.glob(str(B/'generic/*/formal-*/request.json')) + glob.glob(str(B/'generic/*/smoke-*/request.json'))]
agg = defaultdict(lambda: defaultdict(float)); rows = []
for r in runs:
    t0 = os.path.getmtime(r/'request.json')
    if t0 < time.mktime((2026, 11, 2, 0, 0, 0, 0, 0, -1)): continue
    req = json.load(open(r/'request.json')); cfg = json.load(open(r/'config.json')) if (r/'config.json').exists() else {}
    tot = defaultdict(int); unknown = 0; calls = 0
    for f in glob.glob(str(r/'private-cli-audit/*/token_usage.json')):
        u = json.load(open(f)); calls += 1
        kt = u.get('known_totals', {}); cb = u.get('complete_by_field', {})
        if not cb.get('total_tokens'): unknown += 1
        for k in ('input_tokens', 'cached_input_tokens', 'output_tokens', 'reasoning_tokens', 'total_tokens'): tot[k] += kt.get(k, 0) or 0
    if not calls: continue
    model = req.get('model', 'gpt-6-astra'); generic = 'generic' in str(r)
    task = r.parent.name if generic else r.parent.name
    if not generic: label = f'早期 RoboDojo 任务（{task}）'
    elif cfg.get('robot') == 'arx_x5': label = '⑥ ARX X5 真值（Fast）'
    elif cfg.get('privileged_scene_info'): label = '⑤ B601 真值'
    elif cfg.get('model_backends') == 'disabled': label = '④ B601 无 SAM3'
    elif task in ('hang_mugs', 'insert_key', 'fold_clothes', 'solve_equation'): label = f'挂杯/插钥匙/叠衣/解方程（{model}）'
    elif 'terra' in model: label = '② terra 最终版'
    elif t0 < time.mktime((2026, 11, 4, 0, 0, 0, 0, 0, -1)): label = '① astra 自主校准（11-03）'
    else: label = '③ astra 最终版'
    day = time.strftime('%m-%d', time.localtime(t0))
    k = (label, model)
    a = agg[k]; a['runs'] += 1; a['sessions'] += calls; a['unknown'] += unknown; a.setdefault('days', set()); a['days'].add(day)
    for kk, v in tot.items(): a[kk] += v
    rows.append({'run': str(r.relative_to(B)), 'day': day, 'label': label, 'model': model, 'sessions': calls, 'unknown_sessions': unknown, **tot})
json.dump(rows, open('/tmp/zrh-archive/scratchpad/token-stats.json', 'w'), indent=1, ensure_ascii=False)
G = defaultdict(float)
for (label, model), a in sorted(agg.items(), key=lambda kv: min(kv[1]['days'])):
    print(f"{label:28s} {model:14s} days={','.join(sorted(a['days']))} runs={int(a['runs'])} sessions={int(a['sessions'])} unknown={int(a['unknown'])} "
          f"input={a['input_tokens']/1e6:.1f}M cached={a['cached_input_tokens']/1e6:.1f}M output={a['output_tokens']/1e6:.2f}M reasoning={a['reasoning_tokens']/1e6:.2f}M total={a['total_tokens']/1e6:.1f}M")
    for kk in ('input_tokens', 'cached_input_tokens', 'output_tokens', 'total_tokens', 'runs', 'sessions'): G[kk] += a[kk]
print('ALL', {k: (round(v/1e6, 1) if 'tokens' in k else int(v)) for k, v in G.items()})
D = defaultdict(float)
for x in rows: D[(x['day'], x['model'])] += x.get('total_tokens', 0)
for k in sorted(D): print(k, round(D[k]/1e6, 1), 'M')
