"""ARX X5 (RoboDojo native) vs B601-RS, both astra/high + no SAM3 + scene_truth oracle + grasp journal (11-06)."""
import glob, gzip, html, json, os, re
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

S = Path('/tmp/zrh-archive/scratchpad')
G = Path('/srv/zrh/.isaac-test-data/work/ora-task-compat/generic')
OUT = G / 'delivery-arx-oracle-20261106'; OUT.mkdir(exist_ok=True)
NAMES = {'arrange_largest_number': '排列最大数字', 'play_tic_tac_toe': '井字棋', 'press_by_number': '按数字按键', 'deposit_coin': '投硬币',
         'plug_in_charger': '插充电器', 'insert_tubes': '插试管', 'push_T': '推 T 形块', 'play_Xylophone': '敲木琴', 'sweep_blocks': '扫方块',
         'store_laptop_and_headphones': '收纳笔记本与耳机', 'make_toast': '烤面包', 'organize_table': '整理桌面'}
# Pad-centre offset ahead of the controlled frame along local +X.
PAD = {'arx_x5': .1501, 'b601': -.0075}
INVALID = {
    'formal-630de608': 'ARX 井字棋 s23（首轮）：第 4 路启动导致 GPU 显存耗尽，PhysX 报 CUDA 错误后停止模拟，判无效并终止，已重跑',
    'formal-6540362d': 'ARX 插试管 s47（首轮）：三路并行时运行中显存增长导致 CUDA OOM（PhysX code 2），模拟停止，判无效并终止，已重跑',
}
STARTUP_FAILS = 18  # first ARX queue: 4th-lane launches died at Kit/CUDA init (no model call); all re-queued


def esc(x): return html.escape(str(x))
def write(p, text):
    data = text.encode(); open(p, 'ab').close()
    with open(p, 'r+b') as f: f.write(data); f.truncate(len(data))


def physics(r, robot):
    """Max lift per object, and lift while within 6 cm of a pad centre (held) sustained >= 1 s sim."""
    first, mx, held = {}, {}, {}
    pad = PAD[robot]
    p = r/'private-physics.jsonl.gz'
    if not p.exists(): return 0., 0., ''
    try:
        for l in gzip.open(p, 'rt'):
            row = json.loads(l)
            pads = []
            for v in (row.get('robot') or {}).get('end_effectors', {}).values():
                q = v['pose_xyz_xyzw']; pads.append(np.array(q[:3]) + pad * Rotation.from_quat(q[3:]).as_matrix()[:, 0])
            for b in row.get('blocks', []):
                q = np.array(b['position_m']); lab = b['label']; first.setdefault(lab, q)
                dz = float(q[2] - first[lab][2]); mx[lab] = max(mx.get(lab, 0.), dz)
                near = pads and min(np.linalg.norm(q - x) for x in pads) < .06
                h = held.setdefault(lab, {'start': None, 'best': 0., 'dz': 0.})
                if dz > .05 and near:
                    if h['start'] is None: h['start'] = row['step']
                    if row['step'] - h['start'] >= 250: h['best'] = max(h['best'], dz)
                else: h['start'] = None
    except (EOFError, OSError): pass
    lift = max(mx.values(), default=0.)
    bl = max(held, key=lambda k: held[k]['best'], default='')
    return lift, (held[bl]['best'] if bl else 0.), (bl if bl and held[bl]['best'] > 0 else '')


def stats(task, run):
    r = G/task/run; t = json.load(open(r/'trial-report.json')); cfg = json.load(open(r/'config.json')); req = json.load(open(r/'request.json'))
    robot = cfg.get('robot', 'b601')
    acts = [json.load(open(f)).get('result', {}) or {} for f in glob.glob(str(r/'action-results/*.json'))]
    ik = sum(1 for a in acts if str(a.get('failure_code', '')).startswith('ik_failed'))
    lift, held, held_obj = physics(r, robot)
    calls = sorted(glob.glob(str(r/'calls/*.json')))
    last = json.load(open(calls[-1]))['output']['report'].get('judgement', '') if calls else ''
    ls = json.load(open(r/'launch-status.json'))
    tok = Counter()
    for c in json.load(open(r/'token-usage.json')):
        u = c.get('usage') or {}
        if all((u.get('complete_by_field') or {}).get(k) for k in ('input_tokens', 'output_tokens', 'total_tokens')):
            for k, v in u['known_totals'].items(): tok[k] += v
    secs = [json.load(open(f))['elapsed_seconds'] for f in glob.glob(str(r/'private-cli-audit/*/call_timing.json'))]
    tiers = Counter()
    for f in glob.glob(str(r/'private-cli-audit/*/token_usage.json')):
        for m in re.findall(r'"service_tier":\s*"(\w+)"', open(f).read()): tiers[m] += 1
    tag = f'{task}-seed{cfg["layout_id"]}-{robot}'
    vr = r/'review-video'; vids = []
    for cam in ('head', 'left_wrist', 'right_wrist'):
        src = vr/f'{cam}-motion-only.mp4'
        if src.exists():
            dst = OUT/f'{tag}-{cam}.mp4'
            if not dst.exists(): os.link(src, dst)
            vids.append(dst.name)
    try:
        hist = [json.loads(p.read_text()) for p in sorted((r/'public/history').glob('round-*.json'))]
        truth = sum(1 for h in hist for x in h.get('tool_results', []) if x.get('name') == 'scene_truth')
    except Exception: truth = None
    j = r/'public/memory/grasp-journal.md'
    return {'task': task, 'seed': cfg['layout_id'], 'run': run, 'robot': robot, 'model': req['model'], 'speed': req.get('speed', 'standard'),
            'reward': t['offline_evaluation']['original_reward'][0], 'termination': t['termination'], 'calls': t.get('model_calls'),
            'acts': len(acts), 'ik': ik, 'lift_mm': round(lift*1000), 'held_mm': round(held*1000), 'held_obj': held_obj,
            'minutes': round((ls['finished']-os.path.getmtime(r/'config.json'))/60, 1), 'tokens': tok.get('total_tokens', 0),
            'call_s_median': float(np.median(secs)) if secs else None, 'call_s_mean': float(np.mean(secs)) if secs else None,
            'request_tiers': dict(tiers), 'truth_calls': truth, 'journal': j.read_text(errors='replace') if j.exists() else '',
            'last': last, 'videos': vids}


prev = json.load(open(G/'delivery-oracle-20261106/summary.json'))
b601 = {tuple(r['key']): r['oracle']['run'] for r in prev if r.get('oracle')}
arx = {}
for log in ('queue-arx-log.txt', 'queue-arx2-log.txt'):
    for m in re.finditer(r'DONE (\w+) (\d+) \S.*? rc=0 run=\S+/generic/(\w+)/(formal-[0-9a-f]+)', (S/log).read_text()):
        task, seed, _, run = m.groups()
        if run not in INVALID and (G/task/run/'trial-report.json').exists(): arx[(task, int(seed))] = run
# Started by the first arx2 runner instance, which was restarted (gate change) before they ended.
for task, seed, run in (('play_tic_tac_toe', 72, 'formal-9fa8e1fa'), ('play_tic_tac_toe', 23, 'formal-feb8aca9')):
    arx.setdefault((task, seed), run)
keys = sorted(b601, key=lambda k: (list(NAMES).index(k[0]), k[1]))
rows = [{'key': k, 'b601': stats(k[0], b601[k]), 'arx': stats(k[0], arx[k]) if k in arx else None} for k in keys]
NOTES = json.load(open(S/'arx-notes.json')) if (S/'arx-notes.json').exists() else {}

css = """:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6a66;--line:#e2dfd7;--card:#fff;--ok:#1f7a4d;--bad:#b3261e}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#a3a19a;--line:#33322f;--card:#1f1f1d;--ok:#5cc98f;--bad:#f2867d}}
body{background:var(--bg);color:var(--fg);font:15px/1.6 system-ui,'Noto Sans CJK SC',sans-serif;margin:0;padding:24px 16px}main{max-width:1100px;margin:auto}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:32px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}h3{font-size:16px;margin:20px 0 8px}
.mut{color:var(--mut)}table{border-collapse:collapse;width:100%;margin:8px 0;font-size:13px}td,th{border:1px solid var(--line);padding:5px 7px;text-align:left;vertical-align:top}th{background:var(--card)}
.wrap{overflow-x:auto}video{max-width:100%;border-radius:6px;border:1px solid var(--line)}.vids{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:8px}
details{border:1px solid var(--line);border-radius:6px;padding:6px 10px;margin:6px 0;background:var(--card)}summary{cursor:pointer}"""
h = [f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ARX 与 B601 对照</title><style>{css}</style></head><body><main>',
     '<h1>RoboDojo 12 任务 · 机器人本体对照：RoboDojo 原生 ARX X5 vs B601-RS</h1>',
     '<p class="mut">同一组 22 个 task/seed · 两列配置相同：gpt-6-astra/high、无 SAM3/CGN、scene_truth 真值（用户明确要求的隔离规则例外，不含奖励/成功判定）、reach_map、抓取日志、CLI 8 GiB、40 轮/3600 秒、豁免准入、非官方基准。'
     '差异：机器人（ARX 原生资产与相机、100 N 夹爪 vs B601 替换、30 N）；ARX 列 CLI 请求 Fast 服务档（service_tier=priority）；并行数 ARX 2–3 路、B601 4 路。</p>',
     '<h2>结论</h2>', NOTES.get('conclusion_html', '')]


def agg(col):
    xs = [r[col] for r in rows if r[col]]
    if not xs: return {}
    cs = [x['call_s_median'] for x in xs if x['call_s_median']]
    return {'n': len(xs), 'reward': sum(x['reward'] > 0 for x in xs), 'acts': np.median([x['acts'] for x in xs]), 'ik': sum(x['ik'] for x in xs),
            'lifted': sum(x['lift_mm'] > 50 for x in xs), 'held': sum(x['held_mm'] > 50 for x in xs), 'min': np.mean([x['minutes'] for x in xs]),
            'calls': np.mean([x['calls'] or 0 for x in xs]), 'call_s': np.median(cs) if cs else 0, 'tok': np.mean([x['tokens'] for x in xs])}
h.append('<h2>汇总</h2><table><tr><th>机器人</th><th>运行数</th><th>原版奖励 &gt;0</th><th>动作数中位</th><th>IK 失败合计</th><th>有物体抬起 &gt;50 mm</th>'
         '<th>夹持抬起 &gt;50 mm 且 ≥1 s</th><th>平均模型轮数</th><th>单次模型调用中位耗时</th><th>平均用时</th><th>平均 tokens</th></tr>')
for col, label in (('b601', 'B601-RS（替换）'), ('arx', 'ARX X5（原生）')):
    a = agg(col)
    if a: h.append(f'<tr><td>{label}</td><td>{a["n"]}</td><td>{a["reward"]}</td><td>{a["acts"]:.0f}</td><td>{a["ik"]}</td><td>{a["lifted"]}</td><td>{a["held"]}</td>'
                   f'<td>{a["calls"]:.1f}</td><td>{a["call_s"]:.0f} 秒</td><td>{a["min"]:.1f} 分钟</td><td>{a["tok"]:,.0f}</td></tr>')
h.append('</table><p class="mut">“有物体抬起”：宿主私有刚体记录中任一物体相对初始高度的最大升高（含被碰飞、被拨起）。“夹持抬起”：物体升高 &gt;50 mm 时距某一夹爪指垫中心 &lt;6 cm，且连续 ≥1 s 仿真时间——更接近“随夹爪移动”，但仍以视频为准。</p>')
h.append(NOTES.get('video_review_html', ''))
h.append('<h2>逐个 task/seed 对比</h2><div class="wrap"><table><tr><th>任务 / seed</th><th>机器人</th><th>奖励</th><th>动作</th><th>IK 失败</th><th>最大抬升</th><th>夹持抬起</th><th>模型轮数</th><th>用时</th><th>终止</th><th>模型最后判断</th></tr>')
for r in rows:
    task, seed = r['key']; first = True
    for col, label in (('b601', 'B601'), ('arx', 'ARX X5')):
        x = r[col]
        if not x: continue
        name = f'<td rowspan="2">{NAMES[task]}<br>seed {seed}</td>' if first else ''; first = False
        held = f'{x["held_mm"]} mm<br><span class="mut">{esc(x["held_obj"])}</span>' if x['held_mm'] else '—'
        h.append(f'<tr>{name}<td>{label}<br><span class="mut">{esc(x["run"])} · scene_truth {x["truth_calls"]} 次</span></td><td>{x["reward"]:.0f}</td><td>{x["acts"]}</td><td>{x["ik"]}</td>'
                 f'<td>{x["lift_mm"]} mm</td><td>{held}</td><td>{x["calls"]}</td><td>{x["minutes"]}</td><td>{esc(x["termination"])}</td><td>{esc(x["last"][:200])}</td></tr>')
h.append('</table></div>')
h.append('<h2>Fast 服务档</h2>' + NOTES.get('speed_html', ''))
h.append('<h2>模型的抓取思考（ARX 运行汇总）</h2>' + NOTES.get('journal_html', ''))
h.append('<h2>抓取日志原文（ARX 运行，模型在本运行 /memory/grasp-journal.md 中自行记录）</h2>')
for r in rows:
    if r['arx'] and r['arx']['journal']:
        h.append(f'<details><summary>{NAMES[r["key"][0]]} seed {r["key"][1]} · {len(r["arx"]["journal"])//1024} KB</summary><pre style="white-space:pre-wrap;font-size:12px">{esc(r["arx"]["journal"])}</pre></details>')
h.append(f'<h2>无效 / 重跑</h2><ul><li>首个 ARX 队列四路并行：第 4 路启动时显存不足，{STARTUP_FAILS} 个运行在 Kit/CUDA 初始化阶段失败（未发起模型调用），全部重新排队。</li>'
         + ''.join(f'<li>{esc(k)}：{esc(v)}</li>' for k, v in INVALID.items()) + '</ul>')
h.append('<h2>视频（顶部相机；腕部视频在同一目录）</h2>')
for r in rows:
    task, seed = r['key']; h.append(f'<h3>{NAMES[task]} seed {seed}</h3><div class="vids">')
    for col, label in (('b601', 'B601'), ('arx', 'ARX X5')):
        x = r[col]
        if x and x['videos']: h.append(f'<div><div class="mut">{label}</div><video controls muted playsinline src="{x["videos"][0]}"></video></div>')
        elif x: h.append(f'<div class="mut">{label}：无动作视频</div>')
    h.append('</div>')
h.append('<h2>局限</h2><ul><li>每个 task/seed 每种机器人 1 次运行，不构成成功率；非官方基准。</li>'
         '<li>机器人对比包含本体、夹爪力（100 N vs 30 N）、相机安装与布局适配（原版布局按 ARX 设计）的整体差异，不能单独归因。</li>'
         '<li>ARX 运行使用 RoboDojo 原生手指碰撞球与工具运行时；B601 专用修正（精细手指球、1.5 mm 指端余量、扁平斜向候选）未移植（本组不使用抓取候选工具）。</li>'
         '<li>ARX 列请求 Fast 服务档，B601 列为默认档；模型轮次耗时差异不全是机器人造成。</li>'
         '<li>真值实验是隔离规则的明确例外，只用于对照。</li></ul></main></body></html>')
write(OUT/'REPORT.html', '\n'.join(h))
write(OUT/'summary.json', json.dumps([{**r, 'b601': {k: v for k, v in r['b601'].items() if k != 'journal'},
                                        'arx': ({k: v for k, v in r['arx'].items() if k != 'journal'} if r['arx'] else None)} for r in rows],
                                       ensure_ascii=False, indent=1, default=str))
print(OUT, len(rows), sum(1 for r in rows if r['arx']))
