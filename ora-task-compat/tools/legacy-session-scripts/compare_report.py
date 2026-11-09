"""Three-way comparison report: astra original (11-03), astra final harness, terra final harness (11-04/05)."""
import glob, gzip, html, json, os, re, shutil
from collections import Counter
from pathlib import Path
import numpy as np

S = Path('/tmp/zrh-archive/scratchpad')
G = Path('/srv/zrh/.isaac-test-data/work/ora-task-compat/generic')
OUT = G / 'delivery-compare-20261105'; OUT.mkdir(exist_ok=True)
NAMES = {'arrange_largest_number': '排列最大数字', 'play_tic_tac_toe': '井字棋', 'press_by_number': '按数字按键', 'deposit_coin': '投硬币',
         'plug_in_charger': '插充电器', 'insert_tubes': '插试管', 'push_T': '推 T 形块', 'play_Xylophone': '敲木琴', 'sweep_blocks': '扫方块',
         'store_laptop_and_headphones': '收纳笔记本与耳机', 'make_toast': '烤面包', 'organize_table': '整理桌面'}
FINAL_YESTERDAY = {'formal-215c13e6', 'formal-0a1aaf2c', 'formal-27edfdc7', 'formal-abc96476'}
INVALID = {'formal-90adbeac': 'astra 最终版井字棋 s23：recover_motion(home) 张量尺寸异常导致会话中止，已重跑', 'formal-c6cb8030': 'astra 最终版井字棋 s23 重跑：第 24 轮模型工具参数非法 JSON 导致 worker 中止（已修复为工具拒绝），再次重跑'}


def esc(x): return html.escape(str(x))
def write(p, text):
    data = text.encode(); open(p, 'ab').close()
    with open(p, 'r+b') as f: f.write(data); f.truncate(len(data))


def stats(task, run):
    r = G/task/run; t = json.load(open(r/'trial-report.json')); cfg = json.load(open(r/'config.json')); req = json.load(open(r/'request.json'))
    acts = [json.load(open(f)).get('result', {}) for f in glob.glob(str(r/'action-results/*.json'))]
    ik = sum(1 for a in acts if str(a.get('failure_code', '')).startswith('ik_failed'))
    gx = sum(1 for a in acts if a.get('action') == 'grasp_execute' and a.get('execution_status') == 'completed')
    first, mx = {}, {}
    p = r/'private-physics.jsonl.gz'
    if p.exists():
        try:
            for l in gzip.open(p, 'rt'):
                for b in json.loads(l).get('blocks', []):
                    q = np.array(b['position_m']); first.setdefault(b['label'], q); mx[b['label']] = max(mx.get(b['label'], 0.), float(q[2]-first[b['label']][2]))
        except (EOFError, OSError): pass
    lift = max(mx.values(), default=0.)
    calls = sorted(glob.glob(str(r/'calls/*.json')))
    last = json.load(open(calls[-1]))['output']['report'].get('judgement', '') if calls else ''
    ls = json.load(open(r/'launch-status.json'))
    tok = Counter()
    for c in json.load(open(r/'token-usage.json')):
        u = c.get('usage') or {}
        if all((u.get('complete_by_field') or {}).get(k) for k in ('input_tokens', 'output_tokens', 'total_tokens')):
            for k, v in u['known_totals'].items(): tok[k] += v
    tag = f'{task}-seed{cfg["layout_id"]}-{"terra" if "terra" in req["model"] else "astra"}'
    vr = r/'review-video'; vids = []
    for cam in ('head', 'left_wrist', 'right_wrist'):
        src = vr/f'{cam}-motion-only.mp4'
        if src.exists():
            dst = OUT/f'{tag}-{cam}.mp4'
            if not dst.exists(): os.link(src, dst)
            vids.append(dst.name)
    return {'task': task, 'seed': cfg['layout_id'], 'run': run, 'model': req['model'], 'reward': t['offline_evaluation']['original_reward'][0],
            'termination': t['termination'], 'calls': t.get('model_calls'), 'acts': len(acts), 'ik': ik, 'grasp_ok': gx, 'lift_mm': round(lift*1000),
            'minutes': round((ls['finished']-os.path.getmtime(r/'config.json'))/60, 1), 'tokens': tok.get('total_tokens', 0), 'last': last, 'videos': vids}


# Gather runs
y = json.load(open(G/'delivery-batch2-20261104/summary.json'))
orig = {(s['task'], s['seed']): s['run'] for s in y}
log = (S/'queue-terra2-log.txt').read_text()
terra, astra_final = {}, {}
for m in re.finditer(r'DONE (\w+) (\d+) --reach-map( --model gpt-6\.1-terra)? rc=-?\d+ run=\S+/generic/(\w+)/(formal-[0-9a-f]+)', log):
    task, seed, is_terra, _, run = m.groups()
    if run in INVALID or not (G/task/run/'trial-report.json').exists(): continue
    (terra if is_terra else astra_final)[(task, int(seed))] = run
for k, run in orig.items():
    if run in FINAL_YESTERDAY: astra_final.setdefault(k, run)
keys = sorted(orig, key=lambda k: (list(NAMES).index(k[0]), k[1]))
rows = []
for k in keys:
    rows.append({'key': k, 'orig': stats(k[0], orig[k]) if k in orig else None,
                 'final': stats(k[0], astra_final[k]) if k in astra_final else None,
                 'terra': stats(k[0], terra[k]) if k in terra else None})
NOTES = json.load(open(S/'compare-notes.json')) if (S/'compare-notes.json').exists() else {'conclusion_html': ''}

css = """:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6a66;--line:#e2dfd7;--card:#fff;--ok:#1f7a4d;--bad:#b3261e;--warn:#9a6700}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#a3a19a;--line:#33322f;--card:#1f1f1d;--ok:#5cc98f;--bad:#f2867d;--warn:#e3b341}}
body{background:var(--bg);color:var(--fg);font:15px/1.6 system-ui,'Noto Sans CJK SC',sans-serif;margin:0;padding:24px 16px}main{max-width:1100px;margin:auto}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:32px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}h3{font-size:16px;margin:20px 0 8px}
.mut{color:var(--mut)}table{border-collapse:collapse;width:100%;margin:8px 0;font-size:13px}td,th{border:1px solid var(--line);padding:5px 7px;text-align:left;vertical-align:top}th{background:var(--card)}
.wrap{overflow-x:auto}video{max-width:100%;border-radius:6px;border:1px solid var(--line)}.vids{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:8px}
details{border:1px solid var(--line);border-radius:6px;padding:6px 10px;margin:6px 0;background:var(--card)}summary{cursor:pointer}.good{color:var(--ok);font-weight:600}"""
h = [f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>模型与 harness 对比</title><style>{css}</style></head><body><main>',
     '<h1>RoboDojo 12 任务 · astra 原始 / astra 最终版 / terra 最终版 对比</h1>',
     '<p class="mut">B601-RS 双臂 · 同一组 22 个 task/seed · “最终版 harness” = 11-03 自主校准的 9 项通用修正 + reach_map 工具 · astra = gpt-6-astra/high，terra = gpt-6.1-terra/high · 两路并行 · 40 轮/3600 秒 · 豁免准入 · 非官方基准</p>',
     '<h2>结论</h2>', NOTES.get('conclusion_html', '')]

def agg(col):
    xs = [r[col] for r in rows if r[col]]
    if not xs: return {}
    return {'n': len(xs), 'reward': sum(x['reward'] > 0 for x in xs), 'acts': np.median([x['acts'] for x in xs]), 'ik': sum(x['ik'] for x in xs),
            'grasp': sum(x['grasp_ok'] for x in xs), 'lifted': sum(x['lift_mm'] > 50 for x in xs), 'min': np.mean([x['minutes'] for x in xs]),
            'tok': np.mean([x['tokens'] for x in xs])}
h.append('<h2>汇总</h2><table><tr><th>配置</th><th>运行数</th><th>原版奖励 &gt;0</th><th>动作数中位</th><th>IK 失败合计</th><th>成功抓取执行合计</th><th>有物体抬起 &gt;50 mm 的运行</th><th>平均用时</th><th>平均 tokens</th></tr>')
for col, label in (('orig', 'astra 原始（11-03，修正逐步加入）'), ('final', 'astra 最终版 harness'), ('terra', 'terra 最终版 harness')):
    a = agg(col)
    if a: h.append(f'<tr><td>{label}</td><td>{a["n"]}</td><td>{a["reward"]}</td><td>{a["acts"]:.0f}</td><td>{a["ik"]}</td><td>{a["grasp"]}</td><td>{a["lifted"]}</td><td>{a["min"]:.1f} 分钟</td><td>{a["tok"]:,.0f}</td></tr>')
h.append('</table>')

h.append('<h2>逐个 task/seed 对比</h2><div class="wrap"><table><tr><th>任务 / seed</th><th>配置</th><th>奖励</th><th>动作</th><th>IK 失败</th><th>成功抓取</th><th>最大抬升</th><th>用时</th><th>模型最后判断</th></tr>')
for r in rows:
    task, seed = r['key']; first = True
    for col, label in (('orig', 'astra 原始'), ('final', 'astra 最终版'), ('terra', 'terra 最终版')):
        x = r[col]
        if not x: continue
        name = f'<td rowspan="3">{NAMES[task]}<br>seed {seed}</td>' if first else ''; first = False
        h.append(f'<tr>{name}<td>{label}<br><span class="mut">{esc(x["run"])}</span></td><td>{x["reward"]:.0f}</td><td>{x["acts"]}</td><td>{x["ik"]}</td><td>{x["grasp_ok"]}</td><td>{x["lift_mm"]} mm</td><td>{x["minutes"]}</td><td>{esc(x["last"][:220])}</td></tr>')
h.append('</table></div>')
h.append('<h2>无效 / 重跑</h2><ul>' + ''.join(f'<li>{esc(k)}：{esc(v)}</li>' for k, v in INVALID.items()) +
         '<li>astra 最终版投硬币 s22/s33 第一次排队时因数据容器剩余 &lt;8 GiB 未能启动（未产生运行），清理可重建缓存后重新排队。</li>'
         '<li>terra 收纳笔记本 s2 全程 0 个动作（仅规划），因此没有动作视频。</li></ul>')
h.append('<h2>视频（astra 最终版与 terra 最终版，顶部相机；腕部视频在同一目录）</h2>')
for r in rows:
    task, seed = r['key']; h.append(f'<h3>{NAMES[task]} seed {seed}</h3><div class="vids">')
    for col, label in (('final', 'astra 最终版'), ('terra', 'terra 最终版')):
        x = r[col]
        if x and x['videos'] and x['run'] not in FINAL_YESTERDAY or (x and x['videos']):
            h.append(f'<div><div class="mut">{label}</div><video controls muted playsinline src="{x["videos"][0]}"></video></div>')
        elif x: h.append(f'<div class="mut">{label}：无动作视频</div>')
    h.append('</div>')
h.append('<h2>局限</h2><ul><li>每个 task/seed 每种配置 1 次运行，不构成成功率；B601 替换，非官方基准。</li><li>astra 原始列中多数运行未使用最终版 harness（见前一份报告的修正时间表），与最终版列不是同条件比较。</li></ul></main></body></html>')
write(OUT/'REPORT.html', '\n'.join(h))
write(OUT/'summary.json', json.dumps(rows, ensure_ascii=False, indent=1, default=str))
print(OUT, len(rows), sum(1 for r in rows if r['final']), sum(1 for r in rows if r['terra']))
