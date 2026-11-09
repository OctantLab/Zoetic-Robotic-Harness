"""Host-only report for generic batch 2 (12 tasks, one seed each + post-fix verification seeds), 2026-11-03/04."""
import datetime, gzip, html, json, os
from collections import Counter
from pathlib import Path
import numpy as np

G = Path('/srv/zrh/.isaac-test-data/work/ora-task-compat/generic')
OUT = G / 'delivery-batch2-20261104'; OUT.mkdir(exist_ok=True)
RES = json.load(open('/tmp/zrh-archive/scratchpad/batch2-resource-summary.json'))
NOTES = json.load(open('/tmp/zrh-archive/scratchpad/batch2-notes.json'))
import re
NAMES = {'arrange_largest_number':'排列最大数字','play_tic_tac_toe':'井字棋','press_by_number':'按数字按键','deposit_coin':'投硬币','plug_in_charger':'插充电器','insert_tubes':'插试管','push_T':'推 T 形块','play_Xylophone':'敲木琴','sweep_blocks':'扫方块','store_laptop_and_headphones':'收纳笔记本与耳机','make_toast':'烤面包','organize_table':'整理桌面'}
_log = open('/tmp/zrh-archive/scratchpad/queue-log.txt').read()
VALID = [('arrange_largest_number', 'formal-781c3191'), ('play_Xylophone', 'formal-4b3b139d'), ('sweep_blocks', 'formal-8c35935e')] + [(m.group(1), m.group(2)) for m in re.finditer(r'DONE \S+ .*?run=\S+/generic/(\w+)/(formal-[0-9a-f]+)', _log) if (G/m.group(1)/m.group(2)/'token-usage.json').exists() and not (G/m.group(1)/m.group(2)/'HOST_STOP.json').exists()]
VALID = sorted({v for v in VALID}, key=lambda v: (list(NAMES).index(v[0]), os.path.getmtime(G/v[0]/v[1]/'config.json')))
STARTFAIL = [('press_by_number', 'formal-f07e3f48')]
INVALID = [('arrange_largest_number', 'formal-e7e67633', '用户改为每任务先跑一个 seed，宿主停止（HOST_STOP）'), ('plug_in_charger', 'formal-5700e14f', '三路并行导致 SAM3 显存不足，宿主停止并以同 seed 重跑（HOST_STOP）')]


def load(p): return json.loads(Path(p).read_text())
def esc(x): return html.escape(str(x))
def ts(s): return datetime.datetime.fromisoformat(s).timestamp()
def write(p, text):
    data = text.encode(); open(p, 'ab').close()
    with open(p, 'r+b') as f: f.write(data); f.truncate(len(data))


def object_audit(run):
    path = run / 'private-physics.jsonl.gz'
    if not path.exists(): return {}
    first, mx_rise, mx_xy, last = {}, {}, {}, {}
    try:
        for line in gzip.open(path, 'rt'):
            r = json.loads(line)
            for b in r.get('blocks', []):
                p = np.asarray(b['position_m'], float); l = b['label']
                if l not in first: first[l] = p
                mx_rise[l] = max(mx_rise.get(l, 0.), float(p[2] - first[l][2]))
                mx_xy[l] = max(mx_xy.get(l, 0.), float(np.linalg.norm(p[:2] - first[l][:2])))
                last[l] = p
    except (EOFError, OSError): pass
    return {l: {'max_rise_mm': round(mx_rise[l] * 1000, 1), 'max_xy_mm': round(mx_xy[l] * 1000, 1),
                'final_rise_mm': round(float(last[l][2] - first[l][2]) * 1000, 1)} for l in first}


S = []
for task, name in VALID:
    r = G / task / name; t = load(r/'trial-report.json'); c = load(r/'token-usage.json'); cfg = load(r/'config.json'); ls = load(r/'launch-status.json'); req = load(r/'request.json')
    tok = Counter(); unknown = 0
    for x in c:
        u = x.get('usage') or {}
        if all((u.get('complete_by_field') or {}).get(k) for k in ('input_tokens', 'output_tokens', 'total_tokens')):
            for k, v in u['known_totals'].items(): tok[k] += v
        else: unknown += 1
    secs = [(x.get('call_timing') or {}).get('elapsed_seconds') or 0 for x in c]
    gaps = [ts(c[i+1]['call_timing']['started_at']) - ts(c[i]['call_timing']['finished_at']) for i in range(len(c)-1)]
    retries = [json.loads(l) for l in open(r/'model-capacity-retries.jsonl')] if (r/'model-capacity-retries.jsonl').exists() else []
    acts = [load(f)['result'] for f in sorted((r/'action-results').glob('*.json'), key=os.path.getmtime)]
    status = Counter(a.get('execution_status') for a in acts)
    rounds = []
    for i, x in enumerate(c):
        m = json.loads(x['content']); rounds.append({'n': i+1, 'tools': [k['name'] for k in m['tool_calls']], 'report': m['report'], 's': secs[i]})
    seed = cfg['layout_id']; tag = f'{task}-seed{seed}'
    vr = r/'review-video'
    for cam in ('head', 'left_wrist', 'right_wrist'):
        dst = OUT/f'{tag}-{cam}.mp4'
        if (vr/f'{cam}-motion-only.mp4').exists() and not dst.exists(): os.link(vr/f'{cam}-motion-only.mp4', dst)
    S.append({'task': task, 'run': name, 'seed': seed, 'tag': tag, 'instruction': load(r/'task-instruction.json')['instruction'], 'trial': t,
              'calls': len(c), 'tok': dict(tok), 'unknown': unknown, 'model_min': sum(secs)/60, 'tool_min': sum(gaps)/60,
              'wall_min': (ls['finished'] - os.path.getmtime(r/'config.json'))/60, 'retries': len(retries), 'retry_wait_min': sum(x['wait_s'] for x in retries)/60,
              'acts': len(acts), 'status': status, 'audit': object_audit(r), 'rounds': rounds, 'tools': Counter(t.get('tools_executed', [])),
              'video': (load(vr/'video-report.json') if (vr/'video-report.json').exists() else None), 'model': req['model'],
                'fixes': ('精细手指球' if load(r/'finger-sphere-calibration.json').get('enabled') else '原始手指球') + (' + reach_map' if cfg.get('reach_map_tool') else '') + (' + CPU 物理' if cfg.get('physics_device')=='cpu' else '') if (r/'finger-sphere-calibration.json').exists() else '修正前基线'})

css = """:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6a66;--line:#e2dfd7;--card:#fff;--ok:#1f7a4d;--bad:#b3261e;--warn:#9a6700}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#a3a19a;--line:#33322f;--card:#1f1f1d;--ok:#5cc98f;--bad:#f2867d;--warn:#e3b341}}
body{background:var(--bg);color:var(--fg);font:15px/1.6 system-ui,'Noto Sans CJK SC',sans-serif;margin:0;padding:24px 16px}main{max-width:1000px;margin:auto}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:32px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}h3{font-size:16px;margin:20px 0 8px}
.mut{color:var(--mut)}.bad{color:var(--bad);font-weight:600}.ok{color:var(--ok);font-weight:600}.warn{color:var(--warn);font-weight:600}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:14px}td,th{border:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}th{background:var(--card)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px}.big{font-size:19px;font-weight:650}
video{max-width:100%;border-radius:6px;border:1px solid var(--line)}.vids{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:10px}
details{border:1px solid var(--line);border-radius:6px;padding:6px 10px;margin:6px 0;background:var(--card)}summary{cursor:pointer}.wrap{overflow-x:auto}code{font-size:13px}"""
h = [f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第二批任务报告</title><style>{css}</style></head><body><main>',
     '<h1>RoboDojo 第二批 12 个任务 · B601-RS 自主运行与校准</h1>',
     '<p class="mut">2026-11-03/04 · 通用入口 robodojo_generic · 全部 gpt-6-astra/high 原生 Codex CLI（请求与审计双重核对）· SAM3 + Contact-GraspNet 按请求隔离 · 每任务先跑一个 seed，发现问题后做通用（非 seed 特定）修正，再用第二个 seed 复测 · 两个运行并行 · 40 轮/3600 秒 · 按用户要求豁免准入 · 非官方基准</p>',
     '<h2>结论</h2>', NOTES['conclusion_html'], '<h2>通用修正（按时间）</h2><table><tr><th>#</th><th>问题（来自哪次运行）</th><th>修正</th><th>验证</th></tr>']
for i, f in enumerate(NOTES['fixes'], 1): h.append(f'<tr><td>{i}</td><td>{esc(f["problem"])}</td><td>{esc(f["fix"])}</td><td>{esc(f["verified"])}</td></tr>')
h.append('</table>')
h.append('<h2>总览</h2><div class="wrap"><table><tr><th>任务 / seed</th><th>run / 配置</th><th>原版奖励</th><th>终止</th><th>轮数 / 墙钟</th><th>模型 / 工具时间</th><th>动作结果</th><th>容量重试</th><th>tokens 合计</th></tr>')
for s in S:
    st = '，'.join(f'{k}×{v}' for k, v in s['status'].most_common())
    h.append(f'<tr><td>{NAMES[s["task"]]} seed {s["seed"]}</td><td>{esc(s["run"])}<br><span class="mut">{esc(s["fixes"])}</span></td><td class="bad">{s["trial"]["offline_evaluation"]["original_reward"][0]:.0f}</td><td>{esc(s["trial"]["termination"])}</td>'
             f'<td>{s["calls"]} 轮 / {s["wall_min"]:.1f} 分钟</td><td>{s["model_min"]:.1f} / {s["tool_min"]:.1f} 分钟</td><td>{s["acts"]} 个：{esc(st)}</td>'
             f'<td>{s["retries"]} 次（等待 {s["retry_wait_min"]:.1f} 分钟）</td><td>{s["tok"].get("total_tokens",0):,}{"；%d 轮未知" % s["unknown"] if s["unknown"] else ""}</td></tr>')
for task, name in STARTFAIL:
    h.append(f'<tr><td>{NAMES[task]}</td><td>{name}</td><td>—</td><td>启动失败</td><td colspan="5">铰接物体在 GPU 物理下 dof_properties CUDA→numpy 崩溃，0 次模型调用；修正后同 seed 重跑</td></tr>')
h.append('</table></div>')

h.append('<h2>各任务卡在哪里</h2>')
for s in S:
    last = s['rounds'][-1]['report'].get('judgement', '')
    moved = {k: v for k, v in s['audit'].items() if v['max_rise_mm'] > 10 or v['max_xy_mm'] > 20}
    au = '；'.join(f'{k}：最大抬升 {v["max_rise_mm"]} mm、最大水平位移 {v["max_xy_mm"]} mm、终态抬升 {v["final_rise_mm"]} mm' for k, v in moved.items()) or '私有记录中没有物体抬升超过 10 mm 或水平移动超过 20 mm'
    note = NOTES['runs'].get(s['run'], '')
    h.append(f'<h3>{NAMES[s["task"]]} seed {s["seed"]}</h3><p><b>任务指令</b>：{esc(s["instruction"])}<br><b>模型最后判断</b>：{esc(last)}<br><b>物体位移（私有记录）</b>：{esc(au)}<br><b>分析</b>：{esc(note)}</p>')
h.append('<h2>资源占用（5 s 采样）</h2><div class="wrap"><table><tr><th>阶段</th><th>时长</th><th>GPU 均/峰</th><th>显存 均/峰</th><th>功耗 均/峰</th><th>CPU 均/峰</th><th>内存峰值</th><th>GPU 温度峰值</th></tr>')
for k, v in RES.items():
    h.append(f'<tr><td>{esc(k)}</td><td>{v["minutes"]} 分钟</td><td>{v["gpu_util_avg"]}% / {v["gpu_util_max"]:.0f}%</td><td>{v["vram_avg_gib"]} / {v["vram_max_gib"]} GiB</td><td>{v["power_avg_w"]} / {v["power_max_w"]} W</td><td>{v["cpu_avg"]}% / {v["cpu_max"]:.0f}%</td><td>{v["ram_max_gib"]:.1f} GiB</td><td>{v["temp_max"]:.0f} °C</td></tr>')
h.append('</table></div>' + NOTES.get('resource_html', ''))

h.append('<h2>视频</h2><p class="mut">Codex 交付格式：1280×960、底部 56 px 时间栏（相机 | project | sim | frame）、libx265 CRF 18、25 fps、motion_only 按仿真时间一倍速；源为记录器 motion-frames（原生 640×480），已逐个完整解码校验。</p>')
for s in S:
    h.append(f'<h3>{NAMES[s["task"]]} seed {s["seed"]}</h3><div class="vids">')
    for cam, label in (('head', '顶部'), ('left_wrist', '左腕'), ('right_wrist', '右腕')):
        h.append(f'<div><div class="mut">{label}</div><video controls muted playsinline src="{s["tag"]}-{cam}.mp4"></video></div>')
    h.append('</div>')

h.append('<h2>逐轮记录</h2>')
for s in S:
    h.append(f'<h3>{NAMES[s["task"]]} seed {s["seed"]}</h3>')
    for rd in s['rounds']:
        rep = rd['report']; h.append(f'<details><summary>第 {rd["n"]} 轮 · {esc(", ".join(rd["tools"]))} · {rd["s"]:.0f} s</summary><table>')
        for k, label in (('observation', '观察'), ('judgement', '判断'), ('uncertainty', '不确定性'), ('needed_information', '需要的信息'), ('next_action', '下一步'), ('verification', '验证标准'), ('previous_result', '上一步结果')):
            if k in rep: h.append(f'<tr><th style="width:110px">{label}</th><td>{esc(rep[k])}</td></tr>')
        h.append('</table></details>')
h.append('<h2>局限</h2><ul><li>每任务 1–2 个 seed，不构成成功率；B601 替换，非官方基准。</li><li>准入证明按用户要求豁免；修正在运行间逐步加入，各运行的配置列在总览中；运行期间改源码使部分运行标记“源码有变化”（rc=2），不影响物理与评分。</li>'
         '<li>原版评分在线逐步私下记录、结束后读取；与官方逐步评测流程等价性未单独验证。</li></ul></main></body></html>')
write(OUT/'REPORT.html', '\n'.join(h))
write(OUT/'summary.json', json.dumps([{k: v for k, v in s.items() if k not in ('rounds', 'trial')} | {'offline_evaluation': s['trial']['offline_evaluation']} for s in S], ensure_ascii=False, indent=1, default=str))
print(OUT)
