"""Host-only report: gpt-6.1-terra repeat of hang_mugs / insert_key, compared with the gpt-6-astra batch, 2026-11-03."""
import datetime, gzip, html, json, os
from collections import Counter
from pathlib import Path
import numpy as np

G = Path('/srv/zrh/.isaac-test-data/work/ora-task-compat/generic')
OUT = G / 'delivery-terra-20261103'; OUT.mkdir(exist_ok=True)
RES = json.load(open('/tmp/zrh-archive/scratchpad/terra-resource-summary.json'))
VALID = [('hang_mugs', 'formal-b0c9a98b'), ('hang_mugs', 'formal-9a1133f1'), ('insert_key', 'formal-503eb105'), ('insert_key', 'formal-a2ffd48a')]
BASE = [('hang_mugs', 'formal-e1b19b68'), ('hang_mugs', 'formal-0166c351'), ('insert_key', 'formal-81d78cd0'), ('insert_key', 'formal-a431d082')]
NAMES = {'fold_clothes': '叠衣服', 'hang_mugs': '挂杯子', 'insert_key': '插钥匙', 'solve_equation': '解方程'}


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


def collect(pairs, link):
  S = []
  for task, name in pairs:
      r = G / task / name; t = load(r/'trial-report.json'); c = load(r/'token-usage.json'); cfg = load(r/'config.json'); ls = load(r/'launch-status.json')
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
          if link and (vr/f'{cam}-motion-only.mp4').exists() and not dst.exists(): os.link(vr/f'{cam}-motion-only.mp4', dst)
      S.append({'task': task, 'run': name, 'seed': seed, 'tag': tag, 'instruction': load(r/'task-instruction.json')['instruction'], 'trial': t,
                'calls': len(c), 'tok': dict(tok), 'unknown': unknown, 'model_min': sum(secs)/60, 'tool_min': sum(gaps)/60,
                'wall_min': (ls['finished'] - os.path.getmtime(r/'config.json'))/60, 'retries': len(retries), 'retry_wait_min': sum(x['wait_s'] for x in retries)/60,
                'acts': len(acts), 'status': status, 'audit': object_audit(r), 'rounds': rounds, 'tools': Counter(t.get('tools_executed', [])),
                'video': (load(vr/'video-report.json') if (vr/'video-report.json').exists() else None)})
  return S
S = collect(VALID, True); B = collect(BASE, False)

css = """:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6a66;--line:#e2dfd7;--card:#fff;--ok:#1f7a4d;--bad:#b3261e;--warn:#9a6700}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#a3a19a;--line:#33322f;--card:#1f1f1d;--ok:#5cc98f;--bad:#f2867d;--warn:#e3b341}}
body{background:var(--bg);color:var(--fg);font:15px/1.6 system-ui,'Noto Sans CJK SC',sans-serif;margin:0;padding:24px 16px}main{max-width:1000px;margin:auto}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:32px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}h3{font-size:16px;margin:20px 0 8px}
.mut{color:var(--mut)}.bad{color:var(--bad);font-weight:600}.ok{color:var(--ok);font-weight:600}.warn{color:var(--warn);font-weight:600}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:14px}td,th{border:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}th{background:var(--card)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px}.big{font-size:19px;font-weight:650}
video{max-width:100%;border-radius:6px;border:1px solid var(--line)}.vids{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:10px}
details{border:1px solid var(--line);border-radius:6px;padding:6px 10px;margin:6px 0;background:var(--card)}summary{cursor:pointer}.wrap{overflow-x:auto}code{font-size:13px}"""
def rew(s): return s['trial']['offline_evaluation']['original_reward'][0]
def moved(s): return {k: v for k, v in s['audit'].items() if v['max_rise_mm'] > 10 or v['max_xy_mm'] > 20}
def au(s): return '；'.join(f'{k}：最大抬升 {v["max_rise_mm"]} mm、水平 {v["max_xy_mm"]} mm、终态 {v["final_rise_mm"]} mm' for k, v in moved(s).items()) or '没有物体抬升超过 10 mm 或水平移动超过 20 mm'
h = [f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Terra 对照报告</title><style>{css}</style></head><body><main>',
     '<h1>挂杯子 / 插钥匙 · gpt-6.1-terra 重跑（对照 gpt-6-astra）</h1>',
     '<p class="mut">2026-11-03 · B601-RS 双臂 · 通用入口 robodojo_generic（新增 --model，仅模型改变，effort=high、工具、手册、seed、40 轮/3600 秒均与 astra 批次相同）· SAM3 + Contact-GraspNet 按请求隔离 · 每任务 2 seed 并行 · 按用户要求豁免准入 · 非官方基准</p>',
     '<h2>结论</h2><div class="cards">']
for task in ('hang_mugs', 'insert_key'):
    rs = [s for s in S if s['task'] == task]
    body = '、'.join(f'seed {s["seed"]}：{s["calls"]} 轮，奖励 {rew(s):.0f}' for s in rs)
    h.append(f'<div class="card"><div class="mut">{NAMES[task]} {task} · terra</div><div class="big bad">两个 seed 均未完成</div><div>{body}</div></div>')
h.append('</div><p>4 个 terra 运行都用满 40 轮，原版奖励均为 0，与 astra 结果相同。terra 每轮更快，整组墙钟约为 astra 的一半；是否更接近完成见下方物体位移对照。</p>')
h.append('<h2>astra 与 terra 对照（同一 seed）</h2><div class="wrap"><table><tr><th>任务 / seed</th><th>模型</th><th>run</th><th>奖励</th><th>轮数 / 墙钟</th><th>模型 / 工具时间</th><th>动作结果</th><th>tokens</th><th>物体位移（私有记录）</th></tr>')
for s in sorted(S + B, key=lambda s: (s['task'], s['seed'], s in S)):
    model = 'terra' if s in S else 'astra'
    st = '，'.join(f'{k}×{v}' for k, v in s['status'].most_common())
    h.append(f'<tr><td>{NAMES[s["task"]]} seed {s["seed"]}</td><td>{model}</td><td>{esc(s["run"])}</td><td class="bad">{rew(s):.0f}</td><td>{s["calls"]} 轮 / {s["wall_min"]:.1f} 分钟</td>'
             f'<td>{s["model_min"]:.1f} / {s["tool_min"]:.1f} 分钟</td><td>{s["acts"]} 个：{esc(st)}</td><td>{s["tok"].get("total_tokens",0):,}{"；%d 轮未知" % s["unknown"] if s["unknown"] else ""}</td><td>{esc(au(s))}</td></tr>')
h.append('</table></div><p class="mut">物体位移来自宿主私有记录器，只用于离线评估，不回灌给模型。抬升不等于抓起成功；成功仍以原版奖励为准。</p>')
h.append('<h2>terra 各运行卡在哪里</h2>')
for s in S:
    h.append(f'<h3>{NAMES[s["task"]]} seed {s["seed"]}</h3><p><b>任务指令</b>：{esc(s["instruction"])}<br><b>模型最后判断</b>：{esc(s["rounds"][-1]["report"].get("judgement",""))}<br><b>物体位移</b>：{esc(au(s))}</p>')
h.append('<h2>本批改动</h2><ul><li>通用入口 launch_formal.py 新增 <code>--model</code>（gpt-6-astra / gpt-6.1-terra），写入 run 的 request.json；formal_cli.py 按 request.json 选择模型并拒绝其他模型。审计确认请求模型为 gpt-6.1-terra。</li><li>其余代码与 astra 批次相同；容量重试本批未触发。</li></ul>')
h.append('<h2>资源占用（5 s 采样）</h2><div class="wrap"><table><tr><th>阶段</th><th>时长</th><th>GPU 均/峰</th><th>显存 均/峰</th><th>功耗 均/峰</th><th>CPU 均/峰</th><th>内存峰值</th><th>GPU 温度峰值</th></tr>')
for k, v in RES.items():
    h.append(f'<tr><td>{esc(k)}</td><td>{v["minutes"]} 分钟</td><td>{v["gpu_util_avg"]}% / {v["gpu_util_max"]:.0f}%</td><td>{v["vram_avg_gib"]} / {v["vram_max_gib"]} GiB</td><td>{v["power_avg_w"]} / {v["power_max_w"]} W</td><td>{v["cpu_avg"]}% / {v["cpu_max"]:.0f}%</td><td>{v["ram_max_gib"]:.1f} GiB</td><td>{v["temp_max"]:.0f} °C</td></tr>')
h.append('</table></div><p>terra 两 seed 并行时显存峰值约 22.9 GiB（32 GiB 卡内），与 astra 批次相当；因模型更快，GPU 平均利用率略高。</p>')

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
h.append('<h2>局限</h2><ul><li>每任务仅 2 seed，均失败，不构成成功率；B601 替换，非官方基准。</li><li>准入证明按用户要求豁免。</li>'
         '<li>原版评分在线逐步私下记录、结束后读取；与官方逐步评测流程等价性未单独验证。</li></ul></main></body></html>')
write(OUT/'REPORT.html', '\n'.join(h))
write(OUT/'summary.json', json.dumps([{k: v for k, v in s.items() if k not in ('rounds', 'trial')} | {'offline_evaluation': s['trial']['offline_evaluation'], 'model': 'gpt-6.1-terra' if s in S else 'gpt-6-astra'} for s in S + B], ensure_ascii=False, indent=1, default=str))
print(OUT)
