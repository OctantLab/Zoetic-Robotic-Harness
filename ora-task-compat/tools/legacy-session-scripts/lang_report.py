"""Host-only report: stack_blocks_by_language two formal seeds (2026-11-03)."""
import datetime, glob, html, json, os, shutil
from collections import Counter
from pathlib import Path

D = Path('/srv/zrh/.isaac-test-data/work/ora-task-compat/stack_blocks_by_language')
OUT = D / 'delivery-2seed-20261103'; OUT.mkdir(exist_ok=True)
RUNS = ['formal-8aa0b4c7', 'formal-b9e82dde']
RES = json.load(open('/tmp/zrh-archive/scratchpad/resource-summary.json'))


def load(p): return json.loads(Path(p).read_text())
def esc(x): return html.escape(str(x))
def ts(s): return datetime.datetime.fromisoformat(s).timestamp()
def write(p, text):
    data = text.encode(); open(p, 'ab').close()
    with open(p, 'r+b') as f: f.write(data); f.truncate(len(data))


S = []
for name in RUNS:
    r = D / name; t = load(r/'trial-report.json'); c = load(r/'token-usage.json'); cfg = load(r/'config.json'); st = load(r/'status.json')
    tok = Counter(); unknown = 0
    for x in c:
        u = x.get('usage') or {}
        if all((u.get('complete_by_field') or {}).get(k) for k in ('input_tokens', 'output_tokens', 'total_tokens')):
            for k, v in u['known_totals'].items(): tok[k] += v
        else: unknown += 1
    secs = [(x.get('call_timing') or {}).get('elapsed_seconds') or 0 for x in c]
    gaps = [ts(c[i+1]['call_timing']['started_at']) - ts(c[i]['call_timing']['finished_at']) for i in range(len(c)-1)]
    wall = st['finished_unix'] - os.path.getmtime(r/'config.json')
    instr = None
    tc = r/'public/task'
    rounds = []
    for i, x in enumerate(c):
        m = json.loads(x['content']); rounds.append({'n': i+1, 'tools': [k['name'] for k in m['tool_calls']], 'report': m['report'], 's': secs[i]})
    vm = load(r/'fast-video/video-time-map.json'); last = load(r/'execution-capture/manifest.json')
    seed = cfg['layout_id']
    for cam in ('head', 'left_wrist', 'right_wrist'):
        dst = OUT/f'seed{seed}-{cam}-motion-only.mp4'
        if not dst.exists(): os.link(r/'fast-video'/f'{cam}-motion-only.mp4', dst)
    rows = [json.loads(l) for l in open(r/'execution-capture/timeline.jsonl')]
    final = r/'execution-capture'/rows[-1]['images']['head']['path']
    shutil.copyfile(final, OUT/f'seed{seed}-final-head.jpg')
    S.append({'run': name, 'seed': seed, 'trial': t, 'calls': len(c), 'tok': dict(tok), 'unknown': unknown, 'model_min': sum(secs)/60,
              'tool_min': sum(gaps)/60, 'wall_min': wall/60, 'max_gap': max(gaps), 'audit': load(r/'host-physics-audit.json'),
              'tools': Counter(t.get('tools_executed', [])), 'video_s': vm['duration_s'], 'rounds': rounds,
              'skills': [load(f).get('status') for f in glob.glob(str(r/'private-skill-receipts/*.json'))]})

css = """:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6a66;--line:#e2dfd7;--card:#fff;--ok:#1f7a4d;--bad:#b3261e;--warn:#9a6700}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#a3a19a;--line:#33322f;--card:#1f1f1d;--ok:#5cc98f;--bad:#f2867d;--warn:#e3b341}}
body{background:var(--bg);color:var(--fg);font:15px/1.6 system-ui,'Noto Sans CJK SC',sans-serif;margin:0;padding:24px 16px}main{max-width:980px;margin:auto}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:32px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}h3{font-size:16px;margin:20px 0 8px}
.mut{color:var(--mut)}.bad{color:var(--bad);font-weight:600}.ok{color:var(--ok);font-weight:600}.warn{color:var(--warn);font-weight:600}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:14px}td,th{border:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}th{background:var(--card)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px}.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px}.big{font-size:21px;font-weight:650}
video,img{max-width:100%;border-radius:6px;border:1px solid var(--line)}.vids{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:10px}
details{border:1px solid var(--line);border-radius:6px;padding:6px 10px;margin:6px 0;background:var(--card)}summary{cursor:pointer}.wrap{overflow-x:auto}code{font-size:13px}"""
h = [f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>语言顺序堆叠报告</title><style>{css}</style></head><body><main>',
     '<h1>RoboDojo stack_blocks_by_language · B601-RS 双 seed 正式运行报告</h1>',
     '<p class="mut">2026-11-03 · 双臂 B601-RS 替换原版机器人，非官方基准 · gpt-6-astra/high 原生 Codex CLI · SAM3 + Contact-GraspNet 按请求隔离 · 每组上限 40 轮/3600 秒 · seed 由宿主从 55 个原版布局不放回均匀抽取（18、29），串行执行</p>',
     '<p class="warn">本批按用户明确指示（“直接跳过这些你设置的验证，直接开跑”）在准入证明未全部重建时启动；运行目录 qualification-bindings.json 记为 waived_by_user。运行时 OS 沙箱、GPU 锁和存储检查保持不变。事后参考：CLI 资格 qualification-9f73152f 通过（3 次原生会话）；物理复验 compat-6b340cb1、OS 边界 boundary-f2b530c3、单元回归 qa-b8f4c539、驱动恒定性、规划负对照 compat-7085aeb8、模型资格 models-qualification-b6731a4a 均通过；未完成的是汇总 NON_MODEL_ADMISSION（复核视频渲染超时）、集成资格和 smoke。</p>',
     '<h2>结论</h2><div class="cards">']
for s in S:
    ok = s['trial']['offline_evaluation'].get('original_final_condition')
    h.append(f'<div class="card"><div class="mut">seed {s["seed"]} · {esc(s["run"])}</div><div class="big {"ok" if ok else "bad"}">{"按指令顺序堆叠成功" if ok else "未完成（时间用尽）"}</div>'
             f'<div>{s["calls"]} 轮 · {s["wall_min"]:.1f} 分钟 · {s["tok"].get("total_tokens",0):,} tokens</div></div>')
h.append('</div><p><b>seed 18</b>：按语言指令自下而上 蓝→黄→红 叠放，双臂回到初始位（误差 1.5/0.6 mm），两爪张开；私有物理记录确认两次搬运均离台、随夹爪移动并在释放后稳定。'
         '<b>seed 29</b>：橙色底座与黄色第二层已放稳，第三块（绿色）已抓起离台 60 mm，但在 38 轮时 3600 秒预算用尽，未放置、未归位；失败原因是时间而非抓取或识别。</p>')

h.append('<h2>总览</h2><div class="wrap"><table><tr><th>项目</th>' + ''.join(f'<th>seed {s["seed"]}</th>' for s in S) + '</tr>')
def row(k, f): h.append(f'<tr><td>{k}</td>' + ''.join(f'<td>{f(s)}</td>' for s in S) + '</tr>')
row('run_id', lambda s: esc(s['run']))
row('原版判定 ordered_stack / both_arms_home / grippers_open', lambda s: ' / '.join(str(int(v)) for v in s['trial']['offline_evaluation']['original_predicates'].values()))
row('终止', lambda s: esc(s['trial']['termination']))
row('CLI 轮数 / 墙钟', lambda s: f'{s["calls"]} 轮 / {s["wall_min"]:.1f} 分钟')
row('时间构成', lambda s: f'模型 {s["model_min"]:.1f} 分钟 · 工具/动作/观测 {s["tool_min"]:.1f} 分钟 · 最长一轮执行 {s["max_gap"]:.0f} s')
row('tokens 输入(缓存)/输出(推理)/合计', lambda s: f'{s["tok"].get("input_tokens",0):,}({s["tok"].get("cached_input_tokens",0):,}) / {s["tok"].get("output_tokens",0):,}({s["tok"].get("reasoning_tokens",0):,}) / {s["tok"].get("total_tokens",0):,}' + (f'；{s["unknown"]} 轮未知' if s['unknown'] else ''))
row('工具使用', lambda s: ', '.join(f'{k}×{v}' for k, v in s['tools'].most_common()))
row('动作视频（仿真 1 倍速）', lambda s: f'{s["video_s"]:.1f} s')
row('源码未变 / 禁止操作', lambda s: f'{"是" if s["trial"].get("source_unchanged") else "否"} / {"无" if not s["trial"].get("forbidden_operations") else esc(s["trial"]["forbidden_operations"])}')
h.append('</table></div>')

h.append('<h2>物理核对（宿主私有记录）</h2><p class="mut">搬运段 = 积木高于初始 10 mm 且某臂夹爪闭合、积木实际移动 ≥10 mm 的连续段；相对偏移标准差小表示随夹爪移动。</p>')
for s in S:
    a = s['audit']
    h.append(f'<h3>seed {s["seed"]}</h3><div class="wrap"><table><tr><th>积木</th><th>臂</th><th>最大抬升</th><th>积木位移</th><th>相对夹爪偏移标准差</th><th>释放后 60 步高度变化</th><th>最终窗口位移</th></tr>')
    for k, b in a['blocks'].items():
        if not b['carry_segments']: h.append(f'<tr><td>{k}</td><td>—</td><td colspan="4">未搬运（底座）</td><td>{b["final_window_motion_mm"]} mm</td></tr>')
        for g in b['carry_segments']:
            rel = '仍在夹爪中（未释放）' if g['z_range_60_steps_after_release_mm'] is None else f'{g["z_range_60_steps_after_release_mm"]} mm（z={g["z_after_release_m"]} m）'
            h.append(f'<tr><td>{k}</td><td>{g["arm"]}</td><td>{g["rise_mm"]:.0f} mm</td><td>{g["block_travel_mm"]:.0f} mm</td><td>{g["offset_std_mm"]:.1f} mm</td><td>{rel}</td><td>{b["final_window_motion_mm"]} mm</td></tr>')
    h.append(f'</table></div><p>最终自下而上（按高度）：{" → ".join(a["final_stack_order_bottom_to_top"])}；层高差 {a["final_dz_mm"]} mm；层间水平偏差 {a["final_xy_offsets_mm"]} mm；夹爪开度 {a["final_gripper"]}。</p>')
h.append('<p class="mut">seed 29 第三层水平偏差 167 mm、右爪开度 0.38：绿色块仍被夹持、未放上堆；底座块释放后落定 9.7 mm 属桌面放置。</p>')

h.append('<h2>为什么慢</h2><ul><li>每轮严格串行：模型思考期间物理暂停（决策步进），模型时间与执行时间相加。</li>'
         '<li>每个动作都有收敛判定（3 mm / 0.015 rad、稳定 0.1 s）和渲染同步门；抓取技能序列一轮可达 4 分钟。</li>'
         '<li>两个 seed 串行（全局 GPU 锁）；资源记录显示 GPU 并非瓶颈，后续改为并行。</li>'
         '<li>seed 29 的失败直接由时间预算造成：完成了 2/3 层后在第三块搬运途中用尽 3600 s。</li></ul>')

h.append('<h2>资源占用（5 s 采样，resource-monitor-cd964f16）</h2><p class="mut">“空闲”为无仿真运行时的机器基线（桌面/串流已占约 41% GPU、111 W）。</p><div class="wrap"><table><tr><th>阶段</th><th>时长</th><th>GPU 利用率 均/峰</th><th>显存 均/峰</th><th>功耗 均/峰</th><th>CPU 均/峰</th><th>内存峰值</th><th>GPU 温度峰值</th></tr>')
labels = {'formal-8aa0b4c7': '正式 seed 18', 'formal-b9e82dde': '正式 seed 29', 'compat-6b340cb1': '物理复验', 'compat-7085aeb8': '规划负对照（CPU）', 'qualification-9f73152f': 'CLI 资格', 'idle/other': '空闲/其他（含模型资格、视频渲染）'}
for k, v in sorted(RES.items(), key=lambda kv: -kv[1]['minutes']):
    h.append(f'<tr><td>{labels.get(k, esc(k))}</td><td>{v["minutes"]} 分钟</td><td>{v["gpu_util_avg"]}% / {v["gpu_util_max"]:.0f}%</td><td>{v["vram_avg_gib"]} / {v["vram_max_gib"]} GiB</td><td>{v["power_avg_w"]} / {v["power_max_w"]} W</td><td>{v["cpu_avg"]}% / {v["cpu_max"]:.0f}%</td><td>{v["ram_max_gib"]:.1f} GiB</td><td>{v["temp_max"]:.0f} °C</td></tr>')
h.append('</table></div><p>磁盘：正式 seed 18 约 1.0 GB、seed 29 约 1.5 GB；物理复验 12 GB（逐帧原图）。数据容器剩余 109.8 → 97.8 GiB；STORAGE 剩余 648.5 GiB。显存峰值约 16 GiB（SAM3 加载），32 GiB 卡可容纳两个并行运行。</p>')

h.append('<h2>视频与最终画面</h2><p class="mut">motion_only：execution-capture 原始 JPEG75 帧，动作内按 sim_time_s 一倍速、动作间 0.1 s；NVENC HEVC 有损；640×480 原生，无时间栏（帧时间映射见 run 内 fast-video/video-time-map.json）。全部完整解码校验通过。</p>')
for s in S:
    h.append(f'<h3>seed {s["seed"]}</h3><div class="vids">')
    for cam, label in (('head', '顶部'), ('left_wrist', '左腕'), ('right_wrist', '右腕')):
        h.append(f'<div><div class="mut">{label}</div><video controls muted playsinline src="seed{s["seed"]}-{cam}-motion-only.mp4"></video></div>')
    h.append(f'<div><div class="mut">最后一帧（顶部）</div><img alt="最终画面" src="seed{s["seed"]}-final-head.jpg"></div></div>')

h.append('<h2>逐轮记录</h2><p class="mut">模型返回的报告摘要与本轮工具，不含隐藏思维链。</p>')
for s in S:
    h.append(f'<h3>seed {s["seed"]}</h3>')
    for rd in s['rounds']:
        rep = rd['report']; h.append(f'<details><summary>第 {rd["n"]} 轮 · {esc(", ".join(rd["tools"]))} · {rd["s"]:.0f} s</summary><table>')
        for k, label in (('observation', '观察'), ('judgement', '判断'), ('uncertainty', '不确定性'), ('needed_information', '需要的信息'), ('next_action', '下一步'), ('verification', '验证标准'), ('previous_result', '上一步结果')):
            if k in rep: h.append(f'<tr><th style="width:110px">{label}</th><td>{esc(rep[k])}</td></tr>')
        h.append('</table></details>')
h.append('<h2>局限</h2><ul><li>两个 seed 不构成成功率；B601 替换，非官方基准。</li><li>准入证明按用户指示豁免启动；事后部分证明通过，但集成资格与 smoke 未在本批执行。</li>'
         '<li>物理核对基于宿主仿真记录，非独立传感器。</li><li>视频为快速 NVENC 渲染，无底部时间栏，未经原 render_media 流程。</li></ul></main></body></html>')
write(OUT/'REPORT.html', '\n'.join(h))
write(OUT/'summary.json', json.dumps([{k: v for k, v in s.items() if k not in ('rounds', 'trial')} | {'offline_evaluation': s['trial']['offline_evaluation']} for s in S], ensure_ascii=False, indent=1, default=str))
print(OUT)
