"""Host-only report for match_and_pick_from_conveyor formal runs (2026-11-03)."""
import glob, html, json, os, shutil, sys
from collections import Counter
from pathlib import Path

D = Path('/srv/zrh/.isaac-test-data/work/ora-task-compat/match_and_pick_from_conveyor')
OUT = D / 'delivery-2seed-20261103'; OUT.mkdir(exist_ok=True)
RUNS = [('formal-8a350efa', '有效'), ('formal-636a63b7', '有效'), ('formal-927f2cbb', '无效（harness 日志死锁）')]
PROOFS = [('CLI 资格', 'qualification-bb6dc710'), ('模型服务', 'services-7d1531ee'), ('机械验收（布局37，12项）', 'mechanism-8ce0bfbe'), ('Smoke（布局37）', 'smoke-7100f978')]


def load(p): return json.loads(Path(p).read_text())


def write(p, text):
    data = text.encode(); open(p, 'ab').close()
    with open(p, 'r+b') as f: f.write(data); f.truncate(len(data))


def esc(x): return html.escape(str(x))


def summarize(name, validity):
    r = D / name; t = load(r/'trial-report.json'); calls = load(r/'token-usage.json'); cfg = load(r/'config.json')
    tok = Counter(); unknown = 0; secs = []; rounds = []
    for i, c in enumerate(calls):
        u = c.get('usage') or {}
        if all((u.get('complete_by_field') or {}).get(k) for k in ('input_tokens', 'output_tokens', 'total_tokens')):
            for k, v in u['known_totals'].items(): tok[k] += v
        else: unknown += 1
        secs.append((c.get('call_timing') or {}).get('elapsed_seconds') or 0)
        m = json.loads(c['content']); rounds.append({'n': i + 1, 'tools': [x['name'] for x in m['tool_calls']], 'report': m['report']})
    errors = Counter(load(f)['exception'][:80] for f in glob.glob(str(r/'private-action-errors/*.json')))
    grasp = []
    for l in open(r/'private-tool-events.jsonl'):
        e = json.loads(l)
        if e.get('tool') == 'grasp_plan':
            res = e.get('result') or {}; d = res.get('diagnostics') or {}
            grasp.append({'status': res.get('status'), 'returned': d.get('returned_candidate_count'),
                          'rejected': Counter(x.get('reason') for x in (d.get('compiler_rejected') or []))})
    refusals = [load(f) for f in sorted(glob.glob(str(r/'path-screen/*refused*.json')))]
    launch = load(r/'launch-status.json'); video = load(r/'video-manifest.json')
    last = video['mapping'][-1]['source']['paths']['head']; frame = next((p for p in (r/last, (r/last).with_suffix('.webp')) if p.exists()), None)
    seed = cfg['layout_id']; tag = f'seed{seed}' + ('' if validity == '有效' else '-invalid')
    for cam in ('head', 'left_wrist', 'right_wrist'):
        dst = OUT/f'{tag}-{cam}-motion-only.mp4'
        if not dst.exists(): os.link(r/f'{cam}-motion-only.mp4', dst)
    if frame:
        dst = OUT/f'{tag}-final-head{frame.suffix}'
        if not dst.exists(): shutil.copyfile(frame, dst)
    return {'run': name, 'validity': validity, 'seed': seed, 'tag': tag, 'calls': len(calls), 'tokens': dict(tok), 'unknown_token_calls': unknown,
            'wall_s': launch['finished'] - os.path.getmtime(r/'config.json'), 'call_s': secs, 'termination': t['termination'],
            'reward': t['offline_evaluation'].get('original_reward'), 'source_unchanged': t.get('source_unchanged'),
            'forbidden': t.get('forbidden_operations'), 'contacts': t.get('private_contact_recording'), 'errors': dict(errors),
            'grasp': grasp, 'refusals': [{'segment': f.get('arms', [{}])[0].get('arm'), 'min_margin_mm': round(f['arms'][0]['minimum_margin_m'] * 1000, 1),
                                          'first_bad': f['arms'][0]['first_refused_sample'], 'samples': f['arms'][0]['samples']} for f in refusals],
            'tools': Counter(t.get('tools_executed', [])), 'audit': load(r/'host-conveyor-audit.json'), 'video_s': video['expected_duration_s'],
            'frame_file': f'{tag}-final-head{frame.suffix}' if frame else None, 'rounds': rounds}


S = [summarize(*x) for x in RUNS]
css = """:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6a66;--line:#e2dfd7;--card:#fff;--ok:#1f7a4d;--bad:#b3261e;--warn:#9a6700}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#a3a19a;--line:#33322f;--card:#1f1f1d;--ok:#5cc98f;--bad:#f2867d;--warn:#e3b341}}
body{background:var(--bg);color:var(--fg);font:15px/1.6 system-ui,'Noto Sans CJK SC',sans-serif;margin:0;padding:24px 16px}main{max-width:980px;margin:auto}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:32px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}h3{font-size:16px;margin:20px 0 8px}
.mut{color:var(--mut)}.bad{color:var(--bad);font-weight:600}.ok{color:var(--ok);font-weight:600}.warn{color:var(--warn);font-weight:600}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:14px}td,th{border:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}th{background:var(--card)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px}.big{font-size:21px;font-weight:650}
video,img{max-width:100%;border-radius:6px;border:1px solid var(--line)}.vids{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:10px}
details{border:1px solid var(--line);border-radius:6px;padding:6px 10px;margin:6px 0;background:var(--card)}summary{cursor:pointer}.wrap{overflow-x:auto}code{font-size:13px}"""
h = [f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>传送带匹配抓取报告</title><style>{css}</style></head><body><main>',
     '<h1>RoboDojo match_and_pick_from_conveyor · B601-RS 双 seed 正式运行报告</h1>',
     '<p class="mut">2026-11-03 · 双臂 B601-RS 替换原版机器人，非官方基准 · 策略 gpt-6-astra/high 原生 Codex CLI · SAM3 + Contact-GraspNet 按请求隔离 · 每组上限 40 轮/3600 秒 · seed 由宿主从 55 个原版布局不放回均匀抽取（32、6）</p>',
     '<h2>结论</h2><div class="cards">']
for s in S:
    h.append(f'<div class="card"><div class="mut">seed {s["seed"]} · {esc(s["run"])} · {esc(s["validity"])}</div><div class="big bad">未完成（原版奖励 {s["reward"]}）</div>'
             f'<div>{s["calls"]} 轮 · {s["wall_s"]/60:.1f} 分钟 · {s["tokens"].get("total_tokens",0):,} tokens</div></div>')
h.append('</div><p>两个有效 seed 中，策略都<b>正确记住并识别出匹配物</b>（seed 32：绿色带柄拨浪鼓；seed 6：深蓝/紫色直板手机），但都<b>没有抓起</b>；私有刚体记录中没有任何物体离开带面超过 1 cm。'
         '失败来自适配层缺陷而不是识别：抓取候选全部不可用，接近动作在接触前被路径筛查拒绝。第一次 seed 32 运行因 harness 缺陷在第 19 个动作后全部动作被拒，判为无效，已修复后用新 run_id 重跑。</p>')

h.append('<h2>总览</h2><div class="wrap"><table><tr><th>项目</th>' + ''.join(f'<th>seed {s["seed"]}<br><span class="mut">{esc(s["validity"])}</span></th>' for s in S) + '</tr>')
def row(k, f): h.append(f'<tr><td>{k}</td>' + ''.join(f'<td>{f(s)}</td>' for s in S) + '</tr>')
row('run_id', lambda s: esc(s['run']))
row('原版奖励', lambda s: f'<span class="bad">{s["reward"]}</span>')
row('终止', lambda s: esc(s['termination']))
row('CLI 轮数 / 墙钟', lambda s: f'{s["calls"]} 轮 / {s["wall_s"]/60:.1f} 分钟')
row('tokens 输入(缓存)/输出(推理)/合计', lambda s: f'{s["tokens"].get("input_tokens",0):,}({s["tokens"].get("cached_input_tokens",0):,}) / {s["tokens"].get("output_tokens",0):,}({s["tokens"].get("reasoning_tokens",0):,}) / {s["tokens"].get("total_tokens",0):,}' + (f'；{s["unknown_token_calls"]} 轮未知' if s['unknown_token_calls'] else ''))
row('grasp_plan', lambda s: f'{len(s["grasp"])} 次，全部 {Counter(g["status"] for g in s["grasp"]).most_common(1)[0][0] if s["grasp"] else "-"}；返回候选 {sum(g["returned"] or 0 for g in s["grasp"])} 个，编译拒绝 {sum(sum(g["rejected"].values()) for g in s["grasp"])} 个（' + '；'.join(f'{k}×{v}' for k, v in sum((g['rejected'] for g in s['grasp']), Counter()).items()) + '）')
row('动作被拒', lambda s: '；'.join(f'{esc(k)} ×{v}' for k, v in s['errors'].items()) or '无')
row('路径筛查拒绝的最小余量', lambda s: ', '.join(f'{x["min_margin_mm"]} mm' for x in s['refusals']) or '—')
row('物体抬升（私有刚体记录）', lambda s: '无物体 >1 cm' if not any(v['max_rise_m'] > 0.01 for v in s['audit']['objects'].values()) else esc(s['audit']['most_lifted_object']))
row('私有接触记录', lambda s: f'{s["contacts"]["sampled_steps"]} 步，{s["contacts"]["contact_points"]:,} 接触点，最大 {s["contacts"]["max_force_N"]:.1f} N' if s.get('contacts') else '—')
row('工具使用', lambda s: ', '.join(f'{k}×{v}' for k, v in s['tools'].most_common()))
row('动作视频（仿真 1 倍速）', lambda s: f'{s["video_s"]:.2f} s')
row('源码未变 / 禁止操作', lambda s: f'{"是" if s["source_unchanged"] else "否"} / {"无" if not s["forbidden"] else esc(s["forbidden"])}')
h.append('</table></div>')

h.append('<h2>失败原因（宿主离线诊断）</h2><ol>'
         '<li><b>Contact-GraspNet 预抓距离与 B601 编译器不匹配。</b>本任务的隔离服务以默认参数构造 <code>ContactGraspNetApiProposer</code>（<code>isolated_service.py:86</code>），预抓距离 80 mm；ORA 编译器要求接近距离 ≤50 mm（<code>grasp_compiler.py:138</code>）。seed 32 的 39 个学习候选全部以“grasp approach exceeds bounded servo distance”被拒。stack_blocks 早已显式设为 40 mm，本任务遗漏。</li>'
         '<li><b>没有几何俯抓后备。</b>seed 6 的目标是平躺的薄手机，CGN 9 次请求均返回 0 个候选；本任务只接 CGN，没有 stack_blocks 的当前 RGB-D 几何俯抓/倾斜候选族兜底。</li>'
         '<li><b>路径筛查把“接近目标”当作碰撞。</b><code>observed_clearance.py</code> 用机器人碰撞球对当前全部点云（包括要抓的目标与带面）保留 15 mm 余量，靠近目标时余量必然变负。两组共 11 次拒绝（seed 32 七次、seed 6 四次），最小余量 −4.3 至 −7.8 mm，多数发生在 precontact 段末端。</li>'
         '<li><b>（已修复）日志死锁。</b>第一次 seed 32 运行中，路径筛查在 ORA 打开 <code>controller/action-0019.jsonl</code> 之后拒绝，序号未推进，之后所有动作（含 wait、recover）报 “refusing to overwrite a controller journal”，0 物理步。修复：拒绝时把日志改名为 <code>refused-*</code> 保留并释放序号（单测通过）。重跑中两组 11 次拒绝均未再死锁。</li></ol>'
         '<h3>建议的下一步修复（未执行）</h3><ul><li>隔离服务构造 <code>ContactGraspNetApiProposer(hover_offset_m=0.04)</code>，与 B601 40 mm profile 一致。</li>'
         '<li>接入与 stack_blocks 相同的混合候选：CGN + 当前 RGB-D 几何俯抓，并按机器人安装原点生成背离基座的倾斜与有界接触上移。</li>'
         '<li>路径筛查在 precontact/contact 段排除当前目标掩码内的点（或降为目标附近的手指专用检查），带面与其他物体仍保留余量。</li>'
         '<li>在 ORA 层让“打开日志后、写回执前”的任何异常都释放序号，避免同类死锁。</li></ul>')

h.append('<h2>准入（同一源码指纹）</h2><table><tr><th>项目</th><th>run</th><th>结果</th></tr>' + ''.join(f'<tr><td>{a}</td><td>{b}</td><td class="ok">通过</td></tr>' for a, b in PROOFS) + '</table>'
         '<p class="mut">另有 formal-1d9fb709（seed 6 第一次）在发出模型调用前被宿主停止（HOST_STOP.json），不计入结果。</p>')

h.append('<h2>视频与最终画面</h2><p class="mut">motion_only：只拼接动作片段，按 simulation_seconds 一倍速；任务原生 640×480 + 56 px 时间栏；H265 有损，原始帧与完整深度保留在 run 目录。</p>')
for s in S:
    h.append(f'<h3>seed {s["seed"]} · {esc(s["validity"])}</h3><div class="vids">')
    for cam, label in (('head', '顶部'), ('left_wrist', '左腕'), ('right_wrist', '右腕')):
        h.append(f'<div><div class="mut">{label}</div><video controls muted playsinline src="{s["tag"]}-{cam}-motion-only.mp4"></video></div>')
    if s['frame_file']: h.append(f'<div><div class="mut">最后一帧（顶部）</div><img alt="最终画面" src="{s["frame_file"]}"></div>')
    h.append('</div>')

h.append('<h2>逐轮记录</h2><p class="mut">模型返回的报告摘要与本轮工具，不含隐藏思维链。</p>')
for s in S:
    h.append(f'<h3>seed {s["seed"]} · {esc(s["validity"])}</h3>')
    for rd in s['rounds']:
        rep = rd['report']; h.append(f'<details><summary>第 {rd["n"]} 轮 · {esc(", ".join(rd["tools"]))} · {s["call_s"][rd["n"]-1]:.0f} s</summary><table>')
        for k, label in (('observation', '观察'), ('judgement', '判断'), ('uncertainty', '不确定性'), ('needed_information', '需要的信息'), ('next_action', '下一步'), ('verification', '验证标准'), ('previous_result', '上一步结果')):
            if k in rep: h.append(f'<tr><th style="width:110px">{label}</th><td>{esc(rep[k])}</td></tr>')
        h.append('</table></details>')
h.append('<h2>局限</h2><ul><li>两个有效 seed 均失败，不构成成功率；B601 替换，非官方基准。</li><li>失败原因来自宿主离线诊断；修复建议尚未实施和验证。</li>'
         '<li>数据容器 fuse2fs 挂载层 O_TRUNC 问题仍待修复；本报告写入使用显式截断，harness 使用原子写入。</li></ul></main></body></html>')
write(OUT/'REPORT.html', '\n'.join(h))
write(OUT/'summary.json', json.dumps([{k: v for k, v in s.items() if k != 'rounds'} for s in S], ensure_ascii=False, indent=1, default=str))
print(OUT)
