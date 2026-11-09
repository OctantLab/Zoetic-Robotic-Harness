"""Host-only report for match_and_pick_from_conveyor formal runs (2026-11-03)."""
import glob, html, json, os, shutil, sys
from collections import Counter
from pathlib import Path

D = Path('/srv/zrh/.isaac-test-data/work/ora-task-compat/match_and_pick_from_conveyor')
OUT = D / 'delivery-verify-fixes-20261103'; OUT.mkdir(exist_ok=True)
RUNS = [('formal-1ec272e8', '有效'), ('formal-0479c3e7', '有效')]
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
    grasp = []; grasp_exec = []
    for l in open(r/'private-tool-events.jsonl'):
        e = json.loads(l)
        if e.get('tool') == 'grasp_plan':
            cs = (e.get('result') or {}).get('candidates') or []
            grasp.append({'n': len(cs), 'reachable': sum(bool(c['ik_reachability']['reachable']) for c in cs),
                          'oblique_reachable': sum(bool(c['ik_reachability']['reachable']) and (c['ik_reachability'].get('approach_tilt_from_vertical_deg') or 0) >= 20 for c in cs),
                          'vertical': sum((c['ik_reachability'].get('approach_tilt_from_vertical_deg') or 0) < 20 for c in cs),
                          'standoff_m': [round(c['approach_delta']['translation_m'][0], 3) for c in cs]})
        if e.get('tool') == 'grasp_execute': grasp_exec.append(e)
    files = sorted(glob.glob(str(r/'path-screen/*refused*.json'))); refusals = [load(f) | {'segment_name': Path(f).name.split('-')[1]} for f in files]
    journals = sorted(p.name for p in (r/'controller').glob('*.refused-*.jsonl'))
    launch = load(r/'launch-status.json'); vr = load(r/'review-video/video-report.json')
    tl = [json.loads(l) for l in open(r/'motion-timeline.jsonl')] if (r/'motion-timeline.jsonl').exists() else []
    frame = (r/tl[-1]['paths']['head']) if tl else None
    frame = next((p for p in (frame, frame.with_suffix('.webp')) if p and p.exists()), None) if frame else None
    seed = cfg['layout_id']; tag = f'seed{seed}' + ('' if validity == '有效' else '-invalid')
    for cam in ('head', 'left_wrist', 'right_wrist'):
        dst = OUT/f'{tag}-{cam}-motion-only.mp4'
        if not dst.exists(): os.link(r/'review-video'/f'{cam}-motion-only.mp4', dst)
    if frame:
        dst = OUT/f'{tag}-final-head{frame.suffix}'
        if not dst.exists(): shutil.copyfile(frame, dst)
    return {'run': name, 'validity': validity, 'seed': seed, 'tag': tag, 'calls': len(calls), 'tokens': dict(tok), 'unknown_token_calls': unknown,
            'wall_s': launch['finished'] - os.path.getmtime(r/'config.json'), 'call_s': secs, 'termination': t['termination'],
            'reward': t['offline_evaluation'].get('original_reward'), 'source_unchanged': t.get('source_unchanged'),
            'forbidden': t.get('forbidden_operations'), 'contacts': t.get('private_contact_recording'), 'errors': dict(errors),
            'grasp': grasp, 'grasp_exec': grasp_exec, 'journals': journals,
            'refusals': [{'segment': f['segment_name'], 'arm': f['arms'][0]['arm'], 'min_margin_mm': round(f['arms'][0]['minimum_margin_m'] * 1000, 1),
                          'exempt': bool(f['arms'][0].get('finger_target_exemption'))} for f in refusals],
            'tools': Counter(t.get('tools_executed', [])), 'audit': load(r/'host-conveyor-audit.json'), 'video_s': None,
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
h = [f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>传送带修复验证</title><style>{css}</style></head><body><main>',
     '<h1>传送带匹配抓取 · 三项修复的新 seed 验证</h1>',
     '<p class="mut">2026-11-03 · B601-RS 双臂，非官方基准 · gpt-6-astra/high 原生 Codex CLI · SAM3 + Contact-GraspNet 按请求隔离 · 40 轮/3600 秒 · 新 seed 20、18 由宿主从 55 个原版布局中排除已用 6/32/36/37 后随机抽取 · 两 seed 并行，按用户要求豁免准入（admission-waiver.json）</p>',
     '<h2>结论</h2><div class="cards">']
for s in S:
    h.append(f'<div class="card"><div class="mut">seed {s["seed"]} · {esc(s["run"])}</div><div class="big bad">未完成（原版奖励 {s["reward"]}）</div>'
             f'<div>{s["calls"]} 轮 · {s["wall_s"]/60:.1f} 分钟 · {s["tokens"].get("total_tokens",0):,} tokens</div></div>')
h.append('</div><p>两个新 seed 都识别出了匹配物，但都没有抓起（私有记录中无物体离开带面超过 1 cm）。三项修复的验证结果：</p>')
def fixrow(name, verdict, cls, detail): h.append(f'<tr><td>{name}</td><td class="{cls}">{verdict}</td><td>{detail}</td></tr>')
h.append('<table><tr><th>修复</th><th>结论</th><th>证据</th></tr>')
fixrow('① 路径筛查拒绝后释放日志序号', '有效', 'ok', '；'.join(f'seed {s["seed"]}：{len(s["journals"])} 次拒绝均改名归档，之后动作继续执行，无死锁' for s in S))
fixrow('② 接触段目标附近豁免手指球', '已生效，但不够', 'warn', '；'.join(f'seed {s["seed"]}：拒绝 {len(s["refusals"])} 次（' + '、'.join(f'{k}×{v}' for k, v in Counter(x["segment"] for x in s["refusals"]).items()) + f'），其中接触段 {sum(x["exempt"] for x in s["refusals"])} 次已带豁免仍被拒，最小余量 {min(x["min_margin_mm"] for x in s["refusals"])}–{max(x["min_margin_mm"] for x in s["refusals"])} mm' for s in S) + '。剩余碰撞来自 6 cm 豁免半径外的带面/导轨或非手指连杆；另有自由空间 move 段被拒（按设计不豁免）。')
fixrow('③ 预抓 40 mm + 倾斜俯抓候选', '有效', 'ok', '；'.join(f'seed {s["seed"]}：候选 {sum(g["n"] for g in s["grasp"])} 个，可达 {sum(g["reachable"] for g in s["grasp"])} 个，全部来自 30–40° 倾斜族；竖直 CGN 候选 {sum(g["vertical"] for g in s["grasp"])} 个全部不可达；接近距离均为 0.04 m' for s in S) + '（修复前：CGN 候选全部因接近距离 80 mm 被编译器拒绝）')
h.append('</table><p><b>新暴露的问题</b>：唯一一次 grasp_execute（seed 18）被 B601 抓取间隙检查拒绝：接触位姿手指与点云间隙 3.0 mm &lt; 要求 5 mm。该检查与修复②的路径筛查是两道独立门，修复②未覆盖它。传送带持续移动，模型多轮规划后目标已移位，候选随之失效。</p>')
h.append('<h2>总览</h2><div class="wrap"><table><tr><th>项目</th>' + ''.join(f'<th>seed {s["seed"]}<br><span class="mut">{esc(s["validity"])}</span></th>' for s in S) + '</tr>')
def row(k, f): h.append(f'<tr><td>{k}</td>' + ''.join(f'<td>{f(s)}</td>' for s in S) + '</tr>')
row('run_id', lambda s: esc(s['run']))
row('原版奖励', lambda s: f'<span class="bad">{s["reward"]}</span>')
row('终止', lambda s: esc(s['termination']))
row('CLI 轮数 / 墙钟', lambda s: f'{s["calls"]} 轮 / {s["wall_s"]/60:.1f} 分钟')
row('tokens 输入(缓存)/输出(推理)/合计', lambda s: f'{s["tokens"].get("input_tokens",0):,}({s["tokens"].get("cached_input_tokens",0):,}) / {s["tokens"].get("output_tokens",0):,}({s["tokens"].get("reasoning_tokens",0):,}) / {s["tokens"].get("total_tokens",0):,}' + (f'；{s["unknown_token_calls"]} 轮未知' if s['unknown_token_calls'] else ''))
row('grasp_plan', lambda s: f'{len(s["grasp"])} 次；候选 {sum(g["n"] for g in s["grasp"])}，可达 {sum(g["reachable"] for g in s["grasp"])}（倾斜族 {sum(g["oblique_reachable"] for g in s["grasp"])}）')
row('grasp_execute', lambda s: f'{len(s["grasp_exec"])} 次' + ('：' + '；'.join(esc((e.get("error") or {}).get("code", "执行")) for e in s["grasp_exec"]) if s["grasp_exec"] else ''))
row('动作被拒', lambda s: '；'.join(f'{esc(k)} ×{v}' for k, v in s['errors'].items()) or '无')
row('路径筛查拒绝（段 / 余量）', lambda s: ', '.join(f'{x["segment"]} {x["min_margin_mm"]} mm{"（豁免中）" if x["exempt"] else ""}' for x in s['refusals']) or '—')
row('物体抬升（私有刚体记录）', lambda s: '无物体 >1 cm' if not any(v['max_rise_m'] > 0.01 for v in s['audit']['objects'].values()) else esc(s['audit']['most_lifted_object']))
row('私有接触记录', lambda s: f'{s["contacts"]["sampled_steps"]} 步，{s["contacts"]["contact_points"]:,} 接触点，最大 {s["contacts"]["max_force_N"]:.1f} N' if s.get('contacts') else '—')
row('工具使用', lambda s: ', '.join(f'{k}×{v}' for k, v in s['tools'].most_common()))
row('源码未变 / 禁止操作', lambda s: f'{"是" if s["source_unchanged"] else "否"} / {"无" if not s["forbidden"] else esc(s["forbidden"])}')
h.append('</table></div>')

h.append('<h2>建议的下一步（未执行）</h2><ul><li>抓取间隙检查（b601_grasp_clearance）对当前目标掩码内的点采用与路径筛查相同的手指豁免，或把接触位姿要求从 5 mm 改为只对非目标点生效。</li>'
         '<li>路径筛查的豁免改为“目标掩码内的点”而不是固定 6 cm 半径，并单独给带面一个较小余量；记录受限的具体连杆以便定位。</li>'
         '<li>传送带目标会移动：在 grasp_plan 返回后的同一轮立即执行，或提供基于带速的位置预测。</li></ul>')
h.append('<h2>视频与最终画面</h2><p class="mut">Codex 交付格式：1280×960、底部时间栏、libx265 CRF 18、25 fps，motion_only 按仿真时间一倍速；已完整解码校验。原始帧与完整深度保留在 run 目录。</p>')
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
h.append('<h2>局限</h2><ul><li>每 seed 1 次运行，均失败，不构成成功率；B601 替换，非官方基准。</li><li>准入证明按用户要求豁免；修复后未重新做机械验收。</li><li>修复②受限连杆来自余量推断，记录中未保存具体球体名称。</li></ul></main></body></html>')
write(OUT/'REPORT.html', '\n'.join(h))
write(OUT/'summary.json', json.dumps([{k: v for k, v in s.items() if k != 'rounds'} for s in S], ensure_ascii=False, indent=1, default=str))
print(OUT)
