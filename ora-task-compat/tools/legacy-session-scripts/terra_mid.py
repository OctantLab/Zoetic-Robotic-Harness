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
