import json,glob,html,markdown
from collections import defaultdict
from pathlib import Path
D=Path('/srv/zrh/.isaac-test-data/work/ora-task-compat/generic/delivery-rescore-20261108')
NAMES={'arrange_largest_number':'排列最大数字','play_tic_tac_toe':'井字棋','press_by_number':'按数字按键','deposit_coin':'投硬币','plug_in_charger':'插充电器','insert_tubes':'插试管','push_T':'推 T 形块','play_Xylophone':'敲木琴','sweep_blocks':'扫方块','store_laptop_and_headphones':'收纳笔记本与耳机','make_toast':'烤面包','organize_table':'整理桌面'}
CFG={'1_astra_orig':'① astra 自主校准（B601+SAM3，11-03）','2_terra_final':'② terra 最终版（B601+SAM3）','3_astra_final':'③ astra 最终版（B601+SAM3）','4_astra_nosam':'④ astra 无 SAM3（B601）','5_b601_oracle':'⑤ B601 真值','6_arx_oracle':'⑥ ARX X5 真值','7_sol_sam3':'⑦ sol 最终版（B601+SAM3，gpt-6.1-sol）'}
S=defaultdict(list)
H_FINAL='最终版（11-03 自主校准的 9 项通用修正 + reach_map）'
NO_TRUTH='否（只有本轮两路 RGB-D、机器人本体状态与 URDF）'
TRUTH='是，部分（scene_truth：可动物体实时位姿/尺寸/功能点、桌面、机器人基座；固定物体如存钱罐、试管架、目标垫、木琴缺失）'
DETAIL={
 '1_astra_orig':('①','gpt-6-astra · high','B601-RS','有（SAM3 分割 + Contact-GraspNet + grasp_execute）','11-03 自主校准过程中（通用修正逐步加入，部分运行已是最终版）',NO_TRUTH,'142.9M（含 1 次作废重跑）'),
 '2_terra_final':('②','gpt-6.1-terra · high','B601-RS','有（SAM3 + Contact-GraspNet + grasp_execute）',H_FINAL,NO_TRUTH,'99.3M'),
 '3_astra_final':('③','gpt-6-astra · high','B601-RS','有（SAM3 + Contact-GraspNet + grasp_execute）',H_FINAL,NO_TRUTH,'118.2M（20 个独立运行；另 4 个与①共享，计入①）'),
 '4_astra_nosam':('④','gpt-6-astra · high','B601-RS','无（模型自行规划抓取）',H_FINAL+' + 抓取日志；CLI 内存上限中途 4→8 GiB',NO_TRUTH,'122.2M（含 1 次作废重跑）'),
 '5_b601_oracle':('⑤','gpt-6-astra · high','B601-RS','无',H_FINAL+' + 抓取日志 + scene_truth',TRUTH,'129.7M'),
 '6_arx_oracle':('⑥','gpt-6-astra · high（请求 Fast 档，服务端未确认）','ARX X5（RoboDojo 原生）','无','最终版通用修正移植到 ARX（ORA 原生工具层）+ reach_map + 抓取日志 + scene_truth',TRUTH,'126.2M（含 2 次作废）'),
 '7_sol_sam3':('⑦','gpt-6.1-sol · high','B601-RS','有（SAM3 + Contact-GraspNet + grasp_execute）',H_FINAL,NO_TRUTH,'158.2M'),
}
for f in glob.glob(str(D/'scores/*.json')):
    x=json.load(open(f));S[x['config']].append(x)
def summ(xs):
    a=defaultdict(int)
    for x in xs:
        for k,v in x['actions'].items():a[k]+=v or 0
        a['rounds']+=x['rounds']['total'];a['nophys']+=x['rounds']['no_physical_action']
    n=len(xs);return n,sum(x['progress_score'] for x in xs)/n,sum(bool(x['own_success']) for x in xs),sum(bool(x['near_success']) for x in xs),a
css=""":root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6a66;--line:#e2dfd7;--card:#fff;--hi:#e8f3ec}@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#a3a19a;--line:#33322f;--card:#1f1f1d;--hi:#1f3a2a}}
body{background:var(--bg);color:var(--fg);font:15px/1.6 system-ui,'Noto Sans CJK SC',sans-serif;margin:0;padding:24px 16px}main{max-width:1100px;margin:auto}h1{font-size:26px}h2{font-size:19px;margin:32px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:13px}td,th{border:1px solid var(--line);padding:5px 7px;text-align:left;vertical-align:top}th{background:var(--card)}.hi{background:var(--hi);font-weight:600}.mut{color:var(--mut)}.wrap{overflow-x:auto}details{border:1px solid var(--line);border-radius:6px;padding:6px 10px;margin:6px 0;background:var(--card)}summary{cursor:pointer;font-weight:600}"""
h=[f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>独立重新评分</title><style>{css}</style></head><body><main>',
'<h1>RoboDojo 12 任务 · 七组实验独立重新评分（不用原版奖励）</h1>',
'<p class="mut">154 个运行（7 组 × 同一组 22 个 task/seed）。每个任务定一条里程碑阶梯（满分 100，各组同一标准），以宿主私有物理记录为主要证据、视频帧确认、模型自述不算证据；每个工具调用分为有效 / 必要支撑 / 浪费 / 有害。由 6 个独立评审子代理按同一细则完成，Claude 汇总。评分细则见 RUBRIC.md，逐运行明细见 scores/，任务说明见下文。</p>',
open('/tmp/zrh-archive/scratchpad/rescore-summary.html').read(),
'<h2>总表</h2><div class="wrap"><table><tr><th>组</th><th>LLM 模型</th><th>机械臂</th><th>SAM3 + 抓取模型</th><th>harness 版本</th><th>完整环境信息 / 环境建模坐标</th><th>平均进度分</th><th>严格成功</th><th>≥80 分</th><th>浪费</th><th>无物理动作的轮次</th><th>token（整批合计）</th></tr>']
for c in sorted(S):
    n,m,s,nr,a=summ(S[c]);t=a['total']
    d=DETAIL[c]
    h.append(f'<tr class="{"hi" if c=="6_arx_oracle" else ""}"><td>{d[0]}</td><td>{d[1]}</td><td>{d[2]}</td><td>{d[3]}</td><td>{d[4]}</td><td>{d[5]}</td><td>{m:.1f}</td><td>{s}/22</td><td>{nr}/22</td><td>{a["wasted"]/t*100:.0f}%</td><td>{a["nophys"]/a["rounds"]*100:.0f}%</td><td>{d[6]}</td></tr>')
h.append('</table></div><p class="mut">①与③共享 4 个运行（敲木琴 s11、扫方块 s40、收纳 s2、整理桌面 s15，11-03 当天已用最终版 harness）；剔除后①平均 35.8 分、成功 1/18，③ 38.4 分、成功 1/18。</p>')
h.append('<h2>逐任务平均进度分</h2><div class="wrap"><table><tr><th>任务</th>'+''.join(f'<th>{DETAIL[c][0]}</th>' for c in sorted(S))+'</tr>')
for t in NAMES:
    vals=[]
    for c in sorted(S):
        v=[x['progress_score'] for x in S[c] if x['task']==t];vals.append(sum(v)/len(v))
    best=max(vals)
    h.append(f'<tr><td>{NAMES[t]}</td>'+''.join(f'<td class="{"hi" if v==best else ""}">{v:.1f}</td>' for v in vals)+'</tr>')
h.append('</table></div>')
h.append('<h2>严格成功与接近成功的运行</h2><table><tr><th>组合</th><th>任务 / seed</th><th>进度分</th><th>结果</th></tr>')
for c in sorted(S):
    for x in sorted(S[c],key=lambda x:-x['progress_score']):
        if x['near_success'] or x['own_success']:
            h.append(f'<tr><td>{DETAIL[c][0]} {DETAIL[c][1].split(" ·")[0]}</td><td>{NAMES[x["task"]]} s{x["seed"]}</td><td>{x["progress_score"]}</td><td>{"严格成功" if x["own_success"] else "接近成功"}：{html.escape(str(x.get("key_failure") or x.get("notes") or "")[:220])}</td></tr>')
h.append('</table><h2>各任务评审说明（里程碑、对比、浪费与精简建议）</h2>')
for t in NAMES:
    md=(D/f'task-notes/{t}.md').read_text()
    h.append(f'<details><summary>{NAMES[t]}</summary>{markdown.markdown(md,extensions=["tables"])}</details>')
h.append('<h2>局限</h2><ul><li>每个 task/seed 每组只有 1 次运行；“严格成功”是评审对终态的判断，非官方评估器。</li><li>部分目标位置（数字垫、T 形目标、木琴）scene_truth 无法提供，评审按布局文件或终态推断。</li><li>⑥ 整理桌面 s45 因动作超时被取消 5 次，只跑 10 轮，属基础设施问题。</li><li>⑦ 由另外 3 个评审子代理按同一阶梯与分类规则评分（复用先前的评分脚本，并在 ③/⑥ 上复现了原分数）。其中一位评审指出视频帧时间应按 .ffconcat 时长换算而非帧号/25，先前部分截帧时刻可能略有偏差；评分以物理记录为主，影响有限。</li><li>井字棋对手机械臂在所有运行中都没有动，需要检查 harness 是否驱动了对手。</li></ul></main></body></html>')
(D/'REPORT.html').write_text('\n'.join(h))
print('ok')
