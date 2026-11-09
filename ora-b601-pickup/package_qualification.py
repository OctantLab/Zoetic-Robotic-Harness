"""Assemble host engineering evidence; reports must never enter a policy run."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from assess_qualification import assess

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('--basic',type=Path,required=True)
    p.add_argument('--bench',type=Path,required=True);p.add_argument('--clutter',type=Path,required=True)
    a=p.parse_args();out=HERE/'reports/parity-20261028';out.mkdir(exist_ok=True)
    basic=json.loads((a.basic/'result.json').read_text())
    fk=json.loads((a.basic/'fk-actual-checks.json').read_text())
    tests=ET.parse(out/'regression.xml').getroot()[0].attrib
    suites=[]
    for name,path in [('独立台架：保留桌面和瓶子、停放原杂物',a.bench),('原版杂物桌面：同瓶位、保留所有杂物',a.clutter)]:
        d=assess(path)
        selected=max(d['vials'],key=lambda v:v['maximum_height_gain_m'])
        arm=min(('left','right'),key=lambda k:selected['following'][k]['relative_position_drift_raised_m'] or float('inf'))
        drift=selected['following'][arm]['relative_position_drift_raised_m']
        height_hold=selected['minimum_height_gain_in_hold_m']>=.10 and selected['final_hold_window_sim_s']>=.399
        contact_pairs=[pair for action in d['stop_analysis']['actions'] for pair in action['private_contact_pairs'] if pair['force_bearing_samples']]
        matching=[pair for pair in contact_pairs if pair['actor1'].endswith('/Vial_'+str(selected['index']))]
        bilateral=all(any(pair['actor0'].endswith('/'+finger) for pair in matching) for finger in ('gripper_left','gripper_right'))
        suites.append(dict(name=name,path=str(path.resolve()),selected_vial=selected,arm=arm,
            mechanical_height_follow_hold_criteria=bool(height_hold and drift is not None and drift<.005 and bilateral),
            bilateral_contact_recorded=bilateral,diagnostic_failure_counts=d['stop_analysis']['failure_counts'],
            non_vial_force_bearing_pairs=[pair for pair in contact_pairs if '/Vial_' not in pair['actor1']],
            contact_separation_min_m=min((x['minimum_reported_separation_m'] for x in contact_pairs if x['minimum_reported_separation_m'] is not None),default=None),
            evidence=str((path/'private-qualification-assessment.json').resolve()),
            visual_review='See separate visual-review.json; no automatic success from height alone.',
            video=str((path/'qualification-media/media-verification.json').resolve())))
    matrix=[
        ['机器人身份、关节顺序、设计限位、TCP','已绑定B601并读回/FK核对','X5有专用绑定；二者数值不相同'],
        ['双臂原ORA工具、CGN/PCA、动作回执','已适配并实测','使用同类工具和回执，B601专属几何'],
        ['观察净空、抓取对称/关节余量、移动对称','三个原未移植能力已启用','X5已配套；B601不冒用X5第六关节余量定理'],
        ['相机安装、渲染外参、深度无效帧','B601刚性安装校核/同帧重取，三路可用','X5原生相机；均非真实玻璃传感器精度认证'],
        ['重力与驱动','B601开启重力、36/14Nm，肩肘独立增益','原X5关闭机器人重力、100Nm；未照抄'],
        ['执行窗口、停滞和保留夹持','B601自适应0.8–3.0秒、检查进展、保留夹持','复用原ORA机制，机器人专属参数'],
        ['自碰撞/双臂筛查','源球模型+连杆3/5源凸包，离散路径筛查','X5已有自有球模型和筛查；不是全场景保证'],
        ['停止原因和私有接触','物理步诊断、对象/法向力/分离只留宿主','比基本执行回执更详细；不参与在线动作判定'],
        ['任务覆盖','本轮10cm完成样例均为右臂；左臂开合/运动/感知与早期3cm试抬有证据','不能把右臂样例外推为双臂所有瓶位成功'],
        ['实测净距/指腹触觉/真实夹持力','仍未独立认证；旧120Hz台架不等于新ORA250Hz标定','本地X5同样未声明物理净距和完整触觉标定'],
        ['完整CuRobo轨迹优化','B601未初始化，3个完整路径接口明确拒绝','X5保留原实现；本任务主执行链使用IK与分段控制'],
        ['场景/闭合扫掠/连续穿透资格','未覆盖全部场景、负载、轨迹及cooked collider','X5成功样例也不等于已有此项认证'],
        ['新正式CLI隔离及原生工具预检','本轮为宿主工程测试，正式模型运行前必须重预检','历史绿灯不能覆盖本轮新代码']]
    data=dict(date='2026-10-28',host_only=True,llm_calls=0,official_benchmark=False,
        basic_run=str(a.basic.resolve()),basic=basic,
        max_fk_position_error_m=max(x['position_error_m'] for x in fk),
        max_fk_orientation_error_rad=max(x['orientation_error_rad'] for x in fk),
        regression=tests,standalone_cpu_scripts_passed=6,scenarios=suites,parity_matrix=matrix,
        all_adaptation_equivalent_to_x5=False,all_workspace_collision_free=False,
        historical_failures_preserved=True,
        limits=['Single scene samples are not a success-rate estimate; CGN proposals vary even at fixed bottle seed.',
            'Source design geometry and simulation tuning are not real-device calibration.',
            'No private contact/pose/history data were provided to a restricted CLI; no LLM was called.'])
    (out/'VALIDATION.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    lines=['B601-RS / ORA 最终适配与验证记录','日期：2026-10-28','',
        '本轮是宿主工程资格验证，未调用LLM，不能冒充新的自主CLI实验或官方分数。',
        '已补齐主要ORA机器人接口；不能宣称所有能力、全工作区和实机均与X5等价。','',
        f"CPU组合回归：{tests['tests']}项，失败{tests['failures']}，错误{tests['errors']}；另6个独立回归脚本通过。",
        f"基础GPU：{basic['ik_checks']}个IK检查，双臂6个实际动作、3次双腕相机门控、两臂真实感知接口通过。",
        f"基础采样最大FK位置差：{data['max_fk_position_error_m']*1000:.4f}mm；姿态差：{data['max_fk_orientation_error_rad']:.6f}rad。",
        '质量/惯量为PhysX正值及有限性检查，不能冒充实物质量分布标定。','',
        '两个集成场景（相同桌面、相同两瓶位；CGN每次重新采样）：']
    for s in suites:
        v=s['selected_vial'];following=v['following'][s['arm']]
        lines.extend([s['name'],f"  run: {s['path']}",
            f"  最高抬升{v['maximum_height_gain_m']*100:.3f}cm；最终{v['final_height_gain_m']*100:.3f}cm；末0.4秒最低{v['minimum_height_gain_in_hold_m']*100:.3f}cm。",
            f"  离台后相对{s['arm']}夹爪位置变化：{following['relative_position_drift_raised_m']}m；双指接触：{s['bilateral_contact_recorded']}。",
            f"  10cm/随动/保持机械证据组合：{'通过' if s['mechanical_height_follow_hold_criteria'] else '未通过'}；请结合独立图像审阅。",
            '  动作状态统计：'+json.dumps(s['diagnostic_failure_counts'],ensure_ascii=False),
            f"  报告接触最小分离：{s['contact_separation_min_m']}m（仅采样接触，不是全场景无穿透证明）。",''])
        if s['non_vial_force_bearing_pairs']:
            lines.append('  非瓶子接触仍存在：'+ '; '.join(
                f"{x['actor0'].split('/')[-1]} / {x['actor1'].split('/')[-1]}，法向力峰值{x['peak_reported_normal_force_N']:.2f}N"
                for x in s['non_vial_force_bearing_pairs']))
    lines.extend(['与当前本地固定版本ORA/X5的适配对照：']+[' | '.join(row) for row in matrix])
    lines.extend(['','本轮关键修复：',
        '1. 三项ORA几何辅助改用B601厂家URDF/STL、独立descriptor及SHA绑定，不复制X5指爪尺寸和第六关节假设。',
        '2. J2/J3增益1200/60→2400/84.85→4800/120；原力矩上限及重力不变。各版本结果保留，不用一例成功抹掉复测失败。',
        '3. 新验证发现link3/link5实际自接触却被相邻豁免漏检；新增源碰撞凸包保守筛查与0.02rad路径采样，保留真实碰撞保护。',
        '4. 抓住与抬高分开验证；原姿态不可达时使用公开机器人IK提供的姿态/位置候选，不读取瓶子真值来选动作。',
        '5. 修正X5自由闭合/时长文字泄漏及同进程共享常量污染；108项组合回归验证两机器人绑定可共存。','',
        '历史失败：bench-203bc27a承重跟踪偏差；clutter-581d3e6a与bench-538a9eec暴露自接触；bench-849d18af/a18ddecc试抬成功但10cm原姿态不可达；bench-979d510d复测仍14.6mm残差并触发停滞。完整原始目录均保留。',
        '已通过clutter-1e1c3d5b：工具建议转动15°后完成约12.3cm抬升；这不是把该旧轨迹给未来CLI。',
        'clutter-24d8a282因验证脚本未捕获公开precommit拒绝而退出，未当成成功；现已记录错误封装并尝试不同候选，未绕过预检查。',
        '必须保留的未通过项：独立台架接近时碰台面，指腹/瓶子采样负分离最高约1.7mm。未完成视觉网格与实际cooked collider的全链路一致性、闭合扫掠或连续穿透认证。',
        '正式CLI前仍须使用新代码做真实工具/私有标记隔离预检；本轮不把旧预检当作新证据。',
        '视频只含实际动作，按sim_seconds一倍速，H265/MP4、1280×960；来源640×480，底栏保留采集项目/仿真时间。'])
    (out/'VALIDATION.txt').write_text('\n'.join(lines)+'\n')
    print(str(out/'VALIDATION.txt'))


if __name__=='__main__':main()
