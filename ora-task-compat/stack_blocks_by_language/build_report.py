"""Evidence-backed host engineering report, never a policy input."""
import json,sys,hashlib,shutil,xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import STORAGE_UUID, ensure_storage,require_data_path,IMAGE,mount_info,TEST

def read(p,default=None):return json.loads(p.read_text()) if p.is_file() else default
def save(p,v):
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n');q.replace(p)
def main():
    base=ensure_storage()/'work/ora-task-compat/stack_blocks_by_language';one=base/'compat-1ba225c8';two=base/'compat-7cf1324d';last=require_data_path(sys.argv[1]);out=last/'REPORT.txt'
    source=read(last/'source-manifest.json');basic=read(one/'result.json');remaining=read(two/'result.json');workspace=read(last/'result.json');cams=read(one/'camera-checks.json');geom=read(one/'visual-physics-checks.json');motions=read(one/'motion-receipts.json')
    limits=read(one/'joint-layout.json');tree=ET.parse(ROOT/'work/ora-b601-pickup/robot/robot.urdf').getroot();limit_errors={}
    for arm,row in limits.items():
        error=[]
        for name,actual in zip(row['joint_names'],row['joint_limits'][0]):
            lim=tree.find(f"joint[@name='{name}']/limit");expect=[float(lim.get('lower')),float(lim.get('upper'))];error.extend(abs(x-y) for x,y in zip(actual,expect))
        limit_errors[arm]=max(error)
    physical_errors=[v['pose_error']['translation_m'] for x in motions for v in x['receipt']['arms'].values() if v.get('targeted') and v.get('pose_error')]
    summary={'generated_singapore':datetime.now(ZoneInfo('Asia/Singapore')).isoformat(),'private_host_only':True,'runs':[str(one),str(two),str(last)],
        'basic':basic,'remaining':remaining,'workspace':workspace,'wider_workspace':read(base/'compat-e238943a/result.json'),'direct_attempt':read(base/'compat-2805783d/result.json'),'formal_cli_ready':False,'task_success_tested':False,
        'joint_limit_max_error_rad_or_m':limit_errors,'max_fk_error_m':max(x.get('fk_position_error_m',0) for row in geom for x in row['checks']),
        'max_fabric_position_error_m':max(x.get('fabric_position_error_m',0) for row in geom for x in row['checks']),
        'small_move_translation_errors_m':physical_errors,'depth_valid_min':min(x['valid_fraction'] for row in cams for x in row['cameras'].values()),
        'storage':{'backing_file':str(IMAGE),'disk':mount_info(TEST),'container':mount_info(base),'container_free_GiB':shutil.disk_usage(base).free/2**30},
        'source_revisions':source['source_revisions'],'required_revisions':source['required_revisions'],'repaired_robot':source['b601_asset_repair']['robot'],
        'video':read(last/'media/media.json'), 'earlier_video':read(one/'media/media.json')}
    save(last/'compatibility-summary.json',summary)
    lines=[
        'stack_blocks_by_language / 原版场景 + 双臂 B601-RS 实际兼容诊断',
        '日期（新加坡）：'+summary['generated_singapore'],
        '结论：场景与基础机器人接口可运行；原版机器人已替换，因此不是官方原版基准。完整抓取/叠放与正式CLI准入尚未通过。',
        '',
        '兼容项目及实际证据',
        '1. 原版 layout 0 的三块积木、桌面和评估器保留；颜色类别 1/7/8 对应蓝/黄/橙，要求从下到上且双臂归位。',
        '   原文指令保留其拼写：'+basic['checks']['language_order']['instruction'],
        '   原版 is_stacked 的隔离合成输入检查：正确顺序=1，反序=0，XY分离=0；未把真实场景摆成成功姿态。',
        '2. 双臂固定基座保持原 X5 安装位置：(-.3,-.45,.765) 与 (.3,-.45,.765) m；关节按 joint1..joint6/joint_left/joint_right 名称映射。',
        '   实际限位与源URDF最大误差：'+str(limit_errors),
        '3. PhysX 重力始终开启，逐体读回均非 disableGravity；前三轴 36Nm、后三轴14Nm；肩/肘 stiffness=4800，其余1200，gripper=30N模拟驱动上限。',
        '   1秒仿真保持最大关节漂移：'+str(basic['checks']['gravity_hold']['max_joint_drift_rad']),
        '4. 两臂各25mm末端抬升、空夹爪关闭/打开均返回 reached；实测平移误差(m)：'+str(physical_errors),
        '   该原生到位状态不等于满足旧B601协议3mm联合精度门槛；精细叠放仍须另验。',
        '5. 双臂同时位移后 recover_motion 同时归位：'+json.dumps(remaining['checks'].get('simultaneous_recovery'),ensure_ascii=False),
        '6. 三路原生 RGB-D 为640x480，float32米制 depth-m.npy 和逐帧 renderer 标定；基础样本有效深度比例最小值='+str(summary['depth_valid_min']),
        '   光学标定来自仿真渲染器/机器人反馈，不是现实独立标定；归位时腕相机主要看夹爪与桌边，不能观察积木区域。',
        '7. 三个姿态的20个机器人刚体 Fabric 变换与 PhysX 对齐；最大位置差(m)='+str(summary['max_fabric_position_error_m']),
        '   URDF/规划FK与实测TCP最大位置差(m)='+str(summary['max_fk_error_m'])+'；RTX gate仅认证相机中可见连杆，不认证画外视觉网格。',
        '8. 原版桌面/积木/手指等71个碰撞prim已清点。三积木名义35mm立方体底面与桌面.765m间隙接近零，保持时无显著漂移。',
        '   该名义几何检查不是 cooked碰撞分离测量。机器人采样接触中的最小正分离约0.724mm，未测对象/全空间接触不能写成无穿模。',
        '',
        '工作区与动作验证',
        '固定竖直朝向的10个 CuRobo 样本均 no_valid_endpoint；有限采样不证明位置不可达。',
        'compat-e238943a中自由朝向8/8个工作区点通过CuRobo端点与路径筛查；move_free_space的抬升阶段完成，但两臂均在translate中间IK被拒绝，回执not_reached，之后归位成功。',
        '独立CPU位置IK找到自由朝向且通过冻结自碰撞筛查的高位候选；最终GPU检查：'+json.dumps({'workspace_ik':workspace.get('checks',{}).get('workspace_ik'),'physical_workspace':[{k:x.get(k) for k in ('arm','status','failure_code','recovery_status')} for x in workspace.get('checks',{}).get('physical_workspace',[])],'planning_table':workspace.get('checks',{}).get('planning_table')},ensure_ascii=False),
        '',
        '不兼容 / 待验证',
        '- compat-2805783d原生move_pose/free_space直接路线尝试在Kit初始化阶段挂起，未加载场景或执行动作；已按PID/归属核验仅SIGTERM本run Kit及其zenity子进程，保存审计并释放锁。该路线物理到达仍未验证。',
        '- 同一进程再次 env.reset 实测出现 rgba 空缓冲；restart_round 已在任务子类明确拒绝。每个episode必须新进程+新run_id。',
        '- CuRobo全轨迹优化未初始化；适配只支持已用的SDK IK+关节插补。不能称为全场景无碰撞规划。',
        '- 原版规划桌面顶高按.740m而场景台面实际.765m，存在25mm差；本轮未修改原版规划器或放宽碰撞筛查。低位接近/放置必须解决或独立验证此差异。',
        '- 真实抓块、负载保持、释放/退开后的稳定、完整蓝黄橙叠放、腕部目标近景和高速穿越未验证。',
        '- 指腹净距、实际指力、滑脱和现实TCP/外参没有独立标定。',
        '- 本轮未调用实验LLM、未运行正式任务；后续必须重新通过当前代码/二进制绑定的真实CLI能力及私有标记隔离预检。',
        '- SAM3/Contact-GraspNet的历史服务PID 761018/761019继续存在；本轮未启动、调用或终止它们。worker用导入守卫阻止模型/LLM客户端；前/中/后GPU与进程记录保留。',
        '',
        '版本与实际修改',
        'ORA基准提交：4d7a26f7c52a18a9f1af292e967aa8b7a526ac61；IsaacSim5.1.0.0、torch2.7.0+cu128、Warp1.11.0。',
        json.dumps({'source_revisions':source['source_revisions'],'required_revisions':source['required_revisions'],'robot':source['b601_asset_repair']['robot']},ensure_ascii=False,indent=2),
        '仅新增/修改 work/ora-task-compat/stack_blocks_by_language/ 下源码；复用修复扁平刚体 b601-flat-v1.usdc，校验sha256，禁止重建共享历史资产。',
        '修正诊断中layout_manager所有者和公开recover_pose到底层recover_motion的映射；为重复reset添加明确拒绝。',
        '缓存清理审计：'+', '.join(str(x) for x in sorted(base.glob('cache-reclaim-*.json'))),
        '只回收已退出且无进程引用的可重建runtime/cache；原图、数值深度、视频、场景和日志保留。',
        '',
        '验证命令与退出状态',
        'python3 -B work/ora-task-compat/stack_blocks_by_language/launch.py  # compat-1ba225c8: 6个动作通过，因诊断归位工具名错误退出1；保留原结果。',
        'python3 -B work/ora-task-compat/stack_blocks_by_language/launch.py --worker complete_remaining.py  # compat-7cf1324d: 同时归位通过；重复reset空缓冲退出1。',
        'python3 -B work/ora-task-compat/stack_blocks_by_language/launch.py --worker validate_workspace.py  # compat-e238943a: 诊断退出0，8/8端点通过，但两臂分段路线not_reached；不等于动作成功。',
        'python3 -B work/ora-task-compat/stack_blocks_by_language/launch.py --worker validate_workspace.py  # '+last.name+': '+str(read(last/'status.json')),
        'python3 -B work/ora-task-compat/stack_blocks_by_language/launch.py --worker validate_direct.py  # compat-2805783d: Kit初始化Hang，未执行动作，已停止本run子进程，返回-15。',
        '所有GPU子进程全生命周期持有 /run/user/UID/ora-b601-four-task-compat-gpu.lock；IPC目录为本人tmpfs。',
        '所有持久实验数据、缓存和生成USD均在 Test/_linux-data.ext4；UUID ZRH_STORAGE_UUID / rw / 来源与空间已实际核验。',
        '',
        '证据目录',str(one),str(two),str(last),
        '最终场景：'+str(last/'private-scene.usdc'),
        '自由朝向8点CuRobo验证与分段路线失败证据：'+str(base/'compat-e238943a'),
        '媒体：'+json.dumps(summary['video'],ensure_ascii=False),
        '早期基础动作视频：'+json.dumps(summary['earlier_video'],ensure_ascii=False),
        '视频为原生640x480画面追加56px时间栏，H265/MP4，motion_only按simulation_seconds 1倍速；原图和完整数值证据保留。',
        '诊断脚本/真值坐标/报告均为宿主材料，禁止作为后续CLI的历史或成功轨迹输入。',
    ]
    temp=out.with_suffix('.tmp');temp.write_text('\n'.join(lines)+'\n');temp.replace(out)
    print(out)
if __name__=='__main__':main()
