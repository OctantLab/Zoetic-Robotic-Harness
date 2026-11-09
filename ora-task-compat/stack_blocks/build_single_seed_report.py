"""Build a host-only report from one completed admission diagnostic run."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/'work'))
from isaac_storage import require_data_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    args = p.parse_args()
    run = require_data_path(args.run)
    def read(name):
        return json.loads((run/name).read_text())
    result = read('result.json')
    audit = read('admission-audit.json')
    isolation = read('cli-preflight/isolation-qualification.json')
    provider = read('cli-preflight/provider-qualification.json')
    binding = read('cli-preflight/audit-binding.json')
    video = read('video-manifest.json')
    selection = read('single-seed-test-request.json')
    closeout = read('test-closeout-status.json')
    checks = result['checks']
    receipts = [x['result']['receipt'] for x in read('motion-receipts.json')]
    gates = {k: checks[k]['passed'] for k in ('start','cameras','gravity_hold','planning_table_proxy',
                                            'workspace','motion_and_gripper','second_reset')}
    gates.update(native_cli_isolation=isolation['passed'], provider_image_and_tool_roundtrip=provider['passed'],
                 restricted_compute=audit['compute']['passed'], raw_depth=audit['original_depth']['passed'],
                 existing_sources_unchanged=audit['existing_sources']['passed'],
                 video_decode=all(x['decode_verified'] for x in video['videos']))
    blockers = [
        dict(id='B1', priority='P0', title='正式协调器尚未接到 stack_blocks',
             evidence=['work/ora-b601-pickup/run_trial.py:32','work/ora-b601-pickup/run_trial.py:46',
                       'work/ora-b601-pickup/run_trial.py:71'],
             finding='现有 run_trial 绑定 general_pickup、旧目标和完整工具面；本轮使用宿主兼容性验证器，没有任务 LLM 驱动动作。',
             completion='在任务目录实现专用协调器，接入已通过的适配器，固定 seed 映射和源码哈希、40次/3600秒调用上限、决策步进、全量外部审计。'),
        dict(id='B2', priority='P0', title='完整深度与本轮文件权限尚未接通',
             evidence=['work/ora-codex-cli/cli_gateway.py:48','work/ora-codex-cli/runtime/native_codex.py:607',
                       'work/b601-vision-control/run_access.py:5','admission-audit.json'],
             finding='gateway 未传 run_root；默认 CLI 缺少 /task /robot /calibration /observations /history /work /memory。36份完整深度存在宿主端，尚不能证明任务CLI和生成程序可读取。',
             completion='单独发布白名单公开根目录，五目录只读、work/memory仅本轮可写；真实CLI读取全深度/标定与厂家资料，实测跨调用记忆、拒绝原始证据覆盖及其他run/私有路径。'),
        dict(id='B3', priority='P0', title='工具白名单和禁止模型服务尚未实装',
             evidence=['ORA/ora/agent/tools/runtime/core.py:201','ORA/ora/agent/tools/runtime/core.py:320',
                       'ORA/ora/agent/tools/robot.py:247','admission-audit.json'],
             finding='现有19工具包括 vision_ground、vision_segment、grasp_plan、grasp_execute、check_task；缺 artifact_read。直接从 allowed_tools 删除 grasp_execute 会违反完整工具面的必需 mutation 约束。',
             completion='冻结任务专用工具面与说明，禁用入口在分发层拒绝且不初始化SAM3/CGN；实现受限artifact_read；finish仅声明结束；真实负测禁用工具、路径逃逸、过期观测和越权读取。'),
        dict(id='B4', priority='P0', title='私有评估仍能影响在线控制和回执',
             evidence=['ORA/ora/environment/backends/robodojo/bridge.py:681',
                       'ORA/ora/environment/backends/robodojo/bridge.py:730',
                       'ORA/ora/environment/backends/robodojo/sparse_motion.py:337',
                       'ORA/ora/environment/backends/robodojo/session.py:480',
                       'work/ora-b601-pickup/run_trial.py:132','work/ora-b601-pickup/run_trial.py:134',
                       'motion-receipts.json'],
             finding='8份原始回执均含 official_evaluator_queried/terminal_after_action/control_trace；旧协调器会整份转发，并依 _official_outcome 停止；native_tick 内部仍查询评估。当前宿主诊断允许读真值，不能原样接给模型。',
             completion='保留原版判定语义供宿主离线使用；与在线控制终止解耦，白名单投影动作反馈、错误与路径；验证标签/接触身份/评分及其停止时机不会回灌。'),
        dict(id='B5', priority='P1-before-formal', title='物理抓放与异常终态尚未补测',
             evidence=['result.json','workspace-summary.json','motion-receipts.json'],
             finding='只做空载抬臂、开闭爪和回位，以及24个IK/路径筛选探测；没有真实抓起、持物搬运、释放退开后稳定、滑脱/取消/部分失败。不存在完整场景与载荷连续碰撞证明。',
             completion='独立且不回灌模型的机械与反馈验收，核对实测手指状态、失败/取消终态、载荷与碰撞范围、抓放证据、近物腕相机可见性；不以预设成功轨迹指导任务模型，也不以任务成功率筛seed。'),
    ]
    tasks = [
        '先补B1—B4，再冻结实际运行代码、工具schema、公开目录投影、CLI二进制与依赖哈希。',
        '用最终接线重新运行真实CLI能力和隔离预检；本次基础预检不能替代新工具面/发布目录的资格。',
        '补B5物理与异常路径验收，并确认等待期间物理暂停、动作后刷新观测、旧观测与取消均有正确终态。',
        '统一观测ID、项目/仿真时间与深度格式声明；当前观测ID写layout-0而宿主实际布局为21，正式应采用不含seed的opaque ID。',
        '正式新输出采用约定无损NPZ(depth键)或明确声明实际NPY；三路640×480原生协议保持，不用放大冒充原生高分辨率。',
        '本报告供宿主工程审查，不能导入正式模型的提示、工作区、历史或记忆。正式运行另起全新run_id。',
    ]
    summary = dict(schema='b601.stack_blocks.single-seed-admission.v1', run_id=run.name,
        host_only=True, not_policy_memory=True, selection=selection, simulator_runs=1,
        robot_task_policy_calls=0, formal_cli_ready=False, task_success_tested=False,
        passed_components=gates, simulation_elapsed_wall_s=result['elapsed_wall_s'],
        executed_actions=len(receipts), reached_actions=sum(x['execution_status']=='reached' for x in receipts),
        workspace_probe_count=checks['workspace']['probe_count'],
        workspace_coverage_rows=len(checks['workspace']['coverage']),
        depth_files=audit['original_depth']['count'], cli_setup_usage=binding['usage_summary'],
        blockers=blockers, completion_order=tasks, closeout=closeout,
        evidence=['result.json','admission-audit.json','cli-preflight/isolation-qualification.json',
                  'cli-preflight/provider-qualification.json','cli-preflight/audit-binding.json',
                  'video-manifest.json','diagnostic-attempts.json','single-seed-evidence-index.json'])
    (run/'single-seed-readiness.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    motion = checks['motion_and_gripper']['rows']
    u = binding['usage_summary']
    text = f'''stack_blocks / 双臂 B601-RS：单 seed 正式测试前诊断
日期：2026-10-29；run_id：{run.name}

结论：基础仿真与原生CLI能力通过，当前尚不具备正式任务测试准入条件。
本次只开1个原版环境seed：eval_seed=0、环境seed/布局序号21（40mm积木）。
从该eval_seed的55个精确数字命名原版布局中一次随机选取；没有按结果重选。
原始选择记录：single-seed-test-request.json。原版场景、物体和评价规则未修改。
这是B601替换实验，不是原版机器人官方成绩。宿主诊断有私有几何访问权。

一、本轮实际完成
1. 仿真完整验证器退出0，墙钟{result['elapsed_wall_s']:.3f}秒，无记录错误。
   启动、三相机、1秒重力保持、规划桌面高度、可达性、空载动作、二次重置通过。
2. head/left_wrist/right_wrist均为原生640×480，float32米制深度。
   初始三路深度有效率100%；全12组观测共36份深度，逐文件尺寸/类型读取通过。
   标定来自本轮仿真渲染器和机器人连杆，不能称为实物独立标定。
   20个物理连杆Fabric/PhysX对齐、初始可见10连杆RTX几何检查通过。
3. 8个仿真执行器动作均reached：左右臂各抬高、闭爪、开爪、回位。
   请求抬高25mm，左右实测{motion[0]['vertical_motion_m']*1000:.3f}/{motion[1]['vertical_motion_m']*1000:.3f}mm；沿用原10mm/0.1rad到位阈值。
   左右回位误差{motion[0]['return_error_m']*1000:.3f}/{motion[1]['return_error_m']*1000:.3f}mm。不能把reached理解为目标零误差。
4. 24个双臂IK/原有路径筛选探测覆盖12项位置高度组合：三块积木接触/80mm悬停，
   以及一个空区三层堆叠接触/悬停位置，均至少有一臂可达。
   这些是宿主使用真值的必要可达性诊断，不是模型规划，也不是实际抓取/搬运。
5. 真实gpt-6-astra/high CLI隔离预检通过：实际命令执行、私有标记不可读、
   宿主home和STORAGE不可见、网络仅lo、本次workspace可写且初始无旧标记。
   provider标记、测试图像颜色识别、工具调用和结果续答4阶段通过。
   此处工具往返是合成预检，不是机器人端到端工具执行。
6. 受限compute真实CPU执行：数值运算通过；open、np.load、动态import、
   import语句和dunder属性5项负测均被拒绝。不是完整安全证明。
7. 三路H265/MP4均完整解码通过；每路2.644秒，对应2.640秒动作仿真时间。
   106个采集时刻，边界同PTS去重后每路98帧；原图全部保留。
   motion_only只包含机械动作，不覆盖等待或全部观测，不能据此删除任何原始RGB/深度。
8. 已有12个任务Python文件及16个共用源文件/机器人资产哈希与启动记录一致。
   本轮只新增CPU诊断和报告生成脚本，未改正式启动器/执行器/场景/模型网关。
   仿真未加载或调用SAM3/CGN；现有宿主感知服务未停止、未作为工具使用。

二、正式开始前必须补全
'''
    for b in blockers:
        text += f"\n{b['id']} [{b['priority']}] {b['title']}\n现状：{b['finding']}\n补全：{b['completion']}\n证据："+'；'.join(b['evidence'])+'\n'
    text += '\n三、补全顺序与补测要求\n'+'\n'.join(f'{i}. {x}' for i,x in enumerate(tasks,1))
    text += f'''

四、明确没有验证的事项
没有让任务LLM看场景并自主抓取；没有堆叠成绩、抓取成功率或负载稳定结论。
腕相机初始图可见手指和桌面，未验证抓取位置的近场目标与两指接触可见性。
没有用本轮验证替代最终任务挂载/工具白名单下的跨run、只读目录、路径逃逸测试。
没有检验取消、部分失败、队列竞争与等待仿真时间的端到端语义。
原始回执带私有控制索引与在线终止信息；没有将这些回执或宿主真值发送给预检CLI。
result.json中的llm_called=false/model-exclusion.json中的llm_calls=0仅描述仿真验证器；
本轮另外执行的CLI预检调用统计如下，不能将整轮说成零模型调用。

五、调用、异常与数据留存
预检共{u['logical_native_cli_calls']}次原生CLI会话调用、{u['upstream_response_requests']}次上游Responses请求；任务策略调用0次。
实际usage：input {u['totals']['input_tokens']}、output {u['totals']['output_tokens']}、total {u['totals']['total_tokens']} tokens；
cached input {u['totals']['cached_input_tokens']}计入input，reasoning {u['totals']['reasoning_tokens']}计入output，字段完整。
隔离调用{isolation['call_timing']['elapsed_seconds']:.3f}秒；provider四阶段合计{provider['elapsed_seconds']:.3f}秒。
调用无硬超时。完整请求/输出/工具交互/耗时/usage在cli-preflight，provider原审计另保留；复制内容逐文件哈希比对通过。
首次系统Python在隔离通过后因缺NumPy而中断；已用项目环境补跑provider-only通过。
CPU测试脚本首次对outputs的类型判断错误；仅修复测试脚本解析后全部通过。
这两次诊断修正均没有重启仿真或换seed；详细记录diagnostic-attempts.json。
所有持久数据位于STORAGE UUID ZRH_STORAGE_UUID的Test/_linux-data.ext4，本工作区.isaac-test-data为挂载入口。
存储检查通过，无系统盘回退；缓存与临时输出在本run的runtime，IPC在/run/user/UID。
结束时容器可用{closeout['container_free_gib']:.3f}GiB，STORAGE可用{closeout['storage_free_gib']:.3f}GiB；
共享GPU锁已释放、本轮仿真/预检作业为空。正式长任务仍须重新检查容量与全部输出路径。

六、证据入口（均相对此run；仅供宿主审查）
single-seed-readiness.json：机器可读结论、缺口、顺序。
result.json / workspace-summary.json / motion-receipts.json：实际仿真与动作证据。
admission-audit.json：工具配置、默认挂载、compute负测、完整深度及源码检查。
cli-preflight/isolation-qualification.json / provider-qualification.json：真实CLI预检。
cli-preflight/audit-binding.json：本轮CLI审计绑定、复制哈希及实际token。
initial-head.png / initial-left_wrist.png / initial-right_wrist.png：初始三相机。
head-motion-only.mp4 / left_wrist-motion-only.mp4 / right_wrist-motion-only.mp4：三路动作视频。
video-manifest.json：原图到视频PTS映射、编码与有损/覆盖限制。
single-seed-evidence-index.json：本报告及主要证据的SHA256索引，不包含可重建运行缓存。
'''
    (run/'REPORT.txt').write_text(text)
    files = [x for x in run.iterdir() if x.is_file() and x.name != 'single-seed-evidence-index.json']
    for dirname in ('observations','motion-frames','controller','receipts','cli-preflight','private-drive-diagnostics'):
        directory = run/dirname
        if directory.exists():
            files.extend(x for x in directory.rglob('*') if x.is_file() and 'runtime' not in x.relative_to(directory).parts)
    index = dict(host_only=True, not_policy_memory=True, scope='root evidence and named evidence directories; runtime/cache excluded',
        report_scripts={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in (HERE/'admission_audit.py',Path(__file__))},
        files=[dict(path=str(x.relative_to(run)),bytes=x.stat().st_size,sha256=hashlib.sha256(x.read_bytes()).hexdigest())
               for x in sorted(set(files))])
    (run/'single-seed-evidence-index.json').write_text(json.dumps(index,indent=2)+'\n')
    print(json.dumps(dict(report=str(run/'REPORT.txt'),formal_cli_ready=False,passed_components=gates,
                         indexed_evidence_files=len(index['files']),blocker_count=len(blockers)),indent=2))


if __name__ == '__main__':
    main()
