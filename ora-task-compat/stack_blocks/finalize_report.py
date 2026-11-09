"""CPU-only closeout; preserves original run results and indexes their evidence."""
from pathlib import Path
import ast
from collections import Counter
import datetime
import hashlib
import json
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'work'))
from isaac_storage import require_data_path, mount_info, TEST


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = require_data_path(sys.argv[1])
    base = out.parent
    runs = [out, base/'compat-cf0771d0', base/'compat-19efcb63', base/'compat-5c81b559']
    audit = read(out/'cpu-source-audit.json')
    source = read(out/'source-manifest.json')
    initial, reset = (read(out/f'{name}-snapshot.json') for name in ('initial', 'reset2'))
    common = [{'path': path, 'before_sha256': digest, 'after_sha256': sha(Path(path))}
              for path, digest in audit['loaded_adapter_files'].items()]
    assert all(row['before_sha256'] == row['after_sha256'] for row in common)
    syntax = []
    for path in sorted(HERE.glob('*.py')):
        ast.parse(path.read_text(), filename=str(path))
        syntax.append({'path': str(path), 'sha256': sha(path)})
    receipts = read(out/'motion-receipts.json')
    statuses = [row['result']['receipt']['execution_status'] for row in receipts]
    assert len(statuses) == 8 and all(status == 'reached' for status in statuses)
    assert initial['blocks'] == reset['blocks']
    assert all(row['passed'] for row in reset['all_link_fabric_vs_physx'])
    collision = read(out/'collision-instance-proxy-audit.json')
    fingers = [row for row in collision['colliders']
               if '/gripper_left/' in row['path'] or '/gripper_right/' in row['path']]
    assert len(fingers) == 4 and all(row['enabled'] and row['approximation'] == 'convexDecomposition' for row in fingers)
    controls = read(base/'compat-385c08b1/planning-qualification.json')
    assert controls['passed']
    evidence = []
    run_audits = []
    required = ['config.json', 'launch-status.json', 'result.json', 'workspace-summary.json',
                'source-manifest.json', 'model-exclusion.json', 'initial-snapshot.json',
                'private-workspace-ik.json', 'planning-table-readback.json', 'drive-readback.json',
                'initial-head.png', 'initial-left_wrist.png', 'initial-right_wrist.png',
                'cpu-source-audit.json', 'task-source-hashes-at-worker-start.json']
    for run in runs:
        launch = read(run/'launch-status.json')
        assert launch['state'] == 'exited' and launch['returncode'] == 0
        assert read(run/'result.json')['completed']
        run_audits.append({'run': str(run), 'worker_hashes': read(run/'task-source-hashes-at-worker-start.json')})
        for path in [run/name for name in required]:
            assert path.is_file(), path
            evidence.append({'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)})
    for name in ['video-manifest.json', 'head-motion-only.mp4', 'left_wrist-motion-only.mp4',
                 'right_wrist-motion-only.mp4', 'reset2-snapshot.json', 'motion-receipts.json',
                 'collision-instance-proxy-audit.json', 'compatibility-report.json']:
        path = out/name
        evidence.append({'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)})
    gpu = subprocess.check_output(['nvidia-smi'], text=True, timeout=30)
    (out/'gpu-closeout.txt').write_text(gpu)
    active = subprocess.check_output(['ps', '-eo', 'pid,ppid,comm,args'], text=True)
    own = [line for line in active.splitlines() if str(HERE/'launch.py') in line or str(HERE/'validate.py') in line
           or str(HERE/'planning_probe.py') in line]
    own = [line for line in own if 'bash -c' not in line and 'python3 -B -' not in line]
    locks = subprocess.check_output(['lslocks', '-J', '-o', 'PID,COMMAND,PATH'], text=True)
    locks = [row for row in json.loads(locks).get('locks', [])
             if row.get('path') == '/run/user/UID/ora-b601-four-task-compat-gpu.lock']
    final = {'host_only': True, 'not_policy_memory': True,
             'generated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
             'storage': {'mount': mount_info(out), 'STORAGE': mount_info(TEST),
                         'container_free_GiB': shutil.disk_usage(out).free/2**30,
                         'STORAGE_free_GiB': shutil.disk_usage(TEST).free/2**30},
             'shared_source_hashes_unchanged': common, 'final_task_source_AST_and_hashes': syntax,
             'validated_worker_source_hashes': run_audits,
             'eight_action_statuses': statuses, 'second_reset_block_rows_identical': True,
             'reset_all_link_checks_passed': True, 'exported_stage_colliders': len(collision['colliders']),
             'finger_colliders': fingers, 'authored_physics_materials': collision['materials'],
             'active_task_worker_processes': own, 'GPU_lock_snapshot': locks,
             'planning_control_run': str(base/'compat-385c08b1'), 'evidence': evidence,
             'hash_scope': 'listed evidence files and common sources only; not a bytewise migration verification'}
    (out/'final-evidence-index.json').write_text(json.dumps(final, indent=2, ensure_ascii=False)+'\n')
    groups = Counter(tuple(row['objects'][0]['size_m']) for row in audit['layouts'])
    versions = '\n'.join(f'  {key}: {value}' for key, value in source['source_revisions'].items())
    packages = '\n'.join(f'  {key}: {value}' for key, value in source['installed_packages'].items())
    report = f'''stack_blocks / 双臂 B601-RS 兼容性报告
生成时间 UTC：{final['generated_utc']}
宿主私有工程证据；不得作为受限模型记忆或输入。

结论
原版纹理积木场景已接入双臂 B601-RS。原版三块积木、桌面、对象物理设置、
550 native action 上限及原版“堆叠且双臂回家”判定函数保留。
本次完成无模型场景、物理、相机、规划必要条件及空载执行诊断。
没有执行抓取/搬运/堆叠，没有得到任务成功率；正式 CLI 资格仍为 false。
本报告只属于 stack_blocks，不包含 stack_blocks_by_language 的资格结论。

兼容性结果与证据
项目                              实测结果                         主要证据
场景/尺寸分组                     CPU审计165布局                    cpu-source-audit.json
                                  30/35/40mm分别{groups[(.03,.03,.03)]}/{groups[(.035,.035,.035)]}/{groups[(.04,.04,.04)]}布局
GPU实例                           eval_seed0的layout0/2/8           四个最终run的config/result
原版判定                          注册并实际调用，初始stacked=0      start.json、evaluator-before.json
双臂驱动/重力/质量惯量             读回通过，见以下详细值             drive-readback.json
静态保持                          1仿真秒250物理步，TCP漂移0         gravity-hold.json
积木桌面接触                      三尺寸各750接触对事件             private-block-contact-samples.json
                                  最低分离约0至-3.73e-8m
规划桌面顶面                      双臂均0.765m，与物理值一致         planning-table-readback.json
固定底座支撑例外                  独立正/负对照通过                 compat-385c08b1/planning-qualification.json
必要工作区                        三布局均有臂覆盖三物体接触/悬停     各最终workspace-summary.json
                                  及一处三层空堆叠区域
三路RGB-D                         640x480，float32米制深度           initial/reset2-snapshot.json
                                  三路有效深度比例1.0
渲染/物理对齐                     20连杆读回+可见10连杆RTX门控通过   initial-snapshot.json
空载执行                          8条动作receipt均reached           motion-receipts.json
重复reset                         同布局第二次reset通过              result.json、reset2-snapshot.json
H265视频                          三路完整解码，2.644s                video-manifest.json
模型排除                          本运行零SAM3/CGN/实验LLM调用        model-exclusion.json
正式抓取和堆叠                    未执行                            不给通过结论
正式原生工具/私有标记隔离预检       未执行                            正式CLI仍未就绪

原版布局说明
GPU测试只覆盖eval_seed0三种尺寸代表布局，不能外推全部165布局通过。
三块同尺寸积木由原层级size group选择，保留原纹理/资产。35mm实例为9/18/15，
30mm实例为11/8/17，40mm实例为16/19/13。未移动原桌面或积木来扩大可达范围。
Table中心z=0.74m，厚0.05m，顶面0.765m。原对象质量0.25kg/块。
原metadata friction字段与实际生成USD材质不是同一来源；本次不覆写二者。
导出现场USD中积木静/动摩擦约0.6/1.5，桌面约0.8/0.8，保留原值。

已修复内容
1. 复用共用b601-flat-v1.usdc，不修改共用源码或资产。
   机器人SHA256：a8f845c3abc2b1b4704371bed3b4a7d3286156bb9728d45ca5cee94d494a3e45
   16个共用文件在诊断前后哈希一致，详final-evidence-index.json。
2. 原RigidObject局部位姿接口会崩溃；改用实时SDK世界位姿减去经检查的静态env原点。
3. reset使用独立证据目录、唯一CameraView名称，卸载旧bbox annotator，重新建立
   wrist挂载与渲染对齐门控。只重试真实空缓冲，不伪造图像、不推进物理。
4. 原规划桌面低25mm。修正代理顶面后，固定base_link球包络在安装面下延伸12.0867mm，
   会导致启动IK全部失败。采用固定底座/安装桌面显式允许接触：仅table-only世界代价
   临时屏蔽105个固定底座球；原631球在自碰撞和双臂筛查仍完整保留。
   移动连杆和手指仍检查桌面；额外障碍物、非水平面或顶面不在基座z=0时拒绝该例外。
   对照：未过滤home cost=0.012086682；支撑例外后=0；合成手指穿桌cost=0.03；
   恢复后=0；合成自碰撞cost=0.00125249；原state/tensor未改，额外障碍拒绝。
   IK home成功15个seed，+20mm成功13个seed；这些是数值对照，不是物理接触实验。
5. 所有入口/子进程/编码器缓存使用Test-backed路径，包括graphics-readback。

驱动/物理读回
左右臂均8个DOF（6臂轴+2指），10个刚体；全部刚体gravity disabled=false。
joint1-3 effort limit=36Nm，joint4-6=14Nm，手指驱动cap=30N。
joint2/3 stiffness/damping=4800/120，其余臂轴1200/60，手指2300/100。
刚体质量0.0752至1.552kg；惯量特征值为正，最小约9.31e-6kg·m²。
Physics dt=0.004s；native control period=0.04s；solver32/4；固定基座。
导出USD遍历instance proxies得到88个collider，4个手指convexDecomposition且enabled；
积木为boundingCube。该检查不宣称已验证PhysX实际cooked hull质量。
8条空载动作：左右臂分别请求+25mm、空爪闭合、张开、返回。
实际抬升20.918/20.931mm，返回误差0.898/0.689mm，符合当前10mm位置阈值。
闭爪归一化约0.01943、张开约0.97117；不以这些状态证明抓住物体。
初始/第二reset所有20连杆Fabric-vs-PhysX通过，最大位置误差约1.25e-16m、
最大旋转误差约1.93e-7rad；reset三块积木位置行完全一致。
静态接触/有限采样不能证明高速穿透不存在；未接触对象对和离镜头几何未获认证。

最终运行与工作区结论的来源
compat-74228d05：35mm完整诊断；启动/相机/保持/8动作/reset均通过，exit0。
  该次旧的“固定中高、直接从home”工作区探针有失败，原result保留false，未覆写。
compat-cf0771d0：35mm补充quick；可用接触高度和倾角、虚拟hover staging后覆盖通过，exit0。
compat-19efcb63：30mm quick，同样诊断覆盖通过，exit0。
compat-5c81b559：40mm quick，可用接触高度/倾角下直接路径覆盖通过，exit0。
每个quick有24个arm/site/height探针（归并12行）；“至少一只臂”可达，不是双臂均可达。
接触点在积木有效高度内搜索，允许0/±20/±35度倾角；35/30mm有先hover后接近的
只读虚拟关节起点。未让机器人执行这些抓取路线，不给完整场景或载荷路径认证。
旧实验包括native -11启动退出、FileExists/空相机缓冲/失效render product等失败，
保留在各run日志中。compat-2121a390是旧代理下reset修复验证；77dfd968是只修桌面
而不加支撑例外的失败负例；385c08b1是独立碰撞数值对照。都不冒充正式任务成绩。

源码与依赖版本
  ORA: {audit['revisions']['ORA']}
{versions}
{packages}
  Python runtime: 3.11.15
  GPU: RTX5090 32GB; NVIDIA driver610.57.04
本次sim进程观测6717MiB。SAM3/CGN服务PID761018/761019启动前已存在，分别占
6776/5486MiB，未由本次加载、调用、停止或重启。gpu-before/during/after均保留。
audit hook拒绝相关模型导入/检查点和8114/8115连接；不能替代未来CLI的OS隔离证明。

实际执行入口及参数
工作目录：{ROOT}
  python3 -B work/ora-task-compat/stack_blocks/launch.py --support-base-contact
  python3 -B work/ora-task-compat/stack_blocks/launch.py --support-base-contact --quick
  python3 -B work/ora-task-compat/stack_blocks/launch.py --layout-id 2 --support-base-contact --quick
  python3 -B work/ora-task-compat/stack_blocks/launch.py --layout-id 8 --support-base-contact --quick
  python3 -B work/ora-task-compat/stack_blocks/launch.py --support-base-contact --planning-only
  python3 -B work/ora-task-compat/stack_blocks/render_motion.py {out}
各run config.json/launch-status.json和worker.log记录配置与退出结果；日志不等于shell全历史。
默认入口已提升为同一corrected/support配置；显式--correct-table-proxy用于高度单独诊断，
--legacy-table-proxy用于旧代理对照。最终worker源码快照与当前源码哈希分别保存，
不能将入口默认值及报告脚本后续修改当成新一轮GPU验证。
所有实际GPU工作都在/run/user/UID/ora-b601-four-task-compat-gpu.lock全生命周期内串行。

交付证据
总览JSON：{out/'compatibility-report.json'}
证据索引及共用源码校验：{out/'final-evidence-index.json'}
每个最终run的source-manifest/config/result/initial-snapshot/private-workspace-ik为原始证据。
截图依次为initial-head.png、initial-left_wrist.png、initial-right_wrist.png。
home腕部画面以自身手指/桌面为主，不能据此称目标近场遮挡已验证。
视频依次为head-motion-only.mp4、left_wrist-motion-only.mp4、right_wrist-motion-only.mp4。
相机原生640x480；视频添加56像素时间栏为640x536。H265有损；仿真1倍速，
动作总时长2.640s、文件2.644s（1物理步差），省略模型/诊断等待。
141组原始截图保留，133组编码PTS映射在video-manifest.json；不构成全RGB归档。
float32米制深度NPY与相机内外参、原RGB均保留，不因视频存在而删除。

存储与清理
外盘UUID ZRH_STORAGE_UUID保持rw，真实数据后端为{TEST/'_linux-data.ext4'}。
访问入口{ROOT/'.isaac-test-data'}仅为挂载点，不在系统盘存储这些实验实际数据。
最终核对容器空闲{final['storage']['container_free_GiB']:.3f}GiB，外盘空闲{final['storage']['STORAGE_free_GiB']:.3f}GiB。
已授权清理的10个结束运行缓存计划/完成记录在cache-cleanup-421b1f37。
原计划8.615GiB，其中本脚本处理目标5.4185GiB，约3.1965GiB已被并行授权清理移除；
不声称按字节归因实际释放量。只清可重建缓存，保留全部原始图像、深度、日志、视频、
生成USD和证据。未做原始实验迁移或删除；没有静默fallback或扩容。
最终GPU/进程与锁快照见gpu-closeout.txt和final-evidence-index.json。

仍未验证 / 后续正式实验准入
1. 正式CLI真实原生工具及私有marker OS隔离预检，必须针对最终代码/二进制重做。
2. 原生640x480本次兼容诊断没有验证项目正式1280x960/JPEG75/无损NPZ输出契约。
3. 未执行物理抓取、离台/随爪/稳定证明、承载转移、释放退开后稳定或三层堆叠。
4. SDK IK+关节插补使用冻结张开手指包络；没有完整场景、动态指形或载荷碰撞模型。
5. 未覆盖全部165布局、长期循环reset、极端姿态、任务近场腕相机遮挡和高速接触。
6. 所有私有场景/位姿/布局/可达性点/诊断轨迹/历史证据只供宿主检查；不得挂载或
   回灌给后续受限模型。将来每次正式实验必须新run_id并通过独立权限与数据审计。
'''
    (out/'REPORT.txt').write_text(report)
    print(json.dumps({'report': str(out/'REPORT.txt'), 'common_files_unchanged': len(common),
                      'eight_actions': statuses, 'active_task_workers': own, 'GPU_lock': locks,
                      'free_GiB': final['storage']['container_free_GiB']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
