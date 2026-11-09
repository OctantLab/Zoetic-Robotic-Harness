"""Build a host-only factual report from two completed fresh diagnostics."""
from pathlib import Path
import json,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import require_data_path
full=require_data_path(sys.argv[1]);final=require_data_path(sys.argv[2])
def load(r,n):return json.loads((r/n).read_text())
a=load(full,'evidence-summary.json');b=load(final,'evidence-summary.json');source=load(full,'source-manifest.json')
assert a['completed'] and b['completed']
expanded=load(final,'expanded-reachability.json')['checks'];valid=[v for v in expanded if v['ik_status']=='Success']
storage_status=load(final,'final-storage-status.json')
extra=b['actions'][6:];maximum=max(x['arms'][arm]['pose_error']['translation_m'] for x in a['actions'] for arm in x.get('arms',{}) if x['arms'][arm].get('pose_error'))
robot_hash=next(x['sha256'] for x in load(full,'cpu-asset-audit.json')['files'] if x['path'].endswith('b601-flat-v1.usdc'))
fk_max=max(g['urdf_fk_tcp']['max_position_error_m'] for summary in (a,b) for g in summary['geometry'].values())
extra_text='\n'.join(f"  {list(v['arguments']['targets'])[0]}: {v['status']}; {v['arguments']['targets']}" for v in extra) or '  未执行；检查 belt_approach_refusals 和 expanded-reachability.json。'
report=f'''match_and_pick_from_conveyor / 双臂 B601-RS 工程兼容验收
日期：2026-10-29（Asia/Singapore）
范围：宿主无模型诊断；不是正式抓取评测或官方成功率实验。

结论
原版场景与双臂 B601-RS 已实际加载、reset、运动、输送和拍摄。CPU 张量管线为必要配置。
基础机械/传感器/时间接口通过。任务工作区只部分通过；不能据此宣称全工作区、全路径或抓取任务通过。
正式 CLI 抓取尚未准备就绪：实际接触分离证据无效/缺失、连续场景避碰未认证、安装/TCP/指腹独立标定未完成，且必须重做真实 CLI 工具和 OS 隔离预检。
实验 LLM 调用 0；SAM3/Contact-GraspNet/其他视觉抓取网络调用 0；未加载这些网络，未启动或停止既有模型服务。

本轮实际运行与失败保留
完整输送：{full}
最终工作区/空载接近：{final}
早期 CUDA 管线运行 compat-20261029T143511-036aa47c：首帧和初始化通过，但展示物在带面下方不可见；诊断 JSON 遇 PhysX -inf 哨兵值退出，未执行动作。其数据保留。
工作区补测 compat-20261029T145832-0006f78d：完成72姿态采样，6个端点可达；没有1.08m高处可达端点，所以该轮未执行带面上方接近。
一次新启动因可用空间低于12GiB门槛被拒绝，未初始化仿真；后清理本对话已结束运行的可重建缓存后重开新run。

兼容 / 不兼容 / 待验证表
兼容：原版 layout0 / eval_seed0，7个实例全部注册；展示/匹配为 game_machine/00000，干扰物 phone/00000、garage/00016、puppet/00000，传送带 conveyor/00000，相机支架保留。165个原版布局文件均非LFS指针；只动态测试本布局。
兼容：原位双臂基座[-0.3,-0.45,0.765]与[0.3,-0.45,0.765]，六轴+两指关节名称与限位读回，固定基座，重力保持开启；逐轴36/36/36/14/14/14Nm，夹爪驱动30N，不把驱动上限当实测指腹力。
兼容：初始/动作后/结束的20个物理连杆与Fabric一致；可见RTX机器人连杆检查通过，完整输送末帧RTX覆盖10/20，最终接近末帧20/20通过。不能据采样点声称连续每帧全部可见。TCP的URDF FK最大差约{fk_max*1000:.3f}mm；手指独立URDF FK最大位置差小于0.001mm。不是独立物理标定。
兼容：3路原版640x480 RGB PNG、float32米制深度和每帧内/外参；完整输送所有采样三路有效深度均为100%。标定源是模拟器当前渲染产品和机器人安装，不是实物标定板。
兼容：2秒墙钟等待+8次纯render，物理步844未变、7对象位姿读回未变；实际动作/显式步进才推进输送。待机不会悄悄推进传送带。
兼容：6次基础无模型动作均reached，两臂各上移20mm、空爪闭合和打开。上移结束最大位置残差{maximum*1000:.3f}mm，采用当前B601的10mm/0.1rad到位契约，不能宣称达到3mm定位。
兼容：24秒显式输送，target1平均X速度{a['belt']['target1']['supported_interval_velocity_x_mps_mean']:.9f}m/s，沿世界+X；数值高度稳定。target0在下游端滞留，不能将其24秒均速当带速。其余干扰物约0.1m/s。
兼容：24秒空载重力保持，臂关节最大漂移约4.50e-7rad，TCP读回未变化；不外推为负载保持能力。
部分兼容：固定竖直朝向的10个点全部不可达；72组扩展姿态中{len(valid)}个端点IK可达，不能当任务成功率。两臂各包含0.98m、45度倾角/90度方位，以及0.88m的45/70度倾角/90度方位；不把此宿主诊断动作作为CLI提示或成功模板。
最终空载带面上方动作：
{extra_text}
回执边界：两次空载接近回执位置残差约7.99/7.91mm，落在当前10mm阈值内。随后2秒显式步进中，右TCP仍移动约9.115mm，最终到目标约1.4mm；这是继续收敛，不能把reached解释成已经低速稳定或完全静止。左TCP在右臂动作期间已继续收敛。不得用高位24秒保持结果覆盖这个工作姿态的收敛段。
部分兼容：head可见首次展示物及后续匹配物；默认腕部姿态中匹配物参考点0帧进入腕部视锥。有效深度不保证目标可见，需主动改变观察姿态；camera-coverage.json只投影参考原点，不证明无遮挡。
最终接近姿态的对应带面参考点投影约左腕(319.8,326.6)、右腕(319.8,309.0)，均在640x480视锥内；该轮未等匹配物到达该点，目标身份与遮挡仍未验证。详见approach-camera-reference-projections.json。
兼容：原版evaluator注册700个native actions限制，原is_lift(target1,0.1)谓词保留，实际静止/空载状态reward=0。未抓取，未将诊断进程完成算任务成功。
不兼容：普通桌面任务的cuda:0张量管线不适用于此传送带。已按ORA既有physics_device_for选择cpu管线；RTX、CuRobo与原版PhysX override仍可用GPU，不声称纯CPU动力学。
待验证：机器人/物体接触视图建立但返回0个有效接触点；不能证明无碰撞、无初始穿透或无悬空。物体稳定随带输送只证明宏观支撑行为，不能替代cooked collider/负分离证据。
待验证：完整场景与双臂连续扫掠、带侧轨/桌面/手指碰撞全覆盖、夹持负载、真实抓起/随动/保持、放下。现有CuRobo只初始化数值IK，未初始化完整轨迹优化；端点和离散机器人筛查不是全场景路径认证。
待验证：正式模型原生工具能力、私有标记/宿主proc/网络OS隔离，历史预检不覆盖本次入口与代码。

版本与资产
ORA HEAD 4d7a26f7c52a18a9f1af292e967aa8b7a526ac61（本次只读）
RoboDojo {source['source_revisions']['robodojo']}
Assets {source['source_revisions']['assets']}
IsaacLab {source['source_revisions']['isaaclab']}
CuRobo {source['source_revisions']['curobo']}
xpolicylab {source['source_revisions']['xpolicylab']}
Isaac Sim {source['installed_packages']['isaacsim']}；torch {source['installed_packages']['torch']}；CUDA可见设备0 / RTX5090。
B601修复资产b601-flat-v1.usdc SHA256 {robot_hash}
厂家URDF与STL、CuRobo配置、相机/执行器/驱动模块及实际执行脚本哈希见cpu-asset-audit.json、executed-source.json、source-manifest.json。原资产与共用源码未修改。

实际改动
全部任务专用源码在work/ora-task-compat/match_and_pick_from_conveyor/。
launch.py：存储/空间校验、tmpfs检查、全生命周期flock、原生兼容库预检、进程分类、源码冻结副本、GPU前后审计。
diagnose.py：调用现有B601Session，任务选择与原版cpu管线；只读复用修复资产；无模型导入守卫；接触报告仪表；JSON原子rename和非有限默认值显式字符串；宿主诊断。
summarize.py、render_media.py、render_conveyor_video.py、depth_level1.py、make_report.py：仅离线归纳/媒体/无损深度副本，不反馈未来模型。

验证命令
source claude-work/runtime/no-wrapper-environment.sh
"$ROBODOJO_PYTHON" -B work/ora-task-compat/match_and_pick_from_conveyor/launch.py
"$ROBODOJO_PYTHON" -B work/ora-task-compat/match_and_pick_from_conveyor/launch.py --reach-sweep
每次命令分配全新run，任何存储校验失败直接拒绝启动，无系统盘回退。
原版CPU管线11项pytest通过，完整命令见完整输送run/cpu-lane-tests.json。
两次最终完成run的真实配置、stdout、动作回执、物理采样、相机门控和退出状态全部留存；JSON/状态原子rename。

媒体与持久化
完整输送run/qualification-media：head/left_wrist/right_wrist-motion-h265.mp4各2.400秒，1280x960，源640x480；simulation_seconds 1x motion_only；项目/仿真时间底栏，完整解码通过。
head-conveyor-sampled-h265.mp4：24.000秒，1Hz源采样后帧保持，simulation_seconds 1x，不冒充连续高帧率或原图全覆盖。
最后空载接近视频与截图见最终run/qualification-media及screenshots。
视频是有损派生媒体，全部RGB原件和数值深度保留；额外DEFLATE-1 NPZ副本的NPY成员字节一致，NaN/Inf/精度/分辨率未改。
全部数据/缓存后端为Test/_linux-data.ext4，UUID ZRH_STORAGE_UUID，经工作区.isaac-test-data访问；不写系统盘实验数据。
本对话已退出运行可重建runtime/cache清理清单在项目数据目录cache-cleanup-20261029.json；原始证据未删。
最终记录可用空间{storage_status['free_bytes']/2**30:.2f}GiB，低于此入口12GiB新场景启动门槛。新启动应继续拒绝，待有足够空间并重新核验后才可启动；不静默降低门槛或回退系统盘。
最后一次物理实测代码在diagnose-snapshot.py冻结。当前源码后续仅将NPZ写出直接改为DEFLATE-1，物理/动作代码不变；已完成原件及逐成员字节相同的level1副本保留。

后续使用边界
此目录与报告包含宿主真值、旧run工程诊断和原版谓词，只供操作者。不得整体提供给后续CLI、生成程序或模型记忆；新正式实验必须使用新run、独立信息白名单和真实隔离预检。
'''
p=final/'COMPATIBILITY_REPORT.txt';t=p.with_suffix('.txt.tmp');t.write_text(report);t.replace(p)
status={'scene_and_basic_interfaces_prepared':True,'official_grasp_benchmark_ready':False,'llm_called':False,'this_run_task_models_loaded':False,'existing_resident_model_services_unchanged':True,'expanded_ik_successes':len(valid),'expanded_ik_total':len(expanded),'empty_belt_approach_results':[{'status':r['status'],'arguments':r['arguments']} for r in extra],'contact_separation_qualified':False,'reached_implies_stationary':False,'new_scene_storage_ready':storage_status['meets_new_scene_threshold'],'storage_free_bytes':storage_status['free_bytes'],'report':str(p),'full_conveyor_run':str(full),'final_workspace_run':str(final)}
p=final/'readiness.json';t=p.with_suffix('.json.tmp');t.write_text(json.dumps(status,indent=2));t.replace(p)
print(str(final/'COMPATIBILITY_REPORT.txt'));print(json.dumps(status,indent=2))
