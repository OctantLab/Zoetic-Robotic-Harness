"""Finalize a stopped trial's local evidence report; never feeds its data to a model."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit import AuditLog
from native_codex import token_usage_summary


def summarize(root, termination, controller_returncode, sensor_shell_returncode):
    root = Path(root)
    controller = root / 'controller'
    read = lambda p: json.loads(p.read_text())
    trace = read(controller / 'episode_trace.json')
    checklist = read(controller / 'checklist_report.json')
    requests, chains = [], []
    for path in sorted((controller / 'native-audit').glob('*/token_usage.json')):
        requests.extend(dict(item, audit_session=path.parent.name)
                        for item in read(path)['requests'])
        chains.append({'session': path.parent.name, **AuditLog(path.parent).verify()})
    usage = token_usage_summary(requests)
    videos = {path.name: read(path)
              for path in (root / 'simulator/videos').glob('*continuous*.manifest.json')}
    report = {
        'model': 'gpt-6-astra', 'reasoning_effort': 'high',
        'termination': termination, 'controller_returncode': controller_returncode,
        'sensor_shell_returncode': sensor_shell_returncode,
        'sensor_exit': read(root / 'simulator/process_exit.json'),
        'run_status': read(controller / 'run_status.json'),
        'task_complete': checklist['task_complete'], 'completed_decisions': len(trace),
        'decision_phases': dict(Counter(x['decision'].get('phase', x['decision'].get('kind')) for x in trace)),
        'feedback_statuses': dict(Counter(x['feedback']['status'] for x in trace)),
        'tokens': usage, 'audit': AuditLog(controller / 'audit').verify(),
        'native_audit': chains, 'checklist': checklist, 'videos': videos,
        'assessment_basis': 'sensor-linked LLM judgments; not independent simulator ground truth',
    }
    if (root / 'camera_validation.json').is_file():
        report['camera_validation'] = read(root / 'camera_validation.json')
    for name, value in [('token_usage.json', usage), ('trial_report.json', report)]:
        (root / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    completed = '通过视觉证据清单' if report['task_complete'] else '未通过完整抓取、摇晃、放置、归位验收'
    text = (
        '顶部＋腕部 RGB-D 指定瓶子试跑\n\n'
        f'模型：gpt-6-astra；reasoning effort：high。\n结果：{completed}。\n'
        f'结束原因：{termination}\n已完成决策：{len(trace)}\n'
        f'阶段统计：{json.dumps(report["decision_phases"], ensure_ascii=False)}\n'
        f'执行反馈：{json.dumps(report["feedback_statuses"], ensure_ascii=False)}\n'
        f'控制器退出码：{controller_returncode}；传感器外层退出码：{sensor_shell_returncode}。\n'
        f'传感器实际退出：{json.dumps(report["sensor_exit"], ensure_ascii=False)}\n\n'
        '图像权限仅 fixed 顶部 RGB-D 与 wrist 腕部 RGB-D；机器人自身反馈与厂家运动学可用。\n'
        '目标 A 为顶部画面上方平台左瓶，目标 B 为下方平台上半部空区。\n'
        '不提供 USD、物体真值坐标或场景相机外参。放稳须松爪、退开后两帧顶部证据。\n\n'
        f'已知服务端 token 用量：{json.dumps(usage["known_totals"], ensure_ascii=False)}\n'
        f'各字段完整性：{json.dumps(usage["complete_by_field"], ensure_ascii=False)}\n'
        '缺失用量不是零；不完整时已知总量不是完整计费总量。缓存输入已含于输入，推理已含于输出。\n\n'
        '控制器与全部原生请求的审计链及内容哈希校验通过。\n'
        '连续 HEVC 为 5 fps 回放副本；真实时间以逐帧索引为准，米制深度另存，不包含在 RGB 视频内。\n'
        f'录像状态：{json.dumps({k: v["status"] for k, v in videos.items()}, ensure_ascii=False)}\n'
        '详细结果见 trial_report.json，逐请求用量见 token_usage.json。\n'
    )
    (root / 'report.txt').write_text(text)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--termination', required=True)
    parser.add_argument('--controller-returncode', type=int, required=True)
    parser.add_argument('--sensor-shell-returncode', type=int, required=True)
    args = parser.parse_args()
    result = summarize(args.out, args.termination, args.controller_returncode, args.sensor_shell_returncode)
    print(json.dumps({k: result[k] for k in ['task_complete', 'completed_decisions', 'decision_phases']}, ensure_ascii=False))
    print(json.dumps(result['tokens']['known_totals'], ensure_ascii=False))
