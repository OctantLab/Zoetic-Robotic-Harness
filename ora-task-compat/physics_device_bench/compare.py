"""Compare two bench-results.json (GPU run, CPU run) and write COMPARISON.md next to the CPU run."""
import json, math, sys
from pathlib import Path


def objects(tree):
    out = {}
    def walk(x):
        if isinstance(x, dict):
            if 'label' in x and 'position_m' in x:
                out[x['label']] = x['position_m']
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(tree)
    return out


def f(v, d=1):
    return '—' if v is None else (f'{v:.{d}f}' if isinstance(v, (int, float)) else str(v))


def main(a, b):
    ra, rb = [json.loads((Path(p) / 'bench-results.json').read_text()) for p in (a, b)]
    L = [f"# PhysX 设备速度对比：{ra['task']} layout {ra['layout_id']}", '',
         f"| 指标 | {ra['device']} | {rb['device']} | 比值 {rb['device']}/{ra['device']} |", '|---|---|---|---|']
    def row(name, x, y, d=1):
        ratio = f'{y / x:.2f}' if isinstance(x, (int, float)) and isinstance(y, (int, float)) and x else '—'
        L.append(f'| {name} | {f(x, d)} | {f(y, d)} | {ratio} |')
    row('启动+场景加载 墙钟 s', ra.get('startup', {}).get('wall_s'), rb.get('startup', {}).get('wall_s'))
    for ph in ('A_physics_motion', 'B_render_motion', 'D_idle'):
        pa, pb = ra['phases'].get(ph, {}), rb['phases'].get(ph, {})
        row(f'{ph} 墙钟 s', pa.get('wall_s'), pb.get('wall_s'), 2)
        row(f'{ph} 实时倍率（仿真s/墙钟s）', pa.get('real_time_factor'), pb.get('real_time_factor'), 2)
        row(f'{ph} 纯物理步 平均 ms', pa.get('physics_only_steps', {}).get('mean_ms'), pb.get('physics_only_steps', {}).get('mean_ms'), 2)
        row(f'{ph} 纯物理步 p95 ms', pa.get('physics_only_steps', {}).get('p95_ms'), pb.get('physics_only_steps', {}).get('p95_ms'), 2)
        if pa.get('render_steps') or pb.get('render_steps'):
            row(f'{ph} 渲染步 平均 ms', pa.get('render_steps', {}).get('mean_ms'), pb.get('render_steps', {}).get('mean_ms'), 1)
        row(f'{ph} 进程CPU时间 s', pa.get('cpu_s'), pb.get('cpu_s'), 1)
        row(f'{ph} 进程显存峰值 MiB', pa.get('process_vram_peak_MiB'), pb.get('process_vram_peak_MiB'), 0)
    ca, cb = ra['phases'].get('C_observe', {}), rb['phases'].get('C_observe', {})
    row('observe() 平均 ms', ca.get('mean_ms'), cb.get('mean_ms'), 0)
    row('全程进程显存峰值 MiB', ra.get('vram_overall', {}).get('process_vram_peak_MiB'), rb.get('vram_overall', {}).get('process_vram_peak_MiB'), 0)
    row('进程内存峰值 MiB', ra.get('max_rss_MiB'), rb.get('max_rss_MiB'), 0)
    for ph in ('A_physics_motion',):
        ta, tb = ra['phases'].get(ph, {}).get('tracking_max_abs_err_rad', {}), rb['phases'].get(ph, {}).get('tracking_max_abs_err_rad', {})
        for arm in sorted(set(ta) | set(tb)):
            row(f'{ph} {arm} 臂最大跟踪误差 rad', ta.get(arm), tb.get(arm), 4)
    L += ['', '## 结果一致性（同一指令序列）', '', '| 物体 | 初始位置差 mm | 结束位置差 mm |', '|---|---|---|']
    ia, ib, fa, fb = objects(ra.get('poses_initial')), objects(rb.get('poses_initial')), objects(ra.get('poses_final')), objects(rb.get('poses_final'))
    for k in sorted(set(fa) & set(fb)):
        d0 = 1e3 * math.dist(ia[k][:3], ib[k][:3]) if k in ia and k in ib else None
        L.append(f'| {k} | {f(d0, 2)} | {f(1e3 * math.dist(fa[k][:3], fb[k][:3]), 2)} |')
    ja, jb = ra.get('joint_pos_final', {}), rb.get('joint_pos_final', {})
    for arm in sorted(set(ja) & set(jb)):
        L.append(f'| {arm} 臂关节（最大差 rad） | | {f(max(abs(x - y) for x, y in zip(ja[arm], jb[arm])), 4)} |')
    L += ['', f"运行目录：`{a}`、`{b}`", f"physics dt = {ra.get('physics_dt_s')} s；每个原生 tick {ra.get('physics_steps_per_native_tick')} 个物理步。",
          f"CPU：{ra.get('host', {}).get('cpu_model')}，{ra.get('host', {}).get('cpu_count')} 线程。"]
    for r in (ra, rb):
        if r.get('error'):
            L.append(f"\n**{r['device']} 运行出错**：\n```\n{r['error'][-1500:]}\n```")
    text = '\n'.join(L) + '\n'
    (Path(b) / 'COMPARISON.md').write_text(text); print(text)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
