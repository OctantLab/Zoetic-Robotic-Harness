"""M14 report & interactive replay generator reading directly from RunDB."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from zoetic.storage import RunDB, write_atomic

INFO_MODE_LABELS = {
    "sensor_only": "仅传感器模式",
    "spatial_open": "空间坐标开放模式",
    "full_feasibility": "全信息可行性测试",
}


def _fmt_bool(val: bool | None) -> str:
    if val is True:
        return "通过 (True)"
    if val is False:
        return "不通过 (False)"
    return "未知 (None)"


def _fmt_num(val: float | int | None, suffix: str = "") -> str:
    if val is None:
        return "未知"
    return f"{val}{suffix}"


def _fmt_list(items: list[Any] | None) -> str:
    if not items:
        return "无"
    return "; ".join(str(x) for x in items)


def _load_db_snapshot(db: RunDB) -> dict[str, Any]:
    meta = db.all_meta()
    rounds = db.conn.execute(
        """SELECT round_idx, started_unix_s, finished_unix_s, model_own_s, reply_wait_s,
                  obs_id, report_json, tool_calls_json, tool_results_json
           FROM rounds ORDER BY round_idx ASC"""
    ).fetchall()
    actions = db.conn.execute(
        """SELECT seq, round_idx, action_id, tool, arm, stop_reason, ticks_executed, sim_seconds, receipt_json
           FROM actions ORDER BY seq ASC"""
    ).fetchall()
    experiences = db.conn.execute(
        "SELECT round_idx, record_json FROM experience_records ORDER BY round_idx ASC"
    ).fetchall()
    return {
        "meta": meta,
        "tokens": db.token_summary(),
        "request_context": db.request_context(),
        "rounds": [
            {
                "round_idx": r[0],
                "started_unix_s": r[1],
                "finished_unix_s": r[2],
                "model_own_s": r[3],
                "reply_wait_s": r[4],
                "obs_id": r[5],
                "report": json.loads(r[6]),
                "tool_calls": json.loads(r[7]),
                "tool_results": json.loads(r[8]),
            }
            for r in rounds
        ],
        "actions": [
            {
                "seq": a[0],
                "round_idx": a[1],
                "action_id": a[2],
                "tool": a[3],
                "arm": a[4],
                "stop_reason": a[5],
                "ticks_executed": a[6],
                "sim_seconds": a[7],
                "receipt": json.loads(a[8]),
            }
            for a in actions
        ],
        "experiences": {e[0]: json.loads(e[1]) for e in experiences},
    }


def _find_videos(run_dir: Path) -> list[str]:
    vdir = run_dir / "videos"
    if not vdir.is_dir():
        return []
    return [f"videos/{p.name}" for p in sorted(vdir.glob("*.mp4"))]


def _find_obs_preview(run_dir: Path, obs_id: str | None) -> str | None:
    if not obs_id:
        return None
    obs_dir = run_dir / "public/observations"
    if not obs_dir.is_dir():
        return None
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        cand = obs_dir / f"{obs_id}{ext}"
        if cand.is_file():
            return f"public/observations/{cand.name}"
        cand_top = obs_dir / obs_id / f"top_rgb{ext}"
        if cand_top.is_file():
            return f"public/observations/{obs_id}/top_rgb{ext}"
    return None


def _render_four_way_markdown(ev: dict[str, Any]) -> list[str]:
    ticks_limit = ev.get("original_ticks_limit")
    ticks_str = f"{ev.get('original_ticks_used', '未知')} / {ticks_limit if ticks_limit is not None else '无限制'}"
    lines = [
        "## 四维离线评估总表（AI／自动程序参考判定，非真实人类评分）",
        "",
        "> 说明：下表各项分数与判定均为 AI／自动程序参考判定（非真实人类根据录像判定的分数），最终评估以人类审看录像为准。",
        "",
        "| 评估维度 | 关键判定（程序／AI 参考） | 数值指标 | 未满足项 / 物理发现明细 |",
        "|---|---|---|---|",
        (
            f"| ① 原版评分与时限（程序参考分数） | score={_fmt_num(ev.get('original_score'))}, "
            f"reward={_fmt_num(ev.get('original_reward'))}, "
            f"原版时限内完成={_fmt_bool(ev.get('met_within_original_tick_limit'))} "
            f"| 步数 {ticks_str} | {_fmt_list(ev.get('unmet_original_conditions'))} |"
        ),
        (
            f"| ② 去回原位读法 | {_fmt_bool(ev.get('without_arms_home_passed'))} "
            f"| 仅回原位卡住={_fmt_bool(ev.get('arms_home_was_only_blocker'))} "
            f"| {_fmt_list(ev.get('without_arms_home_unmet'))} |"
        ),
        (
            f"| ③ 物理穿透毫米数与承托比例 | **{_fmt_bool(ev.get('physical_verification_passed'))}** "
            f"| 最大网格穿透={_fmt_num(ev.get('max_mesh_penetration_mm'), ' mm')}, "
            f"张爪承托比例={_fmt_num(ev.get('open_gripper_support_ratio'))} "
            f"| {_fmt_list(ev.get('physical_findings'))} |"
        ),
        (
            f"| ④ 模型自评对照 | 声明完成={_fmt_bool(ev.get('model_declared_finished'))}, "
            f"与物理验证一致={_fmt_bool(ev.get('self_check_matches_physical'))} "
            f"| — | {json.dumps(ev.get('model_final_self_check'), ensure_ascii=False) if ev.get('model_final_self_check') is not None else '无'} |"
        ),
        "",
    ]
    if ev.get("physical_evidence"):
        lines.extend(["", "宿主物理分项读数", "", "```json",
                      json.dumps(ev["physical_evidence"], ensure_ascii=False, indent=2), "```"])
    findings = ev.get("physical_findings") or []
    if ev.get("physical_verification_passed") is False or findings:
        lines.append("### 物理验证异常与穿透/承托明细（强制保留）")
        lines.append("")
        lines.append(f"- **physical_verification_passed**: `{ev.get('physical_verification_passed')}`")
        lines.append(f"- **max_mesh_penetration_mm**: `{ev.get('max_mesh_penetration_mm')}`")
        lines.append(f"- **open_gripper_support_ratio**: `{ev.get('open_gripper_support_ratio')}`")
        for item in findings:
            lines.append(f"- {item}")
        lines.append("")
    return lines


def summarize_arm_activity(actions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute per-arm and simultaneous dual-arm motion/gripper tick telemetry from ActionReceipts."""
    left_motion = 0
    right_motion = 0
    dual_motion = 0
    total_motion = 0
    active_union = 0
    left_grip = 0
    right_grip = 0
    dual_grip = 0
    timeline: list[dict[str, Any]] = []

    for item in actions:
        rcpt = item.get("receipt", item) if isinstance(item, Mapping) else {}
        tool = str(rcpt.get("tool") or "")
        arm = str(rcpt.get("arm") or "")
        ticks = int(rcpt.get("ticks_executed") or 0)
        p0 = int(rcpt.get("physics_step_start") or 0)
        p1 = int(rcpt.get("physics_step_end") or p0)

        per_arm = rcpt.get("per_arm") if isinstance(rcpt.get("per_arm"), Mapping) else None
        per_grip = rcpt.get("per_arm_gripper") if isinstance(rcpt.get("per_arm_gripper"), Mapping) else None

        if per_arm is not None and ticks > 0:
            lt = max(0, int((per_arm.get("left") or {}).get("ticks_executed") or 0))
            rt = max(0, int((per_arm.get("right") or {}).get("ticks_executed") or 0))
            left_motion += lt
            right_motion += rt
            union_t = max(lt, rt)
            if lt > 0 or rt > 0:
                total_motion += ticks
                active_union += min(ticks, union_t)
            if lt > 0 and rt > 0:
                dual_motion += min(lt, rt)

            sub_segs: list[tuple[str, str, int]] = []
            common_t = min(lt, rt)
            if common_t > 0:
                sub_segs.append(("Moving", "Moving", common_t))
            if lt > rt:
                sub_segs.append(("Moving", "Hold/Idle", lt - rt))
            elif rt > lt:
                sub_segs.append(("Hold/Idle", "Moving", rt - lt))
            rem_t = max(0, ticks - min(ticks, union_t))
            if rem_t > 0:
                sub_segs.append(("Settle/Hold", "Settle/Hold", rem_t))
            cur_step = p0
            span_per_tick = (p1 - p0) / ticks if ticks > 0 else 0.0
            tick_acc = 0
            for ls, rs, st_ticks in sub_segs:
                nxt_acc = tick_acc + st_ticks
                seg_p0 = p0 + int(round(tick_acc * span_per_tick))
                seg_p1 = p0 + int(round(nxt_acc * span_per_tick))
                timeline.append({
                    "action_id": str(rcpt.get("action_id") or ""),
                    "tool": tool,
                    "arm": arm,
                    "physics_step_start": seg_p0,
                    "physics_step_end": seg_p1,
                    "ticks": st_ticks,
                    "left_state": ls,
                    "right_state": rs,
                })
                tick_acc = nxt_acc
                cur_step = seg_p1
        elif tool in ("move_line", "move_joints", "rotate_ee", "stream_joint_path") and ticks > 0:
            l_state, r_state = "Hold/Idle", "Hold/Idle"
            total_motion += ticks
            active_union += ticks
            if arm == "left":
                l_state = "Moving"
                left_motion += ticks
            elif arm == "right":
                r_state = "Moving"
                right_motion += ticks
            elif arm == "both":
                l_state = "Moving"
                r_state = "Moving"
                left_motion += ticks
                right_motion += ticks
                dual_motion += ticks
            timeline.append({
                "action_id": str(rcpt.get("action_id") or ""),
                "tool": tool,
                "arm": arm,
                "physics_step_start": p0,
                "physics_step_end": p1,
                "ticks": ticks,
                "left_state": l_state,
                "right_state": r_state,
            })
        elif (per_grip is not None or tool in ("gripper", "drive_gripper")) and ticks > 0:
            l_state, r_state = "Hold/Idle", "Hold/Idle"
            g_arms = set(per_grip.keys()) if per_grip else ({"left", "right"} if arm == "both" else ({arm} if arm in ("left", "right") else set()))
            if "left" in g_arms:
                l_state = "Gripper"
                left_grip += ticks
            if "right" in g_arms:
                r_state = "Gripper"
                right_grip += ticks
            if "left" in g_arms and "right" in g_arms:
                dual_grip += ticks
            timeline.append({
                "action_id": str(rcpt.get("action_id") or ""),
                "tool": tool,
                "arm": arm,
                "physics_step_start": p0,
                "physics_step_end": p1,
                "ticks": ticks,
                "left_state": l_state,
                "right_state": r_state,
            })
        elif ticks > 0:
            timeline.append({
                "action_id": str(rcpt.get("action_id") or ""),
                "tool": tool,
                "arm": arm,
                "physics_step_start": p0,
                "physics_step_end": p1,
                "ticks": ticks,
                "left_state": "Hold/Idle",
                "right_state": "Hold/Idle",
            })

    return {
        "left_motion_ticks": left_motion,
        "right_motion_ticks": right_motion,
        "dual_arm_motion_ticks": dual_motion,
        "total_motion_ticks": total_motion,
        "active_union_motion_ticks": active_union,
        "dual_arm_overlap_ratio": round(dual_motion / total_motion, 4) if total_motion > 0 else 0.0,
        "active_dual_arm_overlap_ratio": round(dual_motion / active_union, 4) if active_union > 0 else 0.0,
        "left_gripper_ticks": left_grip,
        "right_gripper_ticks": right_grip,
        "dual_arm_gripper_ticks": dual_grip,
        "timeline": timeline,
    }


def _render_arm_timeline_svg(activity: Mapping[str, Any]) -> str:
    segs = activity.get("timeline") or []
    if not segs:
        return '<p class="muted">No executed motion or gripper ticks recorded.</p>'
    total_ticks = max(1, sum(int(s.get("ticks") or 0) for s in segs))
    colors = {"Moving": "#3b82f6", "Gripper": "#10b981", "Settle/Hold": "#64748b", "Hold/Idle": "#334155"}
    w, pad_l = 960, 110
    draw_w = w - pad_l - 20
    bars = []
    for row_idx, (arm_label, key) in enumerate((("Left Arm", "left_state"), ("Right Arm", "right_state"))):
        y = 32 + row_idx * 34
        bars.append(f'<text x="10" y="{y + 16}" fill="#e2e8f0" font-size="12" font-family="monospace">{arm_label}</text>')
        x_acc = 0
        for s in segs:
            t = int(s.get("ticks") or 0)
            st = str(s.get(key) or "Hold/Idle")
            rx = pad_l + (x_acc / total_ticks) * draw_w
            rw = max(1.0, (t / total_ticks) * draw_w)
            tip = _esc(f"{s['action_id']} {s['tool']} ({st}, {t} ticks, step {s['physics_step_start']}..{s['physics_step_end']})")
            bars.append(f'<rect x="{rx:.2f}" y="{y}" width="{rw:.2f}" height="22" fill="{colors.get(st, "#334155")}"><title>{tip}</title></rect>')
            x_acc += t
    return (
        f'<svg viewBox="0 0 {w} 112" style="width:100%;max-width:{w}px;background:#020617;border-radius:6px;border:1px solid #334155;">'
        f'<text x="{pad_l}" y="18" fill="#94a3b8" font-size="11" font-family="sans-serif">Dual-Arm Activity Timeline | Moving (blue) | Gripper (green) | Settle/Hold (gray) | Idle (slate) | active_overlap={activity["active_dual_arm_overlap_ratio"]:.4f} total_overlap={activity["dual_arm_overlap_ratio"]:.4f}</text>'
        + "".join(bars)
        + "</svg>"
    )


def _build_report_markdown(run_dir: Path, snap: dict[str, Any]) -> str:
    meta = snap["meta"]
    cfg = meta.get("config") or {}
    ev = meta.get("eval_readout") or {}
    outcome = meta.get("run_outcome") or {}
    tokens = snap["tokens"]
    info_label = INFO_MODE_LABELS.get(cfg.get("info_mode", ""), str(cfg.get("info_mode", "未知")))
    clean_label = "开启 (无操作建议模式)" if cfg.get("clean_mode") else "关闭"

    lines = [
        f"# {meta.get('zrh_version', 'ZRH v2.0.0')} 一次任务运行报告 — {meta.get('run_id', run_dir.name)}",
        "",
    ]
    lines.extend(_render_four_way_markdown(ev))

    lines.extend([
        "## 一次任务运行基础信息",
        "",
        f"- **任务 (task)**: `{cfg.get('task', '未知')}` | **运行模式 (mode)**: `{cfg.get('mode', '未知')}`",
        f"- **机器人**: `{cfg.get('robot', '未知')}` | **信息模式**: `{info_label}` (`{cfg.get('info_mode', '')}`) | **无操作建议模式**: `{clean_label}`",
        f"- **模型**: `{cfg.get('model', '未知')}` (`{cfg.get('policy_kind', '未知')}`) | **seed/layout**: `{cfg.get('eval_seed')}` / `{cfg.get('layout_id')}`",
        f"- **终止原因**: `{outcome.get('stop_reason', '未知')}` | **执行轮数 (一轮分析执行)**: `{outcome.get('rounds_executed', len(snap['rounds']))}`",
        f"- **模型累计净耗时**: `{outcome.get('cumulative_model_own_s', '未知')} s` | **Git Commit**: `{meta.get('git_commit') or '未知'}`",
        "",
        *([f"- M02 模型接入累计等待 {outcome['reply_wait_s']:.3f} 秒，已扣除 {outcome['credited_wait_s']:.3f} 秒。单一请求的 HTTP 耗时保留原始读数。", ""]
          if outcome.get("reply_wait_s") is not None and outcome.get("credited_wait_s") is not None else []),
        "## 一次单一请求与 Token 统计",
        "",
        "| 一次单一请求数 | 输入 Token | 缓存输入 Token | 输出 Token | 推理 Token | 含未知 Token | HTTP 累计耗时 (s) |",
        "|---|---|---|---|---|---|---|",
        (
            f"| {tokens.get('single_requests', 0)} "
            f"| {_fmt_num(tokens.get('input_tokens'))} "
            f"| {_fmt_num(tokens.get('cached_tokens'))} "
            f"| {_fmt_num(tokens.get('output_tokens'))} "
            f"| {_fmt_num(tokens.get('reasoning_tokens'))} "
            f"| {'是' if tokens.get('has_unknown_tokens') else '否'} "
            f"| {tokens.get('http_duration_s', 0)} |"
        ),
        "",
    ])

    context = snap.get("request_context", [])
    if context:
        lines.extend([
            "## M02 模型接入与 M13 审计与存储 · 输入复用",
            "",
            "重复比例按此前已尝试发送的相同输入项字节计算。服务端缓存单独统计，缺测记为未知。",
            "上下文列标出本次载荷中的压缩标志，同一摘要可能出现在多次单一请求中。",
            "",
            "| 序号 | 尝试上游 | 图像数（前→后） | 字节数（前→后） | 重复比例 | 缓存命中 | 未命中 | 上下文 |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for row in context:
            ratio = row["repeat_ratio"]
            repeated = "未知" if ratio is None else f"{ratio:.1%}"
            attempt = {True: "是", False: "否", None: "未知"}[row["attempted"]]
            lines.append(
                f"| {row['seq']} | {attempt} | {_fmt_num(row['images_before'])}→{_fmt_num(row['images'])} "
                f"| {row['original_bytes']}→{row['request_bytes']} | {repeated} "
                f"| {_fmt_num(row['cached_tokens'])} | {_fmt_num(row['uncached_tokens'])} | {row['compact'] or '—'} |"
            )
        lines.append("")

    if meta.get("acceptance_results"):
        lines.extend([
            "## 无模型自动验收结果",
            "",
            "```json",
            json.dumps(meta["acceptance_results"], indent=2, ensure_ascii=False),
            "```",
            "",
        ])

    activity = summarize_arm_activity(snap["actions"])
    lines.extend([
        "## 双臂活跃与同步度统计 (M11/M14)",
        "",
        f"- **左臂主动运动 ticks**: `{activity['left_motion_ticks']}` | **右臂主动运动 ticks**: `{activity['right_motion_ticks']}` | **双臂同步运动重叠 ticks**: `{activity['dual_arm_motion_ticks']}` / 主动并集 `{activity['active_union_motion_ticks']}` (`active_overlap_ratio={activity['active_dual_arm_overlap_ratio']:.4f}`) / 含稳定 `{activity['total_motion_ticks']}` (`overlap_ratio={activity['dual_arm_overlap_ratio']:.4f}`)",
        f"- **夹爪 ticks**: left=`{activity['left_gripper_ticks']}`, right=`{activity['right_gripper_ticks']}`, dual=`{activity['dual_arm_gripper_ticks']}`",
        "",
    ])

    videos = _find_videos(run_dir)
    if videos:
        lines.append("## 审阅视频")
        lines.append("")
        for v in videos:
            lines.append(f"- [{Path(v).name}]({v})")
        lines.append("")

    actions_by_round: dict[int | None, list[dict[str, Any]]] = {}
    for act in snap["actions"]:
        actions_by_round.setdefault(act["round_idx"], []).append(act)

    lines.append("## 逐轮分析执行与实测回执")
    lines.append("")
    if not snap["rounds"]:
        lines.append("_本次任务运行无模型交互轮次。_")
        lines.append("")
    for rnd in snap["rounds"]:
        ridx = rnd["round_idx"]
        lines.append(f"### 一轮分析执行 #{ridx} (obs_id: `{rnd.get('obs_id') or '无'}`)")
        lines.append("")
        lines.append(f"- **模型净耗时**: `{rnd['model_own_s']:.3f} s` | **回复等待**: `{rnd['reply_wait_s']:.3f} s` | **已扣等待**: `{max(0., rnd['reply_wait_s'] - rnd['model_own_s']):.3f} s`")
        lines.append(f"- **模型报告**: `{json.dumps(rnd['report'], ensure_ascii=False)}`")
        lines.append(f"- **工具调用**: `{json.dumps(rnd['tool_calls'], ensure_ascii=False)}`")
        lines.append(f"- **工具返回**: `{json.dumps(rnd['tool_results'], ensure_ascii=False)}`")
        r_actions = actions_by_round.get(ridx, [])
        if r_actions:
            lines.append("- **动作实测回执**:")
            for a in r_actions:
                rcpt = a["receipt"]
                lines.append(
                    f"  - `{rcpt.get('action_id')}` `{rcpt.get('tool')}` arm=`{rcpt.get('arm')}` "
                    f"stop=`{rcpt.get('stop_reason')}` ticks=`{rcpt.get('ticks_executed')}` "
                    f"sim_s=`{rcpt.get('sim_seconds')}` pos_err=`{rcpt.get('position_error_m')}` "
                    f"line_dev=`{rcpt.get('max_line_deviation_m')}` finger_gap=`{rcpt.get('finger_gap_m')}` "
                    f"self_clr=`{rcpt.get('min_self_clearance_m')}` src=`{rcpt.get('measurement_source')}`"
                )
        exp = snap["experiences"].get(ridx)
        if exp:
            lines.append(f"- **八项去坐标经验记录**: `{json.dumps(exp, ensure_ascii=False)}`")
        lines.append("")

    return "\n".join(lines)


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _build_replay_html(run_dir: Path, snap: dict[str, Any]) -> str:
    meta = snap["meta"]
    cfg = meta.get("config") or {}
    ev = meta.get("eval_readout") or {}
    outcome = meta.get("run_outcome") or {}
    tokens = snap["tokens"]
    info_label = INFO_MODE_LABELS.get(cfg.get("info_mode", ""), str(cfg.get("info_mode", "未知")))
    phys_ok = ev.get("physical_verification_passed")
    phys_badge = "badge-fail" if phys_ok is False else ("badge-pass" if phys_ok is True else "badge-warn")

    videos = _find_videos(run_dir)
    video_html = (
        "".join(
            f'<div class="video-card"><div><code>{_esc(v)}</code></div>'
            f'<video controls preload="metadata" src="{_esc(v)}"></video></div>'
            for v in videos
        )
        if videos
        else '<p class="muted">本次任务运行未生成 MP4 视频文件。</p>'
    )

    actions_by_round: dict[int | None, list[dict[str, Any]]] = {}
    for act in snap["actions"]:
        actions_by_round.setdefault(act["round_idx"], []).append(act)

    round_blocks: list[str] = []
    for rnd in snap["rounds"]:
        ridx = rnd["round_idx"]
        obs_img = _find_obs_preview(run_dir, rnd.get("obs_id"))
        obs_img_html = f'<img class="obs-thumb" src="{_esc(obs_img)}" alt="obs {_esc(rnd.get("obs_id"))}">' if obs_img else ""
        r_actions = actions_by_round.get(ridx, [])
        action_rows = "".join(
            f"<tr><td><code>{_esc(a['receipt'].get('action_id'))}</code></td>"
            f"<td>{_esc(a['receipt'].get('tool'))}</td>"
            f"<td>{_esc(a['receipt'].get('arm'))}</td>"
            f"<td>{_esc(a['receipt'].get('stop_reason'))}</td>"
            f"<td>{_esc(a['receipt'].get('ticks_executed'))}</td>"
            f"<td>{_esc(a['receipt'].get('sim_seconds'))}</td>"
            f"<td>{_esc(a['receipt'].get('position_error_m'))}</td>"
            f"<td>{_esc(a['receipt'].get('max_line_deviation_m'))}</td>"
            f"<td>{_esc(a['receipt'].get('finger_gap_m'))}</td>"
            f"<td>{_esc(a['receipt'].get('min_self_clearance_m'))}</td>"
            f"<td><code>{_esc(a['receipt'].get('measurement_source'))}</code></td></tr>"
            for a in r_actions
        )
        actions_table = (
            "<table><thead><tr><th>action_id</th><th>tool</th><th>arm</th><th>stop_reason</th>"
            "<th>ticks</th><th>sim_s</th><th>pos_err_m</th><th>line_dev_m</th><th>finger_gap_m</th>"
            f"<th>self_clr_m</th><th>source</th></tr></thead><tbody>{action_rows}</tbody></table>"
            if r_actions
            else '<p class="muted">本轮无动作回执。</p>'
        )
        exp = snap["experiences"].get(ridx)
        exp_html = (
            f"<h4>八项去坐标经验记录</h4><pre>{_esc(json.dumps(exp, indent=2, ensure_ascii=False))}</pre>"
            if exp
            else ""
        )
        round_blocks.append(
            f"""<details class="round-panel" open>
  <summary>一轮分析执行 #{ridx} — obs: <code>{_esc(rnd.get('obs_id') or '无')}</code> | 模型耗时: {rnd['model_own_s']:.3f}s | 动作数: {len(r_actions)}</summary>
  <div class="round-body">
    {obs_img_html}
    <h4>模型报告</h4>
    <pre>{_esc(json.dumps(rnd['report'], indent=2, ensure_ascii=False))}</pre>
    <h4>工具调用与返回</h4>
    <pre>{_esc(json.dumps({'tool_calls': rnd['tool_calls'], 'tool_results': rnd['tool_results']}, indent=2, ensure_ascii=False))}</pre>
    <h4>实测数值回执</h4>
    {actions_table}
    {exp_html}
  </div>
</details>"""
        )

    findings_list = "".join(f"<li>{_esc(item)}</li>" for item in (ev.get("physical_findings") or [])) or "<li>无</li>"
    unmet_orig = _fmt_list(ev.get("unmet_original_conditions"))
    unmet_no_home = _fmt_list(ev.get("without_arms_home_unmet"))
    arm_act = summarize_arm_activity(snap["actions"])

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>{_esc(meta.get('zrh_version', 'ZRH v2.0.0'))} 回放 — {_esc(meta.get('run_id', run_dir.name))}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; line-height: 1.5; }}
  h1, h2, h3, h4 {{ color: #f8fafc; margin-top: 1.1em; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 16px; margin-bottom: 16px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-weight: 600; font-size: 0.9em; }}
  .badge-pass {{ background: #14532d; color: #86efac; }}
  .badge-fail {{ background: #7f1d1d; color: #fecaca; border: 1px solid #ef4444; }}
  .badge-warn {{ background: #78350f; color: #fde68a; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.9em; }}
  th, td {{ border: 1px solid #334155; padding: 8px; text-align: left; vertical-align: top; }}
  th {{ background: #0f172a; color: #93c5fd; }}
  pre {{ background: #020617; padding: 10px; border-radius: 6px; overflow-x: auto; font-size: 0.85em; }}
  details.round-panel {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; margin-bottom: 10px; padding: 8px 14px; }}
  details.round-panel summary {{ cursor: pointer; font-weight: 600; padding: 4px 0; }}
  .video-card video {{ max-width: 100%; border-radius: 6px; border: 1px solid #475569; }}
  .obs-thumb {{ max-width: 480px; border-radius: 6px; border: 1px solid #475569; margin-bottom: 8px; }}
  .muted {{ color: #94a3b8; }}
  button {{ background: #2563eb; color: #fff; border: none; padding: 6px 12px; border-radius: 4px; cursor: pointer; margin-right: 8px; }}
</style>
</head>
<body>
  <h1>{_esc(meta.get('zrh_version', 'ZRH v2.0.0'))} 回放 — {_esc(meta.get('run_id', run_dir.name))}</h1>
  <div class="card">
    <strong>任务</strong>: <code>{_esc(cfg.get('task'))}</code> |
    <strong>模式</strong>: <code>{_esc(cfg.get('mode'))}</code> |
    <strong>机器人</strong>: <code>{_esc(cfg.get('robot'))}</code> |
    <strong>信息模式</strong>: {_esc(info_label)} |
    <strong>模型</strong>: <code>{_esc(cfg.get('model'))}</code> |
    <strong>终止</strong>: <code>{_esc(outcome.get('stop_reason'))}</code> |
    <strong>模型累计净耗时</strong>: {_esc(outcome.get('cumulative_model_own_s'))} s |
    <strong>一次单一请求</strong>: {_esc(tokens.get('single_requests'))} (input={_esc(_fmt_num(tokens.get('input_tokens')))}, output={_esc(_fmt_num(tokens.get('output_tokens')))})
  </div>

  <div class="card">
    <h2>四维离线评估总表（AI／自动程序参考判定，非真实人类评分）</h2>
    <p class="muted">说明：下表各项分数与判定均为 AI／自动程序参考判定（非真实人类根据录像判定的分数），最终评估以人类审看录像为准。</p>
    <table>
      <thead><tr><th>评估维度</th><th>关键判定</th><th>数值指标</th><th>未满足项 / 物理发现明细</th></tr></thead>
      <tbody>
        <tr>
          <td>① 原版评分与时限</td>
          <td>score={_esc(_fmt_num(ev.get('original_score')))}, reward={_esc(_fmt_num(ev.get('original_reward')))}, 时限内={_esc(_fmt_bool(ev.get('met_within_original_tick_limit')))}</td>
          <td>{_esc(ev.get('original_ticks_used'))} / {_esc(ev.get('original_ticks_limit') if ev.get('original_ticks_limit') is not None else '无限制')}</td>
          <td>{_esc(unmet_orig)}</td>
        </tr>
        <tr>
          <td>② 去回原位读法</td>
          <td>{_esc(_fmt_bool(ev.get('without_arms_home_passed')))}</td>
          <td>仅回原位卡住={_esc(_fmt_bool(ev.get('arms_home_was_only_blocker')))}</td>
          <td>{_esc(unmet_no_home)}</td>
        </tr>
        <tr>
          <td>③ 物理穿透毫米数与承托比例</td>
          <td><span class="badge {phys_badge}">{_esc(_fmt_bool(phys_ok))}</span></td>
          <td>最大网格穿透={_esc(_fmt_num(ev.get('max_mesh_penetration_mm'), ' mm'))}<br>张爪承托比例={_esc(_fmt_num(ev.get('open_gripper_support_ratio')))}</td>
          <td><ul>{findings_list}</ul></td>
        </tr>
        <tr>
          <td>④ 模型自评对照</td>
          <td>声明完成={_esc(_fmt_bool(ev.get('model_declared_finished')))}, 与物理一致={_esc(_fmt_bool(ev.get('self_check_matches_physical')))}</td>
          <td>—</td>
          <td><code>{_esc(json.dumps(ev.get('model_final_self_check'), ensure_ascii=False) if ev.get('model_final_self_check') is not None else '无')}</code></td>
        </tr>
      </tbody>
    </table>
  </div>

  <div class="card">
    <h2>宿主物理分项读数</h2>
    <pre>{_esc(json.dumps(ev.get('physical_evidence'), ensure_ascii=False, indent=2)) if ev.get('physical_evidence') else '此档案无分项读数'}</pre>
  </div>

  <div class="card">
    <h2>双臂活动时间轨 (M11/M14)</h2>
    <p class="muted">左/右臂主动运动 ticks: {_esc(arm_act['left_motion_ticks'])} / {_esc(arm_act['right_motion_ticks'])} | 双臂重叠运动: {_esc(arm_act['dual_arm_motion_ticks'])} / 主动并集 {_esc(arm_act['active_union_motion_ticks'])} (active_overlap_ratio={arm_act['active_dual_arm_overlap_ratio']:.4f}) / 含稳定 {_esc(arm_act['total_motion_ticks'])} (overlap_ratio={arm_act['dual_arm_overlap_ratio']:.4f})</p>
    {_render_arm_timeline_svg(arm_act)}
  </div>

  <div class="card">
    <h2>审阅视频</h2>
    {video_html}
  </div>

  <div class="card">
    <h2>逐轮分析执行面板</h2>
    <div style="margin-bottom: 10px;">
      <button onclick="document.querySelectorAll('details.round-panel').forEach(d=>d.open=true)">全部展开</button>
      <button onclick="document.querySelectorAll('details.round-panel').forEach(d=>d.open=false)">全部折叠</button>
    </div>
    {''.join(round_blocks) if round_blocks else '<p class="muted">无模型交互轮次。</p>'}
  </div>
</body>
</html>
"""


def generate_run_report(run_dir: Path, db: RunDB) -> dict[str, str]:
    """Generate report.md and replay.html atomically from RunDB."""
    run_dir = Path(run_dir)
    snap = _load_db_snapshot(db)
    report_path = write_atomic(run_dir / "report.md", _build_report_markdown(run_dir, snap))
    replay_path = write_atomic(run_dir / "replay.html", _build_replay_html(run_dir, snap))
    return {"report_md": str(report_path), "replay_html": str(replay_path)}
