#!/usr/bin/env python3
"""Single-run replay page for a RoboDojo-generic harness run (host-side, offline; reads private physics).

Usage:
    run_replay.py <run_dir> [--out replay.html] [--alt-video-dir DIR] [--ffprobe PATH] [--strict]

Writes ONE self-contained HTML file into the run directory.  The three review videos and the observation JPEGs are
referenced by RELATIVE path (never embedded); every other piece of data is inlined as JSON.  No network, no external
JS/CSS, works from file://.  Standard library only.

The page is a reviewer tool: it contains simulator ground truth (private-physics) and must not be shown to a model
that is still running the experiment.

-----------------------------------------------------------------------------------------------------------------
How an action_id is mapped to [t_start, t_end] in the review video
-----------------------------------------------------------------------------------------------------------------
The review videos were produced by codex_video.py as
    ffmpeg -f concat -i <camera>.ffconcat -vf fps=25 -fps_mode cfr -c:v libx265 ...
where the ffconcat lists one JPEG per recorded motion frame with a per-frame `duration` (simulation-time difference
to the next frame inside the same action, clamped to [0.004, 0.5] s; 0.1 s hold after the last frame of each action)
and video-time-map.json lists, in the same order, the action_id of every such source frame.

"video seconds = source frame index / 25" is therefore wrong: source frames are denser than 25 fps and many of them
are dropped.  What ffmpeg actually does (and what this script reproduces):
  1. the concat demuxer starts source frame i at C_i = sum(duration_0 .. duration_{i-1}), accumulated in integer
     microseconds;
  2. the image stream's time base is 1/25 s, so the frame gets pts_i = round_half_up(C_i * 25);
  3. the fps=25 filter keeps, for every output frame k, the LAST source frame whose pts_i <= k (earlier frames with
     the same pts are dropped, a frame that lasts longer is repeated).
So output frame k (shown during [k/25, (k+1)/25)) displays source frame disp[k]; an action's span is
    t_start = (first k whose disp[k] belongs to the action) / 25
    t_end   = (last such k + 1) / 25      (== t_start of the next action; the 0.1 s hold belongs to the action)
and the last action ends at the container's frame count / 25 (read from the MP4 `stts` box, cross-checked with
ffprobe when it is available).
This frame table was verified once against the decoded videos by re-rendering the burnt-in time-bar text of every
source frame and matching it to every decoded frame: 0 mismatches on 837 frames (organize_table 43, deposit_coin
208, push_T head 293 + right_wrist 293).  Every run of this script re-checks what can be checked without decoding:
the three ffconcat files agree, their length equals the time map, the trailing hold lies inside the container
(1..4 frames), |ffconcat total - container duration| <= 0.2 s, and the spans are monotonic.

Fallbacks, in order: ffconcat missing -> the same durations are rebuilt from video-time-map.json (or from
motion-timeline.jsonl); no frame map at all -> spans are ESTIMATED from each action's executed physics steps
(steps * 0.004 s + 0.1 s) and the page says so.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from urllib.parse import quote

VERSION = "1.0"
FPS = 25
PHYSICS_DT = 0.004
HOLD_S = 0.1
CAMERAS = (("head", "顶部"), ("left_wrist", "左腕"), ("right_wrist", "右腕"))
MAX_CHART_POINTS = 1200
PHYSICS_JSON_BUDGET = 600_000
MOVED_MM = 5.0

TOOL_ZH = {
    "move_pose": "移动到指定位姿", "move_to": "移动到指定位置", "set_gripper": "夹爪开合", "rotate_wrist": "转动手腕",
    "wait_ticks": "原地等待", "wait": "原地等待", "scene_truth": "直接读取仿真器里的物体位姿", "scene_read": "直接读取仿真器里的物体位姿", "scene_read_all": "导出仿真器里的完整场景", "scene_truth_todos": "导出仿真器里的完整场景", "reach_map": "查询能否够到",
    "geometry_query": "从图像量位置", "action_query": "查询动作结果", "observe": "重新拍照观察",
    "finish_episode": "宣告结束", "report_issue": "报告问题", "vision_ground": "按文字找物体（SAM3）",
    "vision_segment": "按点分割物体（SAM3）", "grasp_plan": "生成抓取方案（抓取模型）", "grasp_execute": "执行抓取方案",
    "align_plan": "生成对准方案", "recover_pose": "手臂退回之前或初始姿态", "rotate_pitch": "俯仰转动", "mark_point": "在图像上标点",
}
STATUS_ZH = {
    "reached": "已到位", "completed": "已完成", "success": "成功", "succeeded": "成功", "not_reached": "未到位",
    "planner_failed": "规划失败", "plan_rejected": "规划被拒", "cancelled": "已取消", "canceled": "已取消",
    "failed": "失败", "aborted": "已中止", "timeout": "超时", "refused": "被拒绝", "rejected": "被拒绝", "running": "执行中",
    "queued": "排队中", "submitted": "已提交",
}
FAIL_ZH = {
    "gripper_stalled_before_target": "夹爪没到目标开度就停住了",
    "gripper_not_reached": "夹爪没到目标开度",
    "ik_failed": "算不出能到达这个位姿的关节角",
    "ik_branch_jump": "这样走关节会突然大幅跳变",
    "inter_arm_collision": "两只手臂会相撞",
    "recovery_inter_arm_collision_path": "退回路线上两只手臂会相撞",
    "mixed_interactions": "两只手臂的接触方式不能混用",
    "local_ik_branch_jump": "这样走关节会突然大幅跳变",
    "native_action_budget_exhausted": "给定的步数用完了还没走到",
    "controller_stalled": "手臂停住不动了（被挡住或推不动）",
    "cancelled_or_action_deadline": "被取消或超过了动作时限",
}
TERMINATION_ZH = {
    "policy_declaration": "模型自己宣告结束",
    "model_call_budget": "用完了模型调用次数上限",
    "budget_after_inflight_call": "时间到，等最后一次调用返回后停止",
    "new_call_time_budget": "时间到，不再发起新调用",
    "runtime_fault": "运行故障",
}
OK_STATUS = {"reached", "completed", "success", "succeeded", "done", "ok"}
ARM_ZH = {"left": "左臂", "right": "右臂"}
INTERACTION_ZH = {"free_space": "空中移动", "contact_approach": "贴近接触", "precision": "精细操作"}
STAGE_ZH = {"move": "移动段", "local": "贴近段", "precontact": "接触前段"}


def fail_zh(code):
    """Plain wording for a failure code; codes look like `ik_failed:move` (reason:stage)."""
    if not code:
        return ""
    code = str(code)
    if code in FAIL_ZH:
        return FAIL_ZH[code]
    base, _, stage = code.partition(":")
    if base in FAIL_ZH:
        return FAIL_ZH[base] + (f"（{STAGE_ZH[stage]}）" if stage in STAGE_ZH else "")
    return ""
REPORT_FIELDS = ("judgement", "next_action", "observation", "uncertainty", "needed_information", "verification",
                 "previous_result")


# ------------------------------------------------------------------ small helpers
def load_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def num(v, default=None):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else default


def vec3(v):
    if isinstance(v, (list, tuple)) and len(v) >= 3 and all(num(x) is not None for x in v[:3]):
        return (float(v[0]), float(v[1]), float(v[2]))
    return None


def r3(v):
    return "(" + ", ".join(f"{float(x):.3f}" for x in v) + ")"


def clip(s, n):
    s = "" if s is None else str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def rel_url(target: Path, base_dir: Path) -> str:
    return quote(os.path.relpath(target, base_dir).replace(os.sep, "/"))


# ------------------------------------------------------------------ MP4 container (no ffprobe needed)
def _boxes(buf, start, end):
    p = start
    while p + 8 <= end:
        size, typ = struct.unpack(">I4s", buf[p:p + 8])
        hdr = 8
        if size == 1:
            if p + 16 > end:
                return
            size = struct.unpack(">Q", buf[p + 8:p + 16])[0]
            hdr = 16
        elif size == 0:
            size = end - p
        if size < hdr or p + size > end:
            return
        yield typ, p + hdr, p + size
        p += size


def _child(buf, start, end, name):
    for typ, s, e in _boxes(buf, start, end):
        if typ == name:
            return s, e
    return None


def mp4_info(path):
    """Video track frame count / duration / sample-entry fourcc straight from the moov box. {} when unreadable."""
    try:
        size = os.path.getsize(path)
        moov = None
        with open(path, "rb") as f:
            pos = 0
            while pos + 8 <= size:
                f.seek(pos)
                head = f.read(16)
                if len(head) < 8:
                    break
                bsize, typ = struct.unpack(">I4s", head[:8])
                hdr = 8
                if bsize == 1 and len(head) >= 16:
                    bsize = struct.unpack(">Q", head[8:16])[0]
                    hdr = 16
                elif bsize == 0:
                    bsize = size - pos
                if bsize < hdr:
                    break
                if typ == b"moov":
                    if bsize > 256 * 1024 * 1024:
                        return {}
                    f.seek(pos + hdr)
                    moov = f.read(bsize - hdr)
                    break
                pos += bsize
        if moov is None:
            return {}
        for typ, s, e in _boxes(moov, 0, len(moov)):
            if typ != b"trak":
                continue
            mdia = _child(moov, s, e, b"mdia")
            if not mdia:
                continue
            hdlr = _child(moov, *mdia, b"hdlr")
            if not hdlr or moov[hdlr[0] + 8:hdlr[0] + 12] != b"vide":
                continue
            mdhd = _child(moov, *mdia, b"mdhd")
            if not mdhd:
                continue
            ver = moov[mdhd[0]]
            timescale = struct.unpack(">I", moov[mdhd[0] + (20 if ver == 1 else 12):mdhd[0] + (24 if ver == 1 else 16)])[0]
            minf = _child(moov, *mdia, b"minf")
            stbl = _child(moov, *minf, b"stbl") if minf else None
            if not stbl or not timescale:
                continue
            out = {}
            stts = _child(moov, *stbl, b"stts")
            if stts:
                n = struct.unpack(">I", moov[stts[0] + 4:stts[0] + 8])[0]
                frames = ticks = 0
                for i in range(n):
                    o = stts[0] + 8 + 8 * i
                    if o + 8 > stts[1]:
                        break
                    count, delta = struct.unpack(">II", moov[o:o + 8])
                    frames += count
                    ticks += count * delta
                out["frames"] = frames
                out["duration_s"] = ticks / timescale
                if frames and ticks:
                    out["fps"] = frames * timescale / ticks
            stsd = _child(moov, *stbl, b"stsd")
            if stsd and stsd[0] + 16 <= stsd[1]:
                out["codec"] = moov[stsd[0] + 12:stsd[0] + 16].decode("latin-1").strip()
            return out
    except (OSError, struct.error, IndexError, TypeError):
        pass
    return {}


def ffprobe_duration(ffprobe, path):
    try:
        r = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=nb_frames:format=duration", "-of", "json", str(path)],
                           capture_output=True, text=True, timeout=30)
        j = json.loads(r.stdout)
        return {"duration_s": float(j["format"]["duration"]), "frames": int(j["streams"][0]["nb_frames"])}
    except Exception:  # cross-check only; any failure simply means "not checked"
        return None


def find_ffprobe(explicit):
    if explicit:
        return explicit if os.path.exists(explicit) else None
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / ".tools" / "cuda128" / "bin" / "ffprobe"
        if cand.exists():
            return str(cand)
    return shutil.which("ffprobe")


# ------------------------------------------------------------------ video time line
def read_ffconcat(path):
    """Per-source-frame durations in integer microseconds (the trailing repeated file has no duration)."""
    durs, files = [], 0
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line.startswith("file "):
                    files += 1
                elif line.startswith("duration "):
                    try:
                        durs.append(int(round(float(line.split()[1]) * 1_000_000)))
                    except (ValueError, IndexError):
                        return None
    except OSError:
        return None
    return {"dur_us": durs, "files": files} if durs else None


def load_frame_map(run: Path):
    """[{action_id, sim}] per source frame, in encoding order, plus where it came from."""
    m = load_json(run / "review-video" / "video-time-map.json")
    if isinstance(m, dict) and isinstance(m.get("mapping"), list) and m["mapping"]:
        rows = [{"action_id": e.get("action_id"), "sim": num(e.get("sim_time_s"))} for e in m["mapping"] if isinstance(e, dict)]
        return rows, "video-time-map.json", num(m.get("between_actions_s"), HOLD_S)
    rows = []
    try:
        with open(run / "motion-timeline.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                rows.append({"action_id": e.get("action_id"), "sim": num(e.get("simulation_seconds"))})
    except OSError:
        pass
    return (rows, "motion-timeline.jsonl", HOLD_S) if rows else (None, None, HOLD_S)


def durations_from_map(rows, hold_s):
    """Rebuild the ffconcat durations exactly the way codex_video.py wrote them (6 decimals)."""
    out = []
    for i, r in enumerate(rows):
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        if nxt is not None and nxt["action_id"] == r["action_id"] and r["sim"] is not None and nxt["sim"] is not None:
            d = nxt["sim"] - r["sim"]
        else:
            d = hold_s
        out.append(int(round(float(f"{min(max(d, 0.004), 0.5):.6f}") * 1_000_000)))
    return out


def build_video_timeline(run: Path, cam_info: dict, notes: list):
    """Returns dict(spans, order, dur, source, approx, frame_rows, starts_s, checks) or None when no frame map."""
    rows, map_src, hold_s = load_frame_map(run)
    if not rows:
        return None
    checks = {"frame_map": map_src, "source_frames": len(rows)}
    concat = {}
    for cam, _ in CAMERAS:
        c = read_ffconcat(run / "review-video" / f"{cam}.ffconcat")
        if c:
            concat[cam] = c
    dur_us, source = None, None
    usable = {cam: c for cam, c in concat.items() if len(c["dur_us"]) == len(rows)}
    if usable:
        first = next(iter(usable.values()))["dur_us"]
        checks["ffconcat_cameras_agree"] = all(c["dur_us"] == first for c in usable.values())
        if not checks["ffconcat_cameras_agree"]:
            notes.append("三路相机的 ffconcat 帧时长不一致，动作与视频的对应按顶部相机（或第一路可用相机）计算。")
        dur_us, source = first, "ffconcat"
        rebuilt = durations_from_map(rows, hold_s)
        checks["ffconcat_matches_time_map"] = rebuilt == first
    else:
        if concat:
            notes.append("ffconcat 的帧数与 video-time-map 对不上，改用 time-map 的仿真时间重建帧时长。")
        dur_us, source = durations_from_map(rows, hold_s), map_src + "（重建帧时长）"
    checks["duration_source"] = source

    starts_us, c = [], 0
    for d in dur_us:
        starts_us.append(c)
        c += d
    end_us = c
    pts = [(s * FPS + 500_000) // 1_000_000 for s in starts_us]
    end_pts = (end_us * FPS + 500_000) // 1_000_000

    frames = sorted({v["frames"] for v in cam_info.values() if v.get("frames")})
    n_frames, approx = None, False
    if frames:
        n_frames = frames[0]
        checks["container_frames"] = frames if len(frames) > 1 else frames[0]
        if len(frames) > 1:
            notes.append(f"三路视频帧数不同（{frames}），时间轴按最短的一路计算。")
        checks["tail_hold_frames"] = n_frames - end_pts
        checks["tail_hold_ok"] = 1 <= n_frames - end_pts <= 4
        checks["ffconcat_end_s"] = round(end_us / 1e6, 3)
        checks["container_duration_s"] = round(n_frames / FPS, 3)
        checks["end_difference_s"] = round(abs(n_frames / FPS - end_us / 1e6), 3)
        checks["end_within_0p2s"] = checks["end_difference_s"] <= 0.2
        if not checks["tail_hold_ok"] or not checks["end_within_0p2s"]:
            approx = True
            notes.append("按 ffconcat 推算的片尾与视频实际时长相差较大，动作与视频的对应可能有零点几秒的偏差。")
    else:
        # No readable video: the hold after the very last frame is 0.1 s -> the encoder appends 1..3 frames.
        n_frames = end_pts + max(1, min(3, end_pts - (pts[-1] if pts else 0)))
        checks["container_frames"] = None

    disp, j = [], 0
    for k in range(n_frames):
        while j + 1 < len(pts) and pts[j + 1] <= k:
            j += 1
        disp.append(j)
    first_k, last_k, order = {}, {}, []
    for r in rows:
        if r["action_id"] not in first_k and r["action_id"] is not None:
            first_k[r["action_id"]] = None
            order.append(r["action_id"])
    for k, i in enumerate(disp):
        a = rows[i]["action_id"]
        if a is None:
            continue
        if first_k.get(a) is None:
            first_k[a] = k
        last_k[a] = k
    dur = n_frames / FPS
    spans, nxt = {}, dur
    for a in reversed(order):
        if first_k.get(a) is None:           # every frame of this action was dropped by the 25 fps resampling
            spans[a] = (nxt, nxt, False)
        else:
            spans[a] = (first_k[a] / FPS, (last_k[a] + 1) / FPS, True)
            nxt = spans[a][0]
    per_action = {}
    for r, s in zip(rows, starts_us):
        if r["action_id"] is not None and r["sim"] is not None:
            per_action.setdefault(r["action_id"], []).append((r["sim"], s / 1e6))
    return {"spans": spans, "order": order, "dur": dur, "source": source, "approx": approx, "sim_map": per_action,
            "checks": checks}


def sim_to_video(tl, action_id, sim):
    """Video time of a physics sample: piecewise-linear through that action's (sim time, concat start) pairs."""
    span = tl["spans"].get(action_id)
    pairs = tl["sim_map"].get(action_id)
    if not span or not pairs:
        return None
    t0, t1, _ = span
    if sim <= pairs[0][0]:
        t = pairs[0][1]
    elif sim >= pairs[-1][0]:
        t = pairs[-1][1] + (sim - pairs[-1][0])
    else:
        lo, hi = 0, len(pairs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if pairs[mid][0] <= sim:
                lo = mid
            else:
                hi = mid
        (s0, v0), (s1, v1) = pairs[lo], pairs[hi]
        t = v0 + (v1 - v0) * ((sim - s0) / (s1 - s0) if s1 > s0 else 0.0)
    return min(max(t, t0), t1)


# ------------------------------------------------------------------ physics
def read_physics(path, notes):
    """Stream private-physics.jsonl.gz -> (samples, per-action effect, first position per object)."""
    samples, per, first = [], {}, {}
    if not path.exists():
        return None, {}, {}
    bad = 0
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if not isinstance(row, dict):
                    continue
                step, aid = num(row.get("step")), row.get("action_id")
                objs = {}
                for b in row.get("blocks") or []:
                    if isinstance(b, dict) and b.get("label") is not None:
                        p = vec3(b.get("position_m"))
                        if p:
                            objs[str(b["label"])] = p
                ees = {}
                ee = ((row.get("robot") or {}).get("end_effectors") or {}) if isinstance(row.get("robot"), dict) else {}
                for arm, v in ee.items() if isinstance(ee, dict) else []:
                    if isinstance(v, dict):
                        p = vec3(v.get("pose_xyz_xyzw"))
                        if p:
                            ees[str(arm)] = p
                for k, p in objs.items():
                    first.setdefault(k, p)
                if step is None:
                    continue
                samples.append((int(step), aid, objs, ees))
                if not aid:
                    continue
                d = per.get(aid)
                if d is None:
                    d = per[aid] = {"start": objs, "zmax": {k: p[2] for k, p in objs.items()}, "s0": int(step)}
                d["end"], d["s1"] = objs, int(step)
                for k, p in objs.items():
                    if p[2] > d["zmax"].get(k, -1e9):
                        d["zmax"][k] = p[2]
    except (EOFError, OSError, zlib.error) as e:
        notes.append(f"物理记录文件读到一半中断（{type(e).__name__}），只用了已读出的 {len(samples)} 行。")
    if bad:
        notes.append(f"物理记录里有 {bad} 行无法解析，已跳过。")
    effects = {}
    for aid, d in per.items():
        moved = []
        for k, e in d["end"].items():
            s = d["start"].get(k)
            if not s:
                continue
            disp = math.dist(e, s) * 1000
            rise = (d["zmax"].get(k, s[2]) - s[2]) * 1000
            if disp > MOVED_MM or rise > MOVED_MM:
                moved.append([k, round(disp), round(rise), round((e[2] - first[k][2]) * 1000)])
        moved.sort(key=lambda m: -max(m[1], m[2]))
        effects[aid] = {"moved": moved, "sim_s": round((d["s1"] - d["s0"] + 1) * PHYSICS_DT, 3), "s0": d["s0"], "s1": d["s1"]}
    return samples, effects, first


def build_chart(samples, time_of, max_points):
    """Down-sampled height / horizontal-travel series on the page's time axis."""
    timed = []
    for step, aid, objs, ees in samples:
        if not aid:
            continue
        t = time_of(aid, step)
        if t is not None:
            timed.append((t, aid, objs, ees))
    if not timed:
        return None
    stride = max(1, math.ceil(len(timed) / max_points))
    keep, n = [], len(timed)
    for i, s in enumerate(timed):
        boundary = i == 0 or i == n - 1 or timed[i - 1][1] != s[1] or timed[i + 1][1] != s[1]
        if boundary or i % stride == 0:
            keep.append(s)
    keep.sort(key=lambda s: s[0])
    obj_keys, ee_keys = [], []
    for _, _, objs, ees in timed:
        for k in objs:
            if k not in obj_keys:
                obj_keys.append(k)
        for k in ees:
            if k not in ee_keys:
                ee_keys.append(k)
    ee_keys.sort(key=lambda k: {"left": 0, "right": 1}.get(k, 2))
    series = []
    for kind, keys, idx in (("object", obj_keys, 2), ("gripper", ee_keys, 3)):
        for k in keys:
            origin = next((s[idx][k] for s in timed if k in s[idx]), None)
            z, d = [], []
            for s in keep:
                p = s[idx].get(k)
                if p is None:
                    z.append(None)
                    d.append(None)
                else:
                    z.append(round(p[2] * 1000, 1))
                    d.append(round(math.hypot(p[0] - origin[0], p[1] - origin[1]) * 1000, 1))
            zs = [v for v in z if v is not None]
            ds = [v for v in d if v is not None]
            label = k if kind == "object" else {"left": "左夹爪控制点", "right": "右夹爪控制点"}.get(k, f"夹爪 {k}")
            series.append({"key": f"{kind}:{k}", "label": label, "kind": kind, "z": z, "d": d,
                           "range": round(max((max(zs) - min(zs)) if zs else 0, max(ds) if ds else 0), 1)})
    return {"t": [round(s[0], 3) for s in keep], "series": series, "stride": stride, "rows": len(timed)}


# ------------------------------------------------------------------ history
def args_text(name, a):
    if not isinstance(a, dict):
        return clip(a, 160) if a not in (None, "") else ""
    t = a.get("targets")
    try:
        if name in ("move_pose", "move_to") and isinstance(t, dict):
            parts = []
            for arm, x in t.items():
                if not isinstance(x, dict):
                    parts.append(f"{ARM_ZH.get(arm, arm)} {clip(x, 40)}")
                    continue
                s = ARM_ZH.get(arm, arm)
                if vec3(x.get("position_m")):
                    rel = str(x.get("position_mode") or "").startswith("rel")
                    s += (" 相对移动 " if rel else " 到 ") + r3(x["position_m"][:3]) + " 米"
                elif vec3(x.get("delta_m")):
                    s += " 相对移动 " + r3(x["delta_m"][:3]) + " 米"
                om = x.get("orientation_mode")
                if om == "hold_current":
                    s += "，朝向不变"
                elif x.get("orientation_xyzw") is not None:
                    s += "，指定朝向"
                if x.get("interaction"):
                    s += "，" + INTERACTION_ZH.get(x["interaction"], str(x["interaction"]))
                parts.append(s)
            return "；".join(parts)
        if name == "set_gripper" and isinstance(t, dict):
            word = {"open": "张开", "close": "闭合"}
            s = "；".join(f"{ARM_ZH.get(arm, arm).replace('臂', '爪')} {word.get(v, v)}" for arm, v in t.items())
            if a.get("target_ref"):
                s += f"（模型标注的对象：{a['target_ref']}）"
            return s
        if name in ("rotate_wrist", "rotate_pitch") and isinstance(t, dict):
            return "；".join(f"{ARM_ZH.get(arm, arm)}{'手腕' if name == 'rotate_wrist' else '俯仰'}转 {v}°" for arm, v in t.items())
        if name == "recover_pose" and isinstance(t, dict):
            word = {"home": "回初始姿态", "previous": "回上一个姿态"}
            return "；".join(f"{ARM_ZH.get(arm, arm)} {word.get(v, v)}" for arm, v in t.items())
        if name == "vision_ground":
            return f"{a.get('camera', '?')} 相机里找：{clip(a.get('text'), 120)}"
        if name in ("vision_segment", "mark_point"):
            return f"{a.get('camera') or a.get('view') or '?'} 相机上的 {len(a.get('points_uv') or [])} 个像素点"
        if name == "grasp_plan":
            return f"{ARM_ZH.get(a.get('arm'), str(a.get('arm')))}，目标 …{str(a.get('target_ref', ''))[-6:]}"
        if name == "grasp_execute":
            return f"方案 …{str(a.get('candidate_id', ''))[-6:]}。理由：{clip(a.get('rationale'), 400)}"
        if name == "wait_ticks":
            return f"等 {a.get('ticks')} 个控制周期"
        if name == "observe":
            return "相机：" + "、".join(map(str, a.get("views") or [])) if a.get("views") else ""
        if name == "geometry_query":
            return f"{a.get('camera', '?')} 相机上的 {len(a.get('points') or [])} 个像素点"
        if name == "reach_map":
            s = ARM_ZH.get(a.get("arm"), str(a.get("arm")))
            for k, lab in (("x_range_m", "x"), ("y_range_m", "y")):
                v = a.get(k)
                if isinstance(v, list) and len(v) == 2:
                    s += f" {lab}∈[{v[0]}, {v[1]}]"
            if a.get("fingertip_z_m") is not None:
                s += f" 指尖高度 {a['fingertip_z_m']} 米"
            return s
        if name == "action_query":
            return "动作 …" + str(a.get("action_id", ""))[-6:]
        if name in ("scene_truth", "scene_read") and isinstance(a.get("labels"), list):
            return "只问这些物体：" + "、".join(clip(x, 40) for x in a["labels"][:12]) + ("…" if len(a["labels"]) > 12 else "")
        if name == "finish_episode":
            return f"宣告：{a.get('declaration')}。理由：{clip(a.get('reason'), 600)}"
        if name == "report_issue":
            return clip(a.get("message"), 600)
    except (TypeError, ValueError, AttributeError, IndexError):
        pass
    if not a:
        return ""
    return clip(json.dumps(a, ensure_ascii=False), 160)


def result_text(name, res):
    """One plain line for a non-action tool result; (text, is_problem)."""
    if not isinstance(res, dict):
        return (clip(res, 120), False) if res not in (None, "") else ("", False)
    if "error" in res and res["error"]:
        return "出错：" + clip(res["error"] if isinstance(res["error"], str) else json.dumps(res["error"], ensure_ascii=False), 200), True
    tr = res.get("tool_result")
    if isinstance(tr, dict) and tr.get("status") in ("refused", "rejected"):
        why = tr.get("reason") or tr.get("message") or tr.get("code") or ""
        return "被拒绝，没有执行" + (f"：{clip(why, 160)}" if why else ""), True
    try:
        if name in ("scene_truth", "scene_read"):
            return f"返回了 {len(res.get('objects') or [])} 个物体在仿真器里的位姿", False
        if name == "reach_map":
            pts = res.get("points") or []
            ok = sum(1 for p in pts if isinstance(p, dict) and p.get("admitted"))
            return f"{len(pts)} 个位置里有 {ok} 个够得到（只算关节解，不含碰撞检查）", False
        if name == "geometry_query":
            pts = res.get("points") or []
            ok = sum(1 for p in pts if isinstance(p, dict) and p.get("valid"))
            return f"{len(pts)} 个点里 {ok} 个量到了深度", False
        if name == "action_query":
            inner = res.get("result") if isinstance(res.get("result"), dict) else {}
            st = inner.get("execution_status") or res.get("state")
            fc = inner.get("failure_code")
            return "该动作：" + STATUS_ZH.get(st, str(st)) + (f"（{fc}）" if fc else ""), False
        if name == "observe":
            oid = (res.get("packet") or {}).get("observation_id") if isinstance(res.get("packet"), dict) else res.get("observation_id")
            return (f"得到新观测 {oid}" if oid else "得到新观测"), False
        if name == "finish_episode":
            return ("已接受（不代表任务成功）" if res.get("accepted") else "未被接受"), not res.get("accepted")
        if name == "report_issue":
            return "已记录", False
        if res.get("success") is False:
            why = res.get("reason") or res.get("message") or res.get("status") or ""
            return "没有成功" + (f"：{clip(why, 160)}" if why else ""), True
        if isinstance(res.get("candidates"), list):
            return f"给出 {len(res['candidates'])} 个候选", False
        if isinstance(res.get("status"), str):
            return f"状态：{res['status']}", False
    except (TypeError, AttributeError):
        pass
    return "", False


def classify(state, status, failure):
    blob = " ".join(str(x or "").lower() for x in (state, status, failure))
    if "cancel" in blob:
        return "cancel"
    st = str(status or state or "").lower()
    if st in OK_STATUS and not failure:
        return "ok"
    if not st and not failure:
        return "unknown"
    return "fail"


def obs_ids_of(res):
    out = []
    if isinstance(res, dict):
        if isinstance(res.get("observation_id"), str):
            out.append(res["observation_id"])
        p = res.get("packet")
        if isinstance(p, dict) and isinstance(p.get("observation_id"), str):
            out.append(p["observation_id"])
    return out


def call_meta(call):
    """(seconds, tokens dict or None) from calls/NNN.json; missing usage stays unknown (None), never 0."""
    msg = call.get("message") if isinstance(call, dict) else None
    if not isinstance(msg, dict):
        return None, None
    secs = num((msg.get("call_timing") or {}).get("elapsed_seconds")) if isinstance(msg.get("call_timing"), dict) else None
    usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
    kt = usage.get("known_totals") if isinstance(usage.get("known_totals"), dict) else {}
    complete = usage.get("complete_by_field") if isinstance(usage.get("complete_by_field"), dict) else {}
    tok = None
    if num(kt.get("total_tokens")) is not None:
        # complete_by_field false = some requests of this call returned no usage: a lower bound, not the total
        tok = {"total": int(kt["total_tokens"]), "partial": complete.get("total_tokens", True) is False}
    return secs, tok


def build_rounds(run: Path, effects: dict, notes: list):
    hist = {}
    hdir = run / "public" / "history"
    bad = 0
    for p in sorted(hdir.glob("round-*.json")) if hdir.is_dir() else []:
        x = load_json(p)
        if not isinstance(x, dict):
            bad += 1
            continue
        n = x.get("round")
        if not isinstance(n, int):
            m = re.search(r"(\d+)", p.stem)
            n = int(m.group(1)) if m else len(hist)
        hist[n] = x
    if bad:
        notes.append(f"有 {bad} 个轮次历史文件读不出来，已跳过。")
    calls = {}
    cdir = run / "calls"
    for p in sorted(cdir.glob("*.json")) if cdir.is_dir() else []:
        if p.stem.isdigit():
            c = load_json(p)
            if isinstance(c, dict):
                calls[int(p.stem)] = c
    if not hist and not calls:
        notes.append("没有找到轮次历史（public/history）和调用记录（calls），右侧轮次列表为空。")
    elif not hist:
        notes.append("没有找到 public/history，轮次内容取自 calls/ 的模型输出，只有请求没有执行结果。")

    actions, by_id, rounds = [], {}, []
    last_obs = None
    for n in sorted(set(hist) | set(calls)):
        x, call = hist.get(n), calls.get(n)
        recorded = x is not None
        rep = (x or {}).get("report") if isinstance((x or {}).get("report"), dict) else None
        if rep is None and isinstance(call, dict) and isinstance((call.get("output") or {}).get("report"), dict):
            rep = call["output"]["report"]
        rep = {k: clip(rep.get(k), 2000) for k in REPORT_FIELDS if rep.get(k)} if rep else {}
        tools, after = [], []
        if recorded:
            for t in x.get("tool_results") or []:
                if not isinstance(t, dict):
                    continue
                name, res = str(t.get("name")), t.get("result")
                row = {"name": name, "zh": TOOL_ZH.get(name, ""), "args": args_text(name, t.get("arguments"))}
                ar = res.get("action_result") if isinstance(res, dict) else None
                after += obs_ids_of(res)
                if isinstance(ar, dict) and ar.get("action_id"):
                    inner = ar.get("result") if isinstance(ar.get("result"), dict) else {}
                    aid = ar["action_id"]
                    status = inner.get("execution_status") or ar.get("state")
                    failure = inner.get("failure_code") or ((ar.get("error") or {}).get("code") if isinstance(ar.get("error"), dict) else None)
                    act = {"id": aid, "r": n, "name": name, "zh": TOOL_ZH.get(name, ""), "args": row["args"],
                           "cls": classify(ar.get("state"), inner.get("execution_status"), failure),
                           "raw": str(status) if status else "", "st": STATUS_ZH.get(status, str(status) if status else "结果未知"),
                           "fail": str(failure) if failure else "", "failZh": fail_zh(failure),
                           "steps": inner.get("physics_steps") if num(inner.get("physics_steps")) is not None else ar.get("executed_physics_steps"),
                           "wall": round(ar["wall_seconds"], 1) if num(ar.get("wall_seconds")) is not None else None}
                    arms = inner.get("target_arms") if isinstance(inner.get("target_arms"), list) else []
                    bef, aft = inner.get("before"), inner.get("after")
                    if isinstance(bef, dict) and isinstance(aft, dict):
                        ee, grip = [], []
                        for arm in arms:
                            b, a2 = bef.get(arm), aft.get(arm)
                            if not (isinstance(b, dict) and isinstance(a2, dict)):
                                continue
                            pb, pa = vec3(b.get("pose_xyz_xyzw")), vec3(a2.get("pose_xyz_xyzw"))
                            if pb and pa:
                                ee.append([arm, round(math.dist(pb, pa) * 1000)])
                            gb, ga = num(b.get("gripper")), num(a2.get("gripper"))
                            if gb is not None and ga is not None and (name == "set_gripper" or abs(gb - ga) > 0.03):
                                grip.append([arm, round(gb * 100), round(ga * 100)])
                        if ee and name != "set_gripper":
                            act["ee"] = ee
                        if grip:
                            act["grip"] = grip
                    eff = effects.get(aid)
                    if eff:
                        act["moved"], act["sim"], act["phys"] = eff["moved"], eff["sim_s"], True
                    else:
                        act["phys"] = False
                        if num(act["steps"]) is not None:
                            act["sim"] = round(act["steps"] * PHYSICS_DT, 3)
                    row["aid"] = aid
                    if aid not in by_id:
                        by_id[aid] = len(actions)
                        actions.append(act)
                else:
                    txt, problem = result_text(name, res)
                    row["res"] = txt
                    if problem:
                        row["bad"] = True
                tools.append(row)
        elif isinstance(call, dict):
            for t in (call.get("output") or {}).get("tool_calls") or []:
                if not isinstance(t, dict):
                    continue
                a = t.get("arguments")
                if isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except ValueError:
                        pass
                name = str(t.get("name"))
                tools.append({"name": name, "zh": TOOL_ZH.get(name, ""), "args": args_text(name, a),
                              "res": "只有模型的请求，结果没有写入历史", "pending": True})
        secs, tok = call_meta(call) if call is not None else (None, None)
        cited = re.findall(r"obs-[0-9a-f]{6,}", rep.get("observation", "") + " " + rep.get("previous_result", ""))
        obs, seen = [], set()
        for oid, when in ([(last_obs, "start")] if last_obs else []) + [(c, "cited") for c in cited] + [(o, "after") for o in after]:
            if oid and oid not in seen:
                seen.add(oid)
                obs.append({"id": oid, "when": when})
        rounds.append({"n": n, "rep": rep, "tools": tools, "obs": obs, "secs": round(secs, 1) if secs is not None else None,
                       "tok": tok, "recorded": recorded, "hasCall": call is not None})
        if after:
            last_obs = after[-1]
    return rounds, actions


def attach_observations(run: Path, out_dir: Path, rounds: list, notes: list):
    """Which observation folders exist, and the start-of-run observation for the first round."""
    odir = run / "public" / "observations"
    avail, first, first_seq = {}, None, None
    if odir.is_dir():
        for d in sorted(odir.iterdir()):
            if not d.is_dir():
                continue
            cams = [cam for cam, _ in CAMERAS if (d / cam / "rgb.jpg").is_file()]
            extra = sorted(c.name for c in d.iterdir() if c.is_dir() and c.name not in cams and (c / "rgb.jpg").is_file())
            if cams or extra:
                avail[d.name] = cams + extra
            pk = load_json(d / "packet.json")
            seq = pk.get("sequence") if isinstance(pk, dict) else None
            if isinstance(seq, int) and (first_seq is None or seq < first_seq):
                first, first_seq = d.name, seq
    else:
        notes.append("没有找到 public/observations，轮次里不显示模型看到的图像。")
    if rounds and first and not any(o["when"] == "start" for o in rounds[0]["obs"]):
        rounds[0]["obs"] = [{"id": first, "when": "start"}] + [o for o in rounds[0]["obs"] if o["id"] != first]
    for r in rounds:
        r["obs"] = [o for o in r["obs"] if o["id"] in avail] if avail else []
    used = {o["id"] for r in rounds for o in r["obs"]}
    base = rel_url(odir, out_dir) if odir.is_dir() else ""
    return {k: v for k, v in avail.items() if k in used}, base


# ------------------------------------------------------------------ header
def token_cost(run: Path, returned_txt: str, returned_total):
    """The token line of the header with its scope (v0.4.50, Codex review of v0.4.49, item 03a).

    A ledger written since v0.4.46 has totals.whole_task_run: the rounds that returned plus the model calls that never
    became a round (sweep_blocks/formal-04027fb9: two failed CLI sessions, 1,005,407 tokens that the per-round sum of
    calls/NNN.json leaves out). The header then shows that and says so; otherwise it shows the returned rounds and says
    that, naming the model calls it leaves out when the ledger or model-attempts.json records them."""
    totals = (load_json(run / "ledger" / "index.json", {}) or {}).get("totals") or {}
    whole = totals.get("whole_task_run") if isinstance(totals.get("whole_task_run"), dict) else None
    if whole:
        tk = whole.get("tokens") if isinstance(whole.get("tokens"), dict) else {}
        total = num(tk.get("total_tokens"))
        lower = total is None
        if lower:
            total = num((tk.get("known_sum") or {}).get("total_tokens") if isinstance(tk.get("known_sum"), dict) else None)
        if total is not None:
            extra = whole.get("model_calls_without_a_round") or 0
            req = whole.get("requests") if isinstance(whole.get("requests"), int) else whole.get("requests_known_sum")
            parts = [f"范围：整次任务运行（账本 totals.whole_task_run），{whole.get('model_calls', '?')} 次模型调用（CLI 会话）"
                     + (f"，其中 {extra} 次没有成为一轮" if extra else "") + (f"、{req:,} 次单一请求" if isinstance(req, int) else "")]
            if lower:
                parts.append(f"{tk.get('rows_without_numbers', '有')} 次调用或请求的用量未知，只计入已知部分")
            if returned_total is not None and int(total) != returned_total:
                parts.append(f"其中已返回的轮次 {returned_total:,}")
            return f"token 合计{'至少' if lower else ''} {int(total):,}（{'；'.join(parts)}）"
    if returned_total is None:
        return returned_txt
    attempts = load_json(run / "model-attempts.json", {}) or {}
    started, returned = attempts.get("model_calls_started"), attempts.get("model_calls_returned")
    apart = totals.get("tokens_of_calls_without_a_round")
    if isinstance(started, int) and isinstance(returned, int) and started > returned:
        scope = (f"范围：只算已返回的轮次，不含没有返回的模型调用（model-attempts.json：开始 {started} 次、返回 {returned} 次）"
                 "所用的 token；这次任务运行的账本没有整次合计")
    elif apart:
        scope = "范围：只算已返回的轮次；账本另列了没有成为一轮的模型调用，未计入"
    else:
        scope = "范围：已返回的轮次（没有记录到没有返回的模型调用）"
    return f"{returned_txt}（{scope}）"


def build_header(run: Path, rounds, actions, notes):
    cfg = load_json(run / "config.json", {}) or {}
    req = load_json(run / "request.json", {}) or {}
    rep = load_json(run / "trial-report.json", {}) or {}
    ins = load_json(run / "task-instruction.json", {}) or {}
    for name, obj in (("config.json", cfg), ("request.json", req), ("trial-report.json", rep)):
        if not obj:
            notes.append(f"没有找到或读不出 {name}，页头里相应的项目显示为“未知”。")
    unknown = "未知"
    task = cfg.get("task") or ins.get("task") or run.parent.name
    sm = req.get("seed_mapping") if isinstance(req.get("seed_mapping"), dict) else {}
    seed = sm.get("native_environment_seed", cfg.get("layout_id"))
    seed_txt = unknown if seed is None else str(seed)
    extra = []
    if sm.get("eval_seed") is not None:
        extra.append(f"评测序号 {sm['eval_seed']}")
    if cfg.get("layout_id") is not None:
        extra.append(f"布局 {cfg['layout_id']}")
    if extra:
        seed_txt += "（" + "，".join(extra) + "）"
    robot = cfg.get("robot") or req.get("robot")
    robot_txt = {"arx_x5": "ARX X5（双臂）", "b601": "B601"}.get(robot, robot) if robot else (
        "B601（配置里没写机器人，按 b601_motion_profile 推断）" if "b601_motion_profile" in cfg else unknown)
    model = req.get("model") or unknown
    bits = [f"推理强度 {req['effort']}"] if req.get("effort") else []
    if req.get("speed"):
        bits.append(f"速度档 {req['speed']}")
    model_txt = model + ("（" + "，".join(bits) + "）" if bits else "")
    mb = cfg.get("model_backends")
    sam = {"isolated": "开", "disabled": "关"}.get(mb, f"未知（{mb}）" if mb is not None else unknown)
    # v0.4.46 (Codex review 2026-11-17, item 12): the three information modes and depth are shown as separate settings
    # (the line used to tell only whether object positions could be read).
    mode_txt = "全信息可行性测试" if cfg.get("scene_truth_todos") else ("空间坐标开放模式（模型可以直接向仿真器查询物体位姿和尺寸）" if cfg.get("privileged_scene_info") else "仅传感器模式")
    depth_txt = "关" if cfg.get("depth_camera") is False else "开"
    percep = f"信息模式：{mode_txt}；深度：{depth_txt}；SAM3 和 Contact-GraspNet：{sam}"
    tool_bits = []
    hv = req.get("harness") or cfg.get("harness_version") or cfg.get("harness")
    if hv:
        tool_bits.append(f"框架版本 {hv}")
    if cfg.get("toolset") or req.get("toolset"):
        tool_bits.append(f"工具集 {cfg.get('toolset') or req.get('toolset')}")
    if cfg.get("action_codec"):
        tool_bits.append(f"动作编码 {cfg['action_codec']}")
    for key, lab in (("reach_map_tool", "可达性查询"), ("grasp_journal", "抓取日志"), ("thin_object_tools", "薄物体工具"),
                     ("protocol_notes", "协议说明")):
        if isinstance(cfg.get(key), bool):
            tool_bits.append(f"{lab}{'开' if cfg[key] else '关'}")
    term = rep.get("termination")
    term_txt = (TERMINATION_ZH.get(term, "") + f"（{term}）" if term in TERMINATION_ZH else str(term)) if term else (
        "未知" + (f"（运行报错：{clip(rep.get('error'), 120)}）" if rep.get("error") else ""))
    declared = None
    for r in rounds:
        for t in r["tools"]:
            if t["name"] == "finish_episode":
                declared = t["args"]
    n_hist = sum(1 for r in rounds if r["recorded"])
    calls = rep.get("model_calls")
    rounds_txt = f"{calls if calls is not None else len(rounds)} 次模型调用"
    if req.get("max_model_calls"):
        rounds_txt += f"（上限 {req['max_model_calls']}）"
    if calls is not None and n_hist != calls:
        rounds_txt += f"，其中 {n_hist} 轮有完整记录"
    rounds_txt += f"；{len(actions)} 个物理动作"
    ev = rep.get("offline_evaluation") if isinstance(rep.get("offline_evaluation"), dict) else (
        load_json(run / "private-offline-evaluation.json", {}) or {})
    rw = ev.get("original_reward")
    if isinstance(rw, list):
        rw_txt = "、".join(str(x) for x in rw) if rw else unknown
    else:
        rw_txt = unknown if rw is None else str(rw)
    fc = ev.get("original_final_task_condition")
    if isinstance(fc, bool):
        rw_txt += "；原版终局条件：" + ("满足" if fc else "未满足")
    if ev.get("error"):
        rw_txt += f"；评估报错：{clip(ev['error'], 100)}"
    # v0.4.44（用户 2026-11-17）：宿主的第二种读法，和原版评分并列，不替代它；模型看不到
    sentence = ev.get("task_sentence_readout") if isinstance(ev.get("task_sentence_readout"), dict) else None
    if sentence is None:
        sentence_txt = "没有记录（这次任务运行早于 harness-v0.4.44）"
    else:
        held = sentence.get("held")
        sentence_txt = {True: "完成", False: "未完成"}.get(held, "不确定")
        missing = sentence.get("conditions_not_held") or []
        if missing:
            sentence_txt += "；没满足：" + "、".join(clip(x, 60) for x in missing[:6]) + ("…" if len(missing) > 6 else "")
        if held is None and sentence.get("not_known_because"):
            sentence_txt += "；原因：" + clip("；".join(str(x) for x in sentence["not_known_because"]), 160)
    toks = [r["tok"]["total"] for r in rounds if r.get("tok")]
    partial = sum(1 for r in rounds if r.get("tok") and r["tok"].get("partial"))
    with_call = [r for r in rounds if r.get("hasCall")]
    secs = [r["secs"] for r in rounds if r.get("secs") is not None]
    cost = []
    if secs:
        cost.append(f"模型思考合计 {round(sum(secs))} 秒")
    if with_call:
        gaps = []
        if len(toks) != len(with_call):
            gaps.append(f"{len(with_call) - len(toks)} 次调用的用量未知，未计入")
        if partial:
            gaps.append(f"{partial} 次调用的用量不完整，只计入已知部分")
        returned_txt = (f"token 合计{'至少' if gaps else ''} {sum(toks):,}" + (f"（{'；'.join(gaps)}）" if gaps else "")) if toks else "token 用量未知"
        cost.append(token_cost(run, returned_txt, sum(toks) if toks else None))
    head = [["种子", seed_txt], ["机器人", robot_txt], ["模型", model_txt], ["感知设置", percep]]
    if tool_bits:
        head.append(["工具与框架", "，".join(tool_bits)])
    head += [["结束原因", term_txt], ["轮次", rounds_txt], ["原版奖励（非官方）", rw_txt], ["不算手臂回原位（宿主判定）", sentence_txt]]
    if cost:
        head.append(["开销", "；".join(cost)])
    return {"task": str(task), "runId": run.name, "instruction": ins.get("instruction"), "head": head, "declared": declared,
            "mode": req.get("mode")}


# ------------------------------------------------------------------ assemble
def build(run: Path, out: Path, alt_dir: Path | None, ffprobe: str | None):
    notes: list[str] = []
    out_dir = out.parent
    cams, cam_info = [], {}
    for cam, zh in CAMERAS:
        p = run / "review-video" / f"{cam}-motion-only.mp4"
        info = mp4_info(p) if p.is_file() else {}
        entry = {"key": cam, "label": zh, "src": rel_url(p, out_dir), "exists": p.is_file(),
                 "frames": info.get("frames"), "dur": round(info["duration_s"], 3) if info.get("duration_s") else None,
                 "codec": info.get("codec")}
        if p.is_file():
            cam_info[cam] = info
            if not info.get("frames"):
                notes.append(f"读不出 {cam} 视频的帧数（文件可能损坏）。")
        if alt_dir and alt_dir.is_dir():
            cands = sorted(q for q in alt_dir.glob(f"*{cam}*.mp4") if q.is_file())
            if cands:
                ai = mp4_info(cands[0])
                if info.get("frames") and ai.get("frames") and ai["frames"] != info["frames"]:
                    notes.append(f"备用视频 {cands[0].name} 的帧数（{ai['frames']}）与原视频（{info['frames']}）不同，未采用。")
                else:
                    entry["alt"] = rel_url(cands[0], out_dir)
                    entry["altCodec"] = ai.get("codec")
                    if not p.is_file() and ai.get("frames"):
                        cam_info[cam] = ai
        cams.append(entry)
    missing = [c["label"] for c in cams if not c["exists"] and not c.get("alt")]
    if len(missing) == len(cams):
        notes.append("没有找到任何回放视频（review-video/*-motion-only.mp4）。时间轴、曲线和轮次仍可查看，按“播放”会按时间走动。")
    elif missing:
        notes.append("缺少这些相机的视频：" + "、".join(missing) + "。")

    physics_path = run / "private-physics.jsonl.gz"
    samples, effects, _first = read_physics(physics_path, notes)
    if samples is None:
        notes.append("没有找到物理记录（private-physics.jsonl.gz），不显示高度曲线，也没有“动作让物体动了多少”的实测。")
    rounds, actions = build_rounds(run, effects, notes)

    tl = build_video_timeline(run, cam_info, notes)
    checks = {}
    if tl:
        checks = tl["checks"]
        nxt = tl["dur"]
        known = {a["id"] for a in actions}
        for a in reversed(actions):
            span = tl["spans"].get(a["id"])
            if span:
                a["t0"], a["t1"], a["inVideo"] = round(span[0], 3), round(span[1], 3), span[2]
                nxt = span[0]
            else:
                a["t0"] = a["t1"] = round(nxt, 3)
                a["inVideo"] = False
        orphans = [aid for aid in tl["order"] if aid not in known]
        if orphans:
            # frames exist for actions that never reached the round history (e.g. the run stopped mid-call)
            for aid in orphans:
                s = tl["spans"][aid]
                eff = effects.get(aid)
                act = {"id": aid, "r": None, "name": "", "zh": "历史里没有记录的动作", "args": "", "cls": "unknown", "raw": "",
                       "st": "结果未知", "fail": "", "failZh": "", "steps": None, "wall": None, "phys": bool(eff),
                       "t0": round(s[0], 3), "t1": round(s[1], 3), "inVideo": s[2]}
                if eff:
                    act["moved"], act["sim"] = eff["moved"], eff["sim_s"]
                actions.append(act)
            why = "（多半是运行在最后一次调用中途结束）" if any(r["recorded"] for r in rounds) else "（没有轮次历史可对照）"
            notes.append(f"视频里有 {len(orphans)} 个动作在轮次历史中找不到{why}，时间轴上以“结果未知”显示。")
            actions.sort(key=lambda a: (a["t0"], a["t1"]))
        duration, source, approx = tl["dur"], tl["source"], tl["approx"]
        time_of = lambda aid, step: sim_to_video(tl, aid, step * PHYSICS_DT)  # noqa: E731
        not_in = [a for a in actions if not a["inVideo"]]
        if not_in:
            notes.append(f"{len(not_in)} 个动作没有产生画面（例如规划失败、一步没走），在时间轴上显示为细竖条，点它会跳到它发生的时刻。")
    else:
        # No frame map: estimate from executed physics steps.  Clearly labelled as an estimate on the page.
        t, est = 0.0, {}
        for a in actions:
            steps = num(a.get("steps"), 0) or 0
            eff = effects.get(a["id"])
            if eff:
                steps = eff["s1"] - eff["s0"] + 1
            d = steps * PHYSICS_DT + HOLD_S
            a["t0"], a["t1"], a["inVideo"] = round(t, 3), round(t + d, 3), True
            est[a["id"]] = (t, eff["s0"] if eff else None)
            t += d
        durs = [c["dur"] for c in cams if c["dur"]]
        duration, source, approx = (t if actions else (durs[0] if durs else 0.0)), "估算", True
        if actions:
            notes.append("没有找到视频帧对应表（video-time-map.json / motion-timeline.jsonl），动作在时间轴上的位置是按执行步数估算的，"
                         "与视频可能对不齐。")

        def time_of(aid, step):
            e = est.get(aid)
            return None if not e or e[1] is None else e[0] + (step - e[1]) * PHYSICS_DT

    # tool rows point at their action by INDEX into the (time-ordered) action list
    index = {a["id"]: i for i, a in enumerate(actions)}
    for r in rounds:
        for t in r["tools"]:
            aid = t.pop("aid", None)
            if aid in index:
                t["a"] = index[aid]

    chart = None
    if samples:
        max_points = MAX_CHART_POINTS
        while True:
            chart = build_chart(samples, time_of, max_points)
            if chart is None or max_points <= 150 or len(json.dumps(chart, separators=(",", ":"))) <= PHYSICS_JSON_BUDGET:
                break
            max_points //= 2
        if chart is None:
            notes.append("物理记录里的动作都对不上时间轴，无法画曲线。")
        elif chart["stride"] > 1:
            chart["note"] = f"曲线每 {chart['stride']} 个物理步取一个点（原始 250 Hz，共 {chart['rows']} 步）。"

    obs, obs_base = attach_observations(run, out_dir, rounds, notes)
    header = build_header(run, rounds, actions, notes)

    journal = None
    jp = run / "public" / "memory" / "grasp-journal.md"
    if jp.is_file():
        try:
            journal = jp.read_text(encoding="utf-8", errors="replace")
            if len(journal) > 120_000:
                journal = journal[:120_000] + "\n…（太长，后面省略；完整内容见 public/memory/grasp-journal.md）"
        except OSError:
            journal = None

    # ---- validation (also printed by main) ----
    spans = [(a["t0"], a["t1"]) for a in actions]
    checks["actions"] = len(actions)
    checks["actions_with_span"] = sum(1 for a in actions if "t0" in a and "t1" in a)
    checks["actions_with_frames"] = sum(1 for a in actions if a.get("inVideo"))
    checks["spans_monotonic"] = all(s[0] <= s[1] for s in spans) and all(spans[i][1] <= spans[i + 1][0] + 1e-9 for i in range(len(spans) - 1))
    vid_durs = sorted({c["dur"] for c in cams if c["dur"]})
    checks["video_duration_s"] = vid_durs[0] if vid_durs else None
    if spans:
        checks["last_span_end_s"] = spans[-1][1]
        if vid_durs:
            checks["last_span_end_minus_video_s"] = round(spans[-1][1] - vid_durs[0], 3)
    if ffprobe and vid_durs:
        probes = {}
        for cam, _ in CAMERAS:
            p = run / "review-video" / f"{cam}-motion-only.mp4"
            if p.is_file():
                pr = ffprobe_duration(ffprobe, p)
                if pr:
                    probes[cam] = pr
        if probes:
            checks["ffprobe"] = probes
            checks["ffprobe_agrees_with_mp4_parser"] = all(
                abs(pr["duration_s"] - (cam_info.get(cam, {}).get("duration_s") or -1)) < 0.005 and pr["frames"] == cam_info.get(cam, {}).get("frames")
                for cam, pr in probes.items())

    data = {
        "gen": {"tool": "run_replay.py", "version": VERSION, "time": _dt.datetime.now().astimezone().isoformat(timespec="seconds")},
        "run": header, "notes": notes, "cams": cams,
        "tl": {"dur": round(duration, 3), "source": source, "approx": approx, "fps": FPS},
        "actions": actions, "rounds": rounds, "obs": obs, "obsBase": obs_base, "phys": chart, "journal": journal,
        "physMissing": samples is None,
    }
    return data, checks


def render(data) -> str:
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    blob = blob.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    title = f"回放 · {data['run']['task']} · {data['run']['runId']}"
    title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return TEMPLATE.replace("__TITLE__", title).replace("__DATA__", blob)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write a self-contained replay.html for one harness run.")
    ap.add_argument("run_dir")
    ap.add_argument("--out", default="replay.html", help="file name inside the run directory (default replay.html)")
    ap.add_argument("--alt-video-dir", default=None,
                    help="optional directory holding H.264 copies (*head*.mp4, *left_wrist*.mp4, *right_wrist*.mp4) with the "
                         "same frame count; the page falls back to them when the browser cannot decode HEVC")
    ap.add_argument("--ffprobe", default=None, help="ffprobe binary for an extra duration cross-check (optional)")
    ap.add_argument("--strict", action="store_true", help="exit 3 when a timing check fails")
    args = ap.parse_args(argv)
    run = Path(args.run_dir).resolve()
    if not run.is_dir():
        print(f"run directory not found: {run}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out = (run / out.name) if not out.is_absolute() else out
    data, checks = build(run, out, Path(args.alt_video_dir).resolve() if args.alt_video_dir else None, find_ffprobe(args.ffprobe))
    page = render(data)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(page, encoding="utf-8")
    os.replace(tmp, out)
    checks["page_bytes"] = len(page.encode("utf-8"))
    checks["page_under_1p5MB"] = checks["page_bytes"] < 1_500_000
    checks["rounds"] = len(data["rounds"])
    checks["chart_points"] = len(data["phys"]["t"]) if data["phys"] else 0
    checks["notes"] = data["notes"]
    print(json.dumps({"out": str(out), "checks": checks}, ensure_ascii=False, indent=1))
    failed = [k for k in ("spans_monotonic", "tail_hold_ok", "end_within_0p2s", "page_under_1p5MB", "ffconcat_cameras_agree")
              if checks.get(k) is False]
    if failed:
        print("timing/size checks failed: " + ", ".join(failed), file=sys.stderr)
        if args.strict:
            return 3
    return 0


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{
  color-scheme:light dark;
  --page:#f9f9f7; --surface:#fcfcfb; --raised:#ffffff; --ink:#0b0b0b; --ink2:#52514e; --muted:#6b6a65;
  --line:#e1e0d9; --axis:#c3c2b7; --accent:#1f66bd; --accent-bg:#e6f0fc; --cur-bg:#eef4fd;
  --ok:#0ca30c; --fail:#d03b3b; --fail2:#8f2020; --warn:#fab219; --unk:#a5a39b;
  --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --s4:#eda100; --s5:#e87ba4; --s6:#008300; --s7:#6250d6; --s8:#e34948;
  --stageH:0px;
}
@media (prefers-color-scheme:dark){
  :root{
    --page:#0d0d0d; --surface:#1a1a19; --raised:#222220; --ink:#f0efec; --ink2:#c3c2b7; --muted:#a3a199;
    --line:#2c2c2a; --axis:#4a4a46; --accent:#6ea8ee; --accent-bg:#17304f; --cur-bg:#152233;
    --fail2:#7a1c1c; --unk:#6f6d68;
    --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --s5:#d55181; --s6:#008300; --s7:#9085e9; --s8:#e66767;
  }
}
*{box-sizing:border-box}
html{scroll-padding-top:calc(var(--stageH) + 8px)}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI","PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif}
h1,h2,h3,p{margin:0}
code{font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:var(--ink2);overflow-wrap:anywhere}
a{color:var(--accent)}
button,select,input{font:inherit;color:inherit}
:focus-visible{outline:3px solid var(--accent);outline-offset:2px;border-radius:4px}
.skip{position:absolute;left:-999px;top:0;background:var(--raised);padding:8px 12px;z-index:20}
.skip:focus{left:8px;top:8px}
.wrap{max-width:1500px;margin:0 auto;padding:16px}
header.top{padding-bottom:12px}
header.top h1{font-size:22px;line-height:1.25;overflow-wrap:anywhere}
header.top .sub{color:var(--ink2);margin-top:2px;overflow-wrap:anywhere}
.instr{margin-top:8px;padding:8px 12px;background:var(--surface);border:1px solid var(--line);border-radius:8px}
dl.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px;margin:4px 0 0}
dl.meta div{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:5px 10px;min-width:0;font-size:14px;line-height:1.45}
.metabox{margin-top:6px}
.metabox>summary{color:var(--ink2);font-size:13.5px}
dl.meta dt{font-size:12.5px;color:var(--muted)}
dl.meta dd{margin:0;overflow-wrap:anywhere}
.notes{margin-top:10px;padding:8px 12px;border:1px solid var(--line);border-left:4px solid var(--warn);border-radius:8px;background:var(--surface)}
.notes h2{font-size:14px}
.notes ul{margin:4px 0 0;padding-left:20px;color:var(--ink2)}
main{display:grid;grid-template-columns:minmax(0,1fr);gap:12px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:12px}
.card h2{font-size:15px;margin-bottom:6px}
.hint{color:var(--muted);font-size:13px}
.stage{position:sticky;top:0;z-index:5;background:var(--page);padding-bottom:6px}
.vwrap{position:relative;background:#000;border-radius:10px;overflow:hidden}
video{display:block;width:100%;aspect-ratio:4/3;max-height:36vh;object-fit:contain;background:#000}
.vmsg{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;padding:12px;overflow:auto}
.vmsg[hidden]{display:none}
.vmsg>div{max-width:520px;background:var(--raised);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:10px 14px;font-size:14px}
.vmsg p+p{margin-top:6px}
.vmsg.soft{align-items:flex-end;pointer-events:none}
.vmsg.soft>div{font-size:13px;padding:4px 10px}
.transport{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin-top:6px}
.btn{min-height:36px;min-width:40px;padding:4px 12px;border:1px solid var(--axis);border-radius:8px;background:var(--raised);cursor:pointer}
.btn:hover{border-color:var(--ink2)}
.btn.primary{min-width:76px;font-weight:600;border-color:var(--ink2)}
.btn[aria-pressed="true"],.btn[aria-checked="true"]{background:var(--accent-bg);border-color:var(--accent);font-weight:600;box-shadow:inset 0 -3px 0 var(--accent)}
.time{margin-left:auto;font-variant-numeric:tabular-nums;color:var(--ink2);white-space:nowrap}
input[type=range]{width:100%;margin:6px 0 0;accent-color:var(--accent);height:24px}
.opts{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center}
.grp{display:flex;flex-wrap:wrap;align-items:center;gap:6px;border:0;padding:0;margin:0;min-width:0}
.grp legend,.grp .lab{float:left;padding:0 6px 0 0;color:var(--muted);font-size:13px}
label.chk{display:inline-flex;align-items:center;gap:6px;min-height:36px;cursor:pointer}
label.chk input{width:18px;height:18px;accent-color:var(--accent)}
.tlbar{position:relative;display:flex;gap:2px;height:38px;align-items:stretch;margin-top:4px}
.seg{position:relative;min-width:5px;flex:1 1 0;border:0;padding:0;border-radius:3px;cursor:pointer;color:#fff;font-size:12px;font-weight:700;line-height:1;overflow:hidden;margin:5px 0}
.seg.zero{flex:0 0 5px;margin:0;outline:1px dashed var(--ink2);outline-offset:-1px}
.seg.ok{background:var(--ok)}
.seg.fail{background:repeating-linear-gradient(45deg,var(--fail) 0 4px,var(--fail2) 4px 7px)}
.seg.cancel{background:radial-gradient(circle at 3px 3px,#0b0b0b 1.3px,transparent 1.7px) 0 0/6px 6px,var(--warn);color:#0b0b0b}
.seg.unknown{background:var(--unk)}
.seg.cur{margin:0;box-shadow:inset 0 0 0 2px var(--ink)}
.seg:focus-visible{outline-offset:1px;z-index:2}
.playhead{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--ink);pointer-events:none;transform:translateX(-1px);z-index:3}
.playhead::before{content:"";position:absolute;top:-4px;left:-4px;border:5px solid transparent;border-top-color:var(--ink)}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;margin-top:8px;font-size:13px;color:var(--ink2);padding:0;list-style:none}
.legend li{display:flex;align-items:center;gap:6px}
.sw{display:inline-flex;align-items:center;justify-content:center;width:22px;height:16px;border-radius:3px;color:#fff;font-size:11px;font-weight:700}
.readout{margin-top:8px;padding:6px 10px;border-radius:8px;background:var(--raised);border:1px solid var(--line);min-height:36px;overflow-wrap:anywhere}
.chartbox{position:relative;height:210px;margin-top:6px}
canvas{display:block;width:100%;height:100%;touch-action:pan-y;cursor:crosshair;border-radius:6px}
.keys{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 0;padding:0;list-style:none}
.key{display:inline-flex;align-items:center;gap:6px;min-height:34px;padding:3px 10px;border:1px solid var(--axis);border-radius:8px;background:var(--raised);cursor:pointer;text-align:left}
.key[aria-pressed="false"]{opacity:.62;border-style:dashed}
.key svg{flex:none}
.key .v{font-variant-numeric:tabular-nums;color:var(--ink2);font-size:13px}
.rounds{min-width:0}
.rhead{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;justify-content:space-between;margin-bottom:8px}
#roundlist{display:flex;flex-direction:column;gap:10px}
.round{background:var(--surface);border:1px solid var(--line);border-left:4px solid var(--line);border-radius:10px;padding:10px 12px;scroll-margin-top:calc(var(--stageH) + 8px)}
.round.cur{border-left-color:var(--accent);background:var(--cur-bg)}
.round h3{font-size:15px;display:flex;flex-wrap:wrap;gap:4px 12px;align-items:baseline}
.round h3 small{font-weight:400;color:var(--muted);font-size:12.5px}
.f{margin-top:6px}
.f b{display:block;font-size:12.5px;color:var(--muted);font-weight:600}
.f span{overflow-wrap:anywhere}
details{margin-top:8px}
summary{cursor:pointer;color:var(--accent);min-height:32px;display:flex;align-items:center;gap:6px}
summary::before{content:"▸";display:inline-block}
details[open]>summary::before{content:"▾"}
summary::-webkit-details-marker{display:none}
.thumbs{display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));gap:8px;margin-top:6px}
.thumbs figure{margin:0}
.thumbs img{display:block;width:100%;aspect-ratio:4/3;object-fit:cover;border-radius:6px;border:1px solid var(--line);background:#000}
.thumbs figcaption{font-size:12px;color:var(--muted);overflow-wrap:anywhere}
.thumbs .gone{display:flex;align-items:center;justify-content:center;aspect-ratio:4/3;border:1px dashed var(--axis);border-radius:6px;color:var(--muted);font-size:12px}
.obsgrp{margin-top:8px}
.obsgrp>b{font-size:12.5px;color:var(--muted)}
ul.tools{list-style:none;margin:8px 0 0;padding:0;display:flex;flex-direction:column;gap:6px}
.tool,.act{display:block;width:100%;text-align:left;border:1px solid var(--line);border-radius:8px;padding:6px 10px;background:var(--raised)}
.act{cursor:pointer;border-color:var(--axis)}
.act:hover{border-color:var(--ink2)}
.act.cur{border-color:var(--accent);box-shadow:inset 4px 0 0 var(--accent);background:var(--accent-bg)}
.row1{display:flex;flex-wrap:wrap;gap:4px 10px;align-items:center}
.tn{font-weight:600}
.badge{display:inline-flex;align-items:center;gap:5px;padding:1px 8px 1px 2px;border-radius:999px;border:1px solid var(--axis);font-size:12.5px;background:var(--surface);white-space:nowrap}
.badge i{font-style:normal;display:inline-flex;align-items:center;justify-content:center;width:18px;height:18px;border-radius:50%;color:#fff;font-size:11px;font-weight:700}
.ok>i,.sw.ok{background:var(--ok)} .fail>i,.sw.fail{background:var(--fail)} .cancel>i,.sw.cancel{background:var(--warn);color:#0b0b0b} .unknown>i,.sw.unknown{background:var(--unk)}
.sw.fail{background:repeating-linear-gradient(45deg,var(--fail) 0 4px,var(--fail2) 4px 7px)}
.sw.cancel{background:radial-gradient(circle at 3px 3px,#0b0b0b 1.3px,transparent 1.7px) 0 0/6px 6px,var(--warn)}
.go{margin-left:auto;font-size:12.5px;color:var(--accent);white-space:nowrap;font-variant-numeric:tabular-nums}
.ln{display:block;color:var(--ink2);font-size:13.5px;overflow-wrap:anywhere;margin-top:2px}
.ln.eff{color:var(--ink)}
.ln.bad{color:var(--ink)}
.ln.bad::before{content:"⚠ "}
pre.journal{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.5 ui-monospace,Menlo,Consolas,monospace;max-height:60vh;overflow:auto;margin:6px 0 0;padding:10px;background:var(--raised);border:1px solid var(--line);border-radius:8px}
footer{margin-top:12px;color:var(--muted);font-size:12.5px;overflow-wrap:anywhere}
footer .card{color:var(--ink)}
@media (min-width:1000px){
  main{grid-template-columns:minmax(0,1.12fr) minmax(0,1fr);grid-template-areas:"stage rounds" "panels rounds";grid-template-rows:auto 1fr;align-items:start}
  .stage{grid-area:stage;position:static;padding-bottom:0}
  .panels{grid-area:panels}
  .rounds{grid-area:rounds;position:sticky;top:8px;height:calc(100vh - 16px);display:flex;flex-direction:column}
  #roundlist{overflow-y:auto;flex:1;padding:2px 6px 2px 2px;scroll-behavior:auto}
  video{max-height:min(50vh,560px)}
  html{scroll-padding-top:8px}
}
.panels{display:flex;flex-direction:column;gap:12px;min-width:0}
@media (prefers-reduced-motion:reduce){*{scroll-behavior:auto!important;transition:none!important}}
@media (forced-colors:active){.seg,.sw,.badge i{forced-color-adjust:none}}
</style>
</head>
<body>
<a class="skip" href="#rounds">跳到轮次列表</a>
<div class="wrap">
<header class="top">
  <h1 id="title">运行回放</h1>
  <p class="sub" id="sub"></p>
  <p class="instr" id="instr" hidden></p>
  <details class="metabox" id="metabox" open>
    <summary id="metasum">运行信息</summary>
    <dl class="meta" id="meta"></dl>
  </details>
  <section class="notes" id="notes" hidden aria-label="说明"><h2>这份回放缺了什么</h2><ul id="noteList"></ul></section>
  <noscript><p class="notes">这个页面需要启用 JavaScript 才能显示内容。</p></noscript>
</header>
<main>
  <section class="stage" id="stage" aria-label="视频">
    <div class="vwrap">
      <video id="vid" playsinline muted preload="metadata"></video>
      <div class="vmsg" id="vmsg" role="status" hidden></div>
    </div>
    <div class="transport">
      <button class="btn primary" id="play" type="button">▶ 播放</button>
      <button class="btn" id="prev" type="button" aria-label="上一个动作" title="上一个动作">⏮</button>
      <button class="btn" id="next" type="button" aria-label="下一个动作" title="下一个动作">⏭</button>
      <span class="time" id="time" aria-hidden="true">0:00.00 / 0:00.00</span>
    </div>
    <input type="range" id="scrub" min="0" max="1" step="0.01" value="0" aria-label="视频进度（秒）">
  </section>
  <div class="panels">
    <section class="card opts" aria-label="播放设置">
      <div class="grp" role="radiogroup" aria-label="相机" id="cams"><span class="lab">相机</span></div>
      <div class="grp" role="radiogroup" aria-label="播放速度" id="speeds"><span class="lab">速度</span></div>
      <label class="chk"><input type="checkbox" id="follow" checked> 播放时自动滚到当前轮次</label>
    </section>
    <section class="card" aria-label="动作时间轴">
      <h2>动作时间轴</h2>
      <p class="hint" id="tlhint">每一格是一个物理动作，越宽表示动作越久。点一格可跳到它的开头。</p>
      <div class="tlbar" id="tlbar"></div>
      <ul class="legend" id="legend"></ul>
      <div class="readout" id="readout" aria-live="off"></div>
    </section>
    <section class="card" aria-label="高度曲线">
      <h2 id="charttitle">物体和夹爪的高度</h2>
      <div class="grp" role="radiogroup" aria-label="曲线显示的量" id="metrics"></div>
      <p class="hint" id="charthint"></p>
      <div class="chartbox" id="chartbox"><canvas id="chart" role="img" aria-label="物体与两只夹爪控制点随视频时间变化的曲线，当前时刻的数值见下方按钮"></canvas></div>
      <ul class="keys" id="keys"></ul>
      <p class="hint" id="keyhint"></p>
    </section>
  </div>
  <section class="rounds" id="rounds" aria-label="模型轮次">
    <div class="rhead"><h2 style="font-size:16px">模型的每一轮</h2><span class="hint" id="rcount"></span></div>
    <div id="roundlist" tabindex="0" aria-label="轮次列表（可滚动）"></div>
  </section>
</main>
<footer>
  <div id="journalbox"></div>
  <p id="foot"></p>
</footer>
</div>
<script type="application/json" id="replay-data">__DATA__</script>
<script>
(function () {
'use strict';
function $(id) { return document.getElementById(id); }
function h(tag, props) {
  var e = document.createElement(tag), i, k, v, c;
  if (props) for (k in props) {
    v = props[k];
    if (v == null || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (k.slice(0, 2) === 'on') e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (i = 2; i < arguments.length; i++) {
    c = arguments[i];
    if (c == null || c === false) continue;
    e.appendChild(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return e;
}
function note(msg) { $('notes').hidden = false; $('noteList').appendChild(h('li', { text: msg })); }
function safe(name, fn) {
  try { fn(); } catch (e) {
    try { note(name + '这一部分没能显示（' + (e && e.message ? e.message : e) + '）。'); } catch (e2) {}
    if (window.console) console.error(e);
  }
}
function fmt(t) {
  if (!(t >= 0)) t = 0;
  var m = Math.floor(t / 60), s = t - m * 60;
  return m + ':' + (s < 10 ? '0' : '') + s.toFixed(2);
}
function clamp(x, a, b) { return x < a ? a : (x > b ? b : x); }

var D;
try { D = JSON.parse($('replay-data').textContent); }
catch (e) { note('页面里的数据读不出来，无法显示回放。'); return; }
D.actions = D.actions || []; D.rounds = D.rounds || []; D.cams = D.cams || []; D.notes = D.notes || [];
D.tl = D.tl || { dur: 0 }; D.run = D.run || {}; D.obs = D.obs || {};

var GLYPH = { ok: '✓', fail: '✕', cancel: '⊘', unknown: '?' };
var CLS_ZH = { ok: '已到位 / 完成', fail: '未到位 / 失败', cancel: '已取消', unknown: '结果未知' };
var CAM_ZH = { head: '顶部', left_wrist: '左腕', right_wrist: '右腕' };
var reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

var S = { t: 0, dur: D.tl.dur || 0, cam: -1, playing: false, rate: 1, vidOK: false, cur: -1, follow: true, hover: null,
          metric: 'z', pendingSeek: null, resume: false, touched: false };
var vid = $('vid'), camState = [], segs = [], actBtns = {}, roundEls = {}, raf = 0, lastTs = 0, fromList = false;

/* ---------- header ---------- */
safe('页头', function () {
  var R = D.run;
  $('title').textContent = '回放：' + (R.task || '未知任务');
  $('sub').textContent = '运行 ' + (R.runId || '') + (R.mode ? ' · ' + R.mode : '') + ' · 只含机器人在动的片段，按仿真时间 1 倍速';
  if (R.instruction) { $('instr').hidden = false; $('instr').textContent = '任务指令：' + R.instruction; }
  (R.head || []).forEach(function (kv) { $('meta').appendChild(h('div', null, h('dt', { text: kv[0] }), h('dd', { text: kv[1] }))); });
  var pick = function (label) { var f = (R.head || []).filter(function (kv) { return kv[0] === label; })[0]; return f ? f[1] : null; };
  var sum = ['机器人', '模型', '种子', '原版奖励（非官方）'].map(function (l) { var v = pick(l); return v ? (l === '机器人' || l === '模型' ? '' : l + ' ') + v.split('（')[0].split('；')[0] : null; }).filter(Boolean);
  $('metasum').textContent = '运行信息：' + sum.join(' · ') + '（点这里收起或展开）';
  if (window.matchMedia && window.matchMedia('(max-width: 700px)').matches) $('metabox').open = false;
  if (R.declared) $('meta').appendChild(h('div', { style: 'grid-column:1/-1' }, h('dt', { text: '模型的结束宣告（不等于任务成功）' }), h('dd', { text: R.declared })));
  D.notes.forEach(note);
});

/* ---------- clock / seeking ---------- */
function actionAt(t) {
  var A = D.actions, best = -1, i;
  for (i = 0; i < A.length; i++) { if (A[i].t1 > A[i].t0 && A[i].t0 <= t + 0.002) best = i; }
  return best;
}
function setPlaying(p) {
  S.playing = p;
  var b = $('play'); b.textContent = p ? '⏸ 暂停' : '▶ 播放'; b.setAttribute('aria-pressed', p ? 'true' : 'false');
  if (p && !raf) { lastTs = 0; raf = requestAnimationFrame(tick); }
}
function tick(ts) {
  raf = 0;
  if (S.vidOK) S.t = vid.currentTime;
  else if (S.playing) {
    if (lastTs) S.t += (ts - lastTs) / 1000 * S.rate;
    if (S.t >= S.dur) { S.t = S.dur; setPlaying(false); }
  }
  lastTs = ts;
  renderTime();
  if (S.playing) raf = requestAnimationFrame(tick);
}
function seek(t, opts) {
  S.touched = true;
  t = clamp(t, 0, S.dur || 0);
  S.t = t;
  if (S.vidOK) { try { vid.currentTime = Math.min(t, Math.max(0, (vid.duration || S.dur) - 0.005)); } catch (e) {} }
  fromList = !!(opts && opts.fromList);
  renderTime(true);
  fromList = false;
}
function seekAction(i, opts) { var a = D.actions[i]; if (a) seek(a.t0 + (a.t1 > a.t0 ? 0.012 : 0), opts); }
function togglePlay() {
  S.touched = true;
  if (S.vidOK) { if (vid.paused) { var p = vid.play(); if (p && p.catch) p.catch(function () {}); } else vid.pause(); }
  else { if (!S.playing && S.t >= S.dur - 0.01) S.t = 0; setPlaying(!S.playing); }
}
function renderTime(force) {
  var sc = $('scrub');
  if (document.activeElement !== sc || force || S.playing) sc.value = S.t;
  sc.setAttribute('aria-valuetext', fmt(S.t) + '，共 ' + fmt(S.dur));
  $('time').textContent = fmt(S.t) + ' / ' + fmt(S.dur);
  var cur = actionAt(S.t);
  if (cur !== S.cur) setCurrent(cur);
  placePlayhead();
  drawChart();
}

/* ---------- video ---------- */
function showMsg(nodes, soft) {
  var m = $('vmsg'); m.textContent = ''; m.className = 'vmsg' + (soft ? ' soft' : '');
  var box = h('div'); nodes.forEach(function (n) { box.appendChild(n); }); m.appendChild(box); m.hidden = false;
}
function hideMsg() { $('vmsg').hidden = true; }
function videoFailed(why) {
  var c = D.cams[S.cam] || {}, cs = camState[S.cam] || {};
  if (why !== 'missing' && c.alt && !cs.useAlt && c.exists) { cs.useAlt = true; cs.note = true; loadCam(S.cam); return; }
  var wasPlaying = S.playing || S.resume;
  S.vidOK = false; S.resume = false;
  vid.removeAttribute('src');
  var path = (cs.useAlt && c.alt) ? c.alt : c.src, nodes = [];
  if (why === 'missing') {
    nodes.push(h('p', null, h('strong', { text: '没有找到“' + (c.label || '') + '”相机的视频文件。' })));
    nodes.push(h('p', null, '应在：', h('code', { text: decodeURI(c.src || '') })));
  } else {
    nodes.push(h('p', null, h('strong', { text: '这个浏览器播放不了这段视频。' }),
      '视频是 H.265 / HEVC 编码' + (c.codec ? '（' + c.codec + '）' : '') + '，部分 Chrome / Firefox 不支持。'));
    nodes.push(h('p', null, '文件：', h('a', { href: path, target: '_blank', rel: 'noopener' }, h('code', { text: decodeURI(path || '') }))));
    nodes.push(h('p', { text: '可以换 Safari、Edge 或支持 HEVC 硬件解码的 Chrome 打开本页，或用 mpv / VLC 直接打开上面的文件。' }));
  }
  nodes.push(h('p', { text: '时间轴、曲线和轮次列表照常可用：按“播放”会按时间走动，只是没有画面。' }));
  showMsg(nodes, false);
  if (wasPlaying) setPlaying(true); else renderTime(true);
}
function loadCam(i) {
  var c = D.cams[i]; if (!c) return;
  S.resume = S.playing || S.resume; S.pendingSeek = S.t;
  if (S.vidOK && !vid.paused) vid.pause();
  S.cam = i; S.vidOK = false; setPlaying(false);
  camState[i] = camState[i] || { useAlt: !c.exists && !!c.alt };
  Array.prototype.forEach.call($('cams').querySelectorAll('button'), function (b, j) { b.setAttribute('aria-checked', j === i ? 'true' : 'false'); b.tabIndex = j === i ? 0 : -1; });
  if (!c.exists && !c.alt) { videoFailed('missing'); return; }
  showMsg([h('p', { text: '正在加载视频…' })], true);
  vid.src = camState[i].useAlt ? c.alt : c.src;
  vid.load();
}
vid.addEventListener('loadedmetadata', function () {
  if (!vid.videoWidth) { videoFailed('decode'); return; }
  S.vidOK = true;
  if (!(S.dur > 0) && isFinite(vid.duration)) { S.dur = vid.duration; $('scrub').max = S.dur; }
  vid.playbackRate = S.rate;
  if (S.pendingSeek) { try { vid.currentTime = Math.min(S.pendingSeek, Math.max(0, vid.duration - 0.005)); } catch (e) {} }
  var cs = camState[S.cam] || {};
  if (cs.useAlt && cs.note && !S.altNoted) {
    S.altNoted = true;
    showMsg([h('p', { text: '原 HEVC 视频无法解码，已改用 H.264 版本（画面顶部多一行标签）。' })], true);
    setTimeout(function () { if (S.vidOK) hideMsg(); }, 4000);
  } else hideMsg();
  if (S.resume) { S.resume = false; var p = vid.play(); if (p && p.catch) p.catch(function () { setPlaying(false); }); }
  renderTime(true);
});
vid.addEventListener('error', function () { if (vid.getAttribute('src')) videoFailed('decode'); });
vid.addEventListener('play', function () { setPlaying(true); });
vid.addEventListener('pause', function () { if (S.vidOK) setPlaying(false); });
vid.addEventListener('ended', function () { setPlaying(false); });
vid.addEventListener('timeupdate', function () { if (S.vidOK && !S.playing) { S.t = vid.currentTime; renderTime(); } });
vid.addEventListener('seeked', function () { if (S.vidOK) { S.t = vid.currentTime; renderTime(); } });
vid.addEventListener('click', togglePlay);

/* ---------- controls ---------- */
function radioKeys(group) {
  group.addEventListener('keydown', function (ev) {
    var bs = Array.prototype.slice.call(group.querySelectorAll('button')), i = bs.indexOf(document.activeElement), d = 0;
    if (ev.key === 'ArrowRight' || ev.key === 'ArrowDown') d = 1; else if (ev.key === 'ArrowLeft' || ev.key === 'ArrowUp') d = -1; else return;
    if (i < 0) return;
    ev.preventDefault();
    var n = bs[(i + d + bs.length) % bs.length]; n.focus(); n.click();
  });
}
safe('播放控件', function () {
  $('scrub').max = S.dur || 1;
  D.cams.forEach(function (c, i) {
    $('cams').appendChild(h('button', { class: 'btn', type: 'button', role: 'radio', 'aria-checked': 'false', tabindex: i ? -1 : 0,
      title: c.exists || c.alt ? null : '没有这路视频', onclick: function () { if (S.cam !== i) loadCam(i); } },
      (c.label || CAM_ZH[c.key] || c.key) + (c.exists || c.alt ? '' : '（缺）')));
  });
  radioKeys($('cams'));
  [0.25, 0.5, 1, 2].forEach(function (r) {
    var b = h('button', { class: 'btn', type: 'button', role: 'radio', 'aria-checked': r === 1 ? 'true' : 'false', tabindex: r === 1 ? 0 : -1,
      onclick: function () {
        S.rate = r; if (S.vidOK) vid.playbackRate = r;
        Array.prototype.forEach.call($('speeds').querySelectorAll('button'), function (x) { x.setAttribute('aria-checked', x === b ? 'true' : 'false'); x.tabIndex = x === b ? 0 : -1; });
      } }, r + '×');
    $('speeds').appendChild(b);
  });
  radioKeys($('speeds'));
  $('play').addEventListener('click', togglePlay);
  $('prev').addEventListener('click', function () {
    var i = S.cur, a = D.actions[i];
    if (a && S.t - a.t0 > 0.25) return seekAction(i);
    for (i = (i < 0 ? D.actions.length : i) - 1; i >= 0; i--) if (D.actions[i].t1 > D.actions[i].t0) return seekAction(i);
    seek(0);
  });
  $('next').addEventListener('click', function () {
    for (var i = S.cur + 1; i < D.actions.length; i++) if (D.actions[i].t1 > D.actions[i].t0) return seekAction(i);
  });
  $('scrub').addEventListener('input', function () { seek(parseFloat(this.value) || 0); });
  $('follow').addEventListener('change', function () { S.follow = this.checked; });
});

/* ---------- timeline ---------- */
function describe(a, i) {
  var s = '动作 ' + (i + 1) + '（' + (a.r == null ? '轮次未知' : '第 ' + a.r + ' 轮') + '）：' + (a.zh || a.name || '动作') + (a.name ? ' ' + a.name : '') + ' · ' + a.st;
  if (a.fail) s += '（' + (a.failZh ? a.failZh + '，' : '') + a.fail + '）';
  s += a.t1 > a.t0 ? ' · 视频 ' + fmt(a.t0) + '–' + fmt(a.t1) : ' · 没有画面，发生在 ' + fmt(a.t0);
  return s;
}
function fitGlyphs() { segs.forEach(function (s) { if (s) s.firstChild.nodeValue = s.offsetWidth >= 16 ? s.getAttribute('data-g') : ''; }); }
function placePlayhead() {
  var ph = $('playhead'); if (!ph) return;
  var i = S.cur, s = segs[i], bar = $('tlbar'), x = 0, a = D.actions[i];
  if (s && a) x = s.offsetLeft + s.offsetWidth * clamp((S.t - a.t0) / Math.max(a.t1 - a.t0, 1e-6), 0, 1);
  else if (S.t > 0 && segs.length) { var l = segs[segs.length - 1]; x = l.offsetLeft + l.offsetWidth; }
  ph.style.left = clamp(x, 0, bar.clientWidth) + 'px';
}
function setReadout(i, prefix) {
  var a = D.actions[i];
  $('readout').textContent = a ? (prefix || '') + describe(a, i) : (D.actions.length ? '当前时刻没有动作在执行。' : '');
}
function setCurrent(i) {
  var old = S.cur; S.cur = i;
  if (segs[old]) { segs[old].classList.remove('cur'); segs[old].removeAttribute('aria-current'); }
  if (segs[i]) { segs[i].classList.add('cur'); segs[i].setAttribute('aria-current', 'true'); }
  if (segs[i] && segs.indexOf(document.activeElement) < 0) { segs.forEach(function (s) { s.tabIndex = -1; }); segs[i].tabIndex = 0; }
  var ob = actBtns[old], nb = actBtns[i], oa = D.actions[old], na = D.actions[i];
  if (ob) { ob.classList.remove('cur'); ob.removeAttribute('aria-current'); }
  if (nb) { nb.classList.add('cur'); nb.setAttribute('aria-current', 'true'); }
  if (oa && roundEls[oa.r]) roundEls[oa.r].classList.remove('cur');
  if (na && roundEls[na.r]) roundEls[na.r].classList.add('cur');
  setReadout(i, '当前：');
  if (S.follow && S.touched && !fromList && nb) followTo(nb);
}
function followTo(btn) {
  var list = $('roundlist'), card = btn.closest ? btn.closest('.round') : null; if (!card) card = btn;
  var beh = reduceMotion ? 'auto' : 'smooth', br = btn.getBoundingClientRect(), cr = card.getBoundingClientRect();
  var scrolls = list.scrollHeight > list.clientHeight + 4 && getComputedStyle(list).overflowY !== 'visible';
  if (scrolls) {
    var lr = list.getBoundingClientRect();
    if (br.top >= lr.top && br.bottom <= lr.bottom) return;
    var target = (br.bottom - cr.top < lr.height - 16) ? cr.top : br.top - 48;
    list.scrollTo({ top: list.scrollTop + target - lr.top - 6, behavior: beh });
  } else {
    var lt = list.getBoundingClientRect().top, top = $('stage').getBoundingClientRect().bottom + 8;
    if (lt > window.innerHeight * 0.75) return;            /* reader is still up at the timeline / chart */
    if (br.top >= top && br.bottom <= window.innerHeight) return;
    var tgt = (br.bottom - cr.top < window.innerHeight - top - 16) ? cr.top : br.top - 48;
    window.scrollTo({ top: window.pageYOffset + tgt - top, behavior: beh });
  }
}
safe('动作时间轴', function () {
  var bar = $('tlbar'), A = D.actions, counts = { ok: 0, fail: 0, cancel: 0, unknown: 0 };
  if (!A.length) { bar.hidden = true; $('legend').hidden = true; $('tlhint').textContent = '这次运行没有物理动作记录。'; return; }
  if (D.tl.approx) $('tlhint').textContent += ' 注意：这次的时间位置是估算的，和视频可能有偏差。';
  A.forEach(function (a, i) {
    var cls = GLYPH[a.cls] ? a.cls : 'unknown', zero = !(a.t1 > a.t0);
    counts[cls]++;
    var b = h('button', { class: 'seg ' + cls + (zero ? ' zero' : ''), type: 'button', tabindex: i ? -1 : 0, 'data-g': GLYPH[cls], 'aria-label': describe(a, i), title: describe(a, i),
      onclick: function () { seekAction(i); setReadout(i, '已跳到：'); },
      onfocus: function () { setReadout(i, '选中：'); }, onmouseenter: function () { setReadout(i, '指向：'); },
      onmouseleave: function () { setReadout(S.cur, '当前：'); }, onblur: function () { setReadout(S.cur, '当前：'); } }, '');
    if (!zero) b.style.flexGrow = String(Math.max(a.t1 - a.t0, 0.001));
    segs[i] = b; bar.appendChild(b);
  });
  bar.appendChild(h('div', { class: 'playhead', id: 'playhead', 'aria-hidden': 'true' }));
  bar.setAttribute('role', 'group'); bar.setAttribute('aria-label', '动作时间轴，共 ' + A.length + ' 个动作，用左右方向键逐个移动');
  bar.addEventListener('keydown', function (ev) {
    var i = segs.indexOf(document.activeElement), n = i; if (i < 0) return;
    if (ev.key === 'ArrowRight') n = i + 1; else if (ev.key === 'ArrowLeft') n = i - 1; else if (ev.key === 'Home') n = 0; else if (ev.key === 'End') n = segs.length - 1; else return;
    ev.preventDefault(); n = clamp(n, 0, segs.length - 1);
    segs[i].tabIndex = -1; segs[n].tabIndex = 0; segs[n].focus();
  });
  $('tlhint').textContent += ' 键盘：Tab 进入后用 ← → 逐个移动，回车跳转。';
  ['ok', 'fail', 'cancel', 'unknown'].forEach(function (c) {
    if (!counts[c]) return;
    $('legend').appendChild(h('li', null, h('span', { class: 'sw ' + c, 'aria-hidden': 'true', text: GLYPH[c] }), CLS_ZH[c] + ' ' + counts[c] + ' 个'));
  });
  if (A.some(function (a) { return !(a.t1 > a.t0); })) $('legend').appendChild(h('li', { text: '虚线细条 = 没有画面的动作' }));
});

/* ---------- rounds ---------- */
var FIELD_ZH = { judgement: '判断', next_action: '下一步', observation: '观察', uncertainty: '不确定的地方',
                 needed_information: '还需要的信息', verification: '怎么验证', previous_result: '上一步的结果' };
function effectText(a) {
  var parts = [];
  if (a.phys) {
    if (a.moved && a.moved.length) {
      parts.push('实测物体：' + a.moved.map(function (m) {
        return m[0] + ' 位移 ' + m[1] + ' 毫米、最高抬升 ' + m[2] + ' 毫米';
      }).join('；'));
    } else parts.push('实测物体：没有物体移动超过 5 毫米');
  }
  (a.ee || []).forEach(function (e) { parts.push((e[0] === 'left' ? '左' : e[0] === 'right' ? '右' : e[0]) + '夹爪移动 ' + e[1] + ' 毫米'); });
  (a.grip || []).forEach(function (g) { parts.push((g[0] === 'left' ? '左' : g[0] === 'right' ? '右' : g[0]) + '夹爪开度 ' + g[1] + '% → ' + g[2] + '%'); });
  if (a.sim != null) parts.push('仿真用时 ' + a.sim + ' 秒');
  return parts.join(' · ');
}
function fillThumbs(box, r) {
  if (box.getAttribute('data-done')) return; box.setAttribute('data-done', '1');
  var groups = [['start', '这一轮开始时模型手里的观测'], ['cited', '模型在报告里引用的观测'], ['after', '这一轮动作之后拍到的观测']];
  groups.forEach(function (g) {
    var list = (r.obs || []).filter(function (o) { return o.when === g[0]; });
    if (!list.length) return;
    var grp = h('div', { class: 'obsgrp' }, h('b', { text: g[1] })), grid = h('div', { class: 'thumbs' });
    list.forEach(function (o) {
      (D.obs[o.id] || []).forEach(function (cam) {
        var src = D.obsBase + '/' + encodeURIComponent(o.id) + '/' + encodeURIComponent(cam) + '/rgb.jpg';
        var alt = '第 ' + r.n + ' 轮 ' + (CAM_ZH[cam] || cam) + '相机图像，观测 ' + o.id;
        var img = h('img', { src: src, alt: alt, loading: 'lazy', decoding: 'async' });
        var link = h('a', { href: src, target: '_blank', rel: 'noopener', title: '打开原图' }, img);
        img.addEventListener('error', function () { link.replaceWith(h('div', { class: 'gone', text: '图像缺失' })); });
        grid.appendChild(h('figure', null, link, h('figcaption', { text: (CAM_ZH[cam] || cam) + ' · ' + o.id })));
      });
    });
    grp.appendChild(grid); box.appendChild(grp);
  });
}
safe('轮次列表', function () {
  var list = $('roundlist');
  $('rcount').textContent = D.rounds.length ? '共 ' + D.rounds.length + ' 轮，编号从 0 开始（与 round-0000.json 一致）' : '';
  if (!D.rounds.length) { list.appendChild(h('p', { class: 'hint', text: '没有轮次记录可显示。' })); return; }
  D.rounds.forEach(function (r) {
    var card = h('article', { class: 'round', id: 'round-' + r.n, 'aria-label': '第 ' + r.n + ' 轮' });
    var meta = [];
    if (r.secs != null) meta.push('模型思考 ' + r.secs + ' 秒');
    if (r.hasCall) meta.push(r.tok ? 'token ' + (r.tok.partial ? '至少 ' : '') + r.tok.total.toLocaleString() + (r.tok.partial ? '（用量不完整）' : '') : 'token 用量未知');
    if (!r.recorded) meta.push('这一轮没有写入历史（运行在它返回前后结束）');
    card.appendChild(h('h3', null, '第 ' + r.n + ' 轮', h('small', { text: meta.join(' · ') })));
    var rep = r.rep || {};
    ['judgement', 'next_action'].forEach(function (k) {
      card.appendChild(h('p', { class: 'f' }, h('b', { text: FIELD_ZH[k] }), h('span', { text: rep[k] || '（模型没有填写）' })));
    });
    var more = ['observation', 'uncertainty', 'needed_information', 'verification', 'previous_result'].filter(function (k) { return rep[k]; });
    var hasObs = (r.obs || []).length > 0;
    if (more.length || hasObs) {
      var det = h('details', null, h('summary', { text: '展开：观察、不确定、验证、上一步结果' + (hasObs ? '，以及模型当轮看到的图像' : '') }));
      more.forEach(function (k) { det.appendChild(h('p', { class: 'f' }, h('b', { text: FIELD_ZH[k] }), h('span', { text: rep[k] }))); });
      if (hasObs) {
        var box = h('div', null, h('p', { class: 'f' }, h('b', { text: '模型当轮看到的图像' }),
          h('span', { class: 'hint', text: '这是提供给模型的 RGB 图（另有深度数据未显示）；模型是否逐张打开，页面没有核对。点图看原图。' })));
        det.appendChild(box);
        det.addEventListener('toggle', function () { if (det.open) fillThumbs(box, r); });
      }
      card.appendChild(det);
    }
    if ((r.tools || []).length) {
      var ul = h('ul', { class: 'tools', 'aria-label': '第 ' + r.n + ' 轮的工具调用' });
      r.tools.forEach(function (t) {
        var a = t.a != null ? D.actions[t.a] : null, li = h('li'), name = h('span', { class: 'tn' }, (t.zh || t.name) + ' ', t.zh ? h('code', { text: t.name }) : null);
        if (a) {
          var cls = GLYPH[a.cls] ? a.cls : 'unknown', idx = t.a;
          var btn = h('button', { class: 'act', type: 'button', 'data-a': idx,
            'aria-label': describe(a, idx) + '。' + (a.t1 > a.t0 ? '按下跳到视频这一段。' : '按下跳到它发生的时刻。'),
            onclick: function () { seekAction(idx, { fromList: true }); } },
            h('span', { class: 'row1' }, h('span', { class: 'badge ' + cls }, h('i', { 'aria-hidden': 'true', text: GLYPH[cls] }), a.st), name,
              h('span', { class: 'go', text: (a.t1 > a.t0 ? '▶ ' : '◆ ') + fmt(a.t0) })));
          if (t.args) btn.appendChild(h('span', { class: 'ln', text: t.args }));
          if (a.fail) btn.appendChild(h('span', { class: 'ln bad', text: (a.failZh ? a.failZh + '（' + a.fail + '）' : '原因代码：' + a.fail) }));
          var eff = effectText(a);
          if (eff) btn.appendChild(h('span', { class: 'ln eff', text: eff }));
          if (actBtns[idx] == null) actBtns[idx] = btn;
          li.appendChild(btn);
        } else {
          var div = h('div', { class: 'tool' }, h('span', { class: 'row1' }, name));
          if (t.args) div.appendChild(h('span', { class: 'ln', text: t.args }));
          if (t.res) div.appendChild(h('span', { class: 'ln' + (t.bad ? ' bad' : ''), text: (t.pending ? '' : '结果：') + t.res }));
          li.appendChild(div);
        }
        ul.appendChild(li);
      });
      card.appendChild(ul);
    } else card.appendChild(h('p', { class: 'hint f', text: '这一轮没有调用工具。' }));
    roundEls[r.n] = card; list.appendChild(card);
  });
});

/* ---------- chart ---------- */
var CH = { vis: {}, slots: {}, base: null, w: 0, h: 0, geom: null, keyEls: {} };
function cssVar(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
function seriesColor(s) { return cssVar('--s' + CH.slots[s.key]); }
function valAt(arr, t) {
  var T = D.phys.t, lo = 0, hi = T.length - 1, mid;
  if (!T.length) return null;
  if (t <= T[0]) return arr[0];
  if (t >= T[hi]) return arr[hi];
  while (hi - lo > 1) { mid = (lo + hi) >> 1; if (T[mid] <= t) lo = mid; else hi = mid; }
  if (arr[lo] == null || arr[hi] == null) return arr[lo] == null ? arr[hi] : arr[lo];
  var f = T[hi] > T[lo] ? (t - T[lo]) / (T[hi] - T[lo]) : 0;
  return arr[lo] + (arr[hi] - arr[lo]) * f;
}
function niceStep(raw) {
  var p = Math.pow(10, Math.floor(Math.log(raw) / Math.LN10)), m = raw / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
}
function buildBase() {
  var box = $('chartbox'), cv = $('chart'), dpr = window.devicePixelRatio || 1;
  var W = box.clientWidth, H = box.clientHeight; if (!W || !H) return;
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  var base = document.createElement('canvas'); base.width = cv.width; base.height = cv.height;
  var g = base.getContext('2d'); g.scale(dpr, dpr);
  var m = { l: 48, r: 10, t: 8, b: 22 }, pw = W - m.l - m.r, ph = H - m.t - m.b, dur = S.dur || 1;
  var vis = D.phys.series.filter(function (s) { return CH.vis[s.key]; }), lo = Infinity, hi = -Infinity;
  vis.forEach(function (s) { s[S.metric].forEach(function (v) { if (v != null) { if (v < lo) lo = v; if (v > hi) hi = v; } }); });
  if (!(hi >= lo)) { lo = 0; hi = 1; }
  if (hi - lo < 20) { var mid = (hi + lo) / 2; lo = mid - 10; hi = mid + 10; }
  if (S.metric === 'd' && lo < 0) lo = 0;
  var step = niceStep((hi - lo) / 4); lo = Math.floor(lo / step) * step; hi = Math.ceil(hi / step) * step;
  var X = function (t) { return m.l + pw * t / dur; }, Y = function (v) { return m.t + ph * (1 - (v - lo) / (hi - lo)); };
  g.fillStyle = cssVar('--raised'); g.fillRect(0, 0, W, H);
  g.font = '11px system-ui, sans-serif'; g.textBaseline = 'middle'; g.lineWidth = 1;
  var v, y, t, x;
  for (v = lo; v <= hi + step / 2; v += step) {
    y = Math.round(Y(v)) + 0.5;
    g.strokeStyle = cssVar('--line'); g.beginPath(); g.moveTo(m.l, y); g.lineTo(W - m.r, y); g.stroke();
    g.fillStyle = cssVar('--muted'); g.textAlign = 'right'; g.fillText(String(Math.round(v)), m.l - 6, y);
  }
  g.strokeStyle = cssVar('--axis'); g.beginPath(); g.moveTo(m.l, m.t + ph + 0.5); g.lineTo(W - m.r, m.t + ph + 0.5); g.stroke();
  var xs = niceStep(dur / Math.max(2, Math.floor(pw / 80)));
  g.textAlign = 'center'; g.textBaseline = 'top'; g.fillStyle = cssVar('--muted');
  for (t = 0; t <= dur + 1e-6; t += xs) { x = X(t); g.fillText((Math.round(t * 100) / 100) + ' 秒', clamp(x, m.l + 12, W - m.r - 14), m.t + ph + 6); }
  if (D.actions.length <= 120) {
    g.strokeStyle = cssVar('--axis');
    D.actions.forEach(function (a) { if (a.t1 > a.t0) { x = Math.round(X(a.t0)) + 0.5; g.beginPath(); g.moveTo(x, m.t + ph); g.lineTo(x, m.t + ph + 4); g.stroke(); } });
  }
  var T = D.phys.t;
  vis.forEach(function (s) {
    var arr = s[S.metric], pen = false, i;
    g.strokeStyle = seriesColor(s); g.lineWidth = 2; g.lineJoin = 'round'; g.setLineDash(s.kind === 'gripper' ? [6, 4] : []);
    g.beginPath();
    for (i = 0; i < T.length; i++) {
      if (arr[i] == null) { pen = false; continue; }
      if (pen) g.lineTo(X(T[i]), Y(arr[i])); else { g.moveTo(X(T[i]), Y(arr[i])); pen = true; }
    }
    g.stroke();
  });
  g.setLineDash([]);
  CH.base = base; CH.w = W; CH.h = H; CH.geom = { m: m, pw: pw, ph: ph, X: X, Y: Y, dur: dur, dpr: dpr, vis: vis };
}
function drawChart() {
  if (!D.phys || !CH.base) return;
  var cv = $('chart'), g = cv.getContext('2d'), G = CH.geom;
  g.setTransform(1, 0, 0, 1, 0, 0); g.drawImage(CH.base, 0, 0); g.setTransform(G.dpr, 0, 0, G.dpr, 0, 0);
  var a = D.actions[S.cur];
  if (a && a.t1 > a.t0) { g.globalAlpha = 0.10; g.fillStyle = cssVar('--accent'); g.fillRect(G.X(a.t0), G.m.t, G.X(a.t1) - G.X(a.t0), G.ph); g.globalAlpha = 1; }
  var x = Math.round(G.X(clamp(S.t, 0, G.dur))) + 0.5;
  g.strokeStyle = cssVar('--ink'); g.lineWidth = 1.5; g.beginPath(); g.moveTo(x, G.m.t); g.lineTo(x, G.m.t + G.ph); g.stroke();
  G.vis.forEach(function (s) {
    var v = valAt(s[S.metric], S.t); if (v == null) return;
    g.fillStyle = cssVar('--raised'); g.beginPath(); g.arc(x, G.Y(v), 6, 0, 6.2832); g.fill();
    g.fillStyle = seriesColor(s); g.beginPath(); g.arc(x, G.Y(v), 4, 0, 6.2832); g.fill();
  });
  if (S.hover != null) {
    var hx = Math.round(G.X(S.hover)) + 0.5;
    g.strokeStyle = cssVar('--muted'); g.lineWidth = 1; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(hx, G.m.t); g.lineTo(hx, G.m.t + G.ph); g.stroke(); g.setLineDash([]);
  }
  var tt = S.hover != null ? S.hover : S.t;
  D.phys.series.forEach(function (s) {
    var el = CH.keyEls[s.key]; if (!el) return;
    var v = valAt(s[S.metric], tt);
    el.textContent = v == null ? '无数据' : (Math.round(v * 10) / 10).toFixed(1) + ' 毫米';
  });
  $('keyhint').textContent = (CH.msg && Date.now() < CH.msgUntil ? CH.msg + ' ' : '') + (S.hover != null ? '鼠标所指时刻 ' : '当前时刻 ') + fmt(tt) + ' 的数值。实线是物体，虚线是夹爪控制点；点按钮可显示或隐藏。' + (D.phys.note || '');
}
function refreshChart() { if (D.phys) { buildBase(); drawChart(); } }
safe('高度曲线', function () {
  if (!D.phys || !D.phys.series || !D.phys.series.length) {
    $('chartbox').hidden = true; $('metrics').hidden = true;
    $('charthint').textContent = D.physMissing ? '没有物理记录文件（private-physics.jsonl.gz），无法画曲线。' : '物理记录里没有可画的数据。';
    return;
  }
  $('charthint').textContent = '横轴是视频时间，竖线是当前播放位置。数据是仿真器记录的真实位置，不是模型的估计。在图上点一下可跳到那个时刻。';
  var objs = D.phys.series.filter(function (s) { return s.kind === 'object'; }), grips = D.phys.series.filter(function (s) { return s.kind !== 'object'; });
  var many = objs.length > 6, free = [1, 2, 3, 4, 5, 6];
  var initial = objs.slice().sort(function (a, b) { return b.range - a.range; }).slice(0, 6).map(function (s) { return s.key; });
  objs.forEach(function (s) { if (!many || initial.indexOf(s.key) >= 0) { CH.vis[s.key] = true; CH.slots[s.key] = free.shift(); } });
  grips.forEach(function (s, i) { if (i < 2) { CH.vis[s.key] = true; CH.slots[s.key] = 7 + i; } });
  if (many) $('charthint').textContent += ' 物体多于 6 个：默认显示移动最多的 6 个，可在下方换成别的（最多同时 6 个物体）。';
  [['z', '高度 z（毫米）'], ['d', '水平移动（离起点，毫米）']].forEach(function (mm, i) {
    var b = h('button', { class: 'btn', type: 'button', role: 'radio', 'aria-checked': i ? 'false' : 'true', tabindex: i ? -1 : 0,
      onclick: function () {
        S.metric = mm[0];
        Array.prototype.forEach.call($('metrics').querySelectorAll('button'), function (x) { x.setAttribute('aria-checked', x === b ? 'true' : 'false'); x.tabIndex = x === b ? 0 : -1; });
        $('charttitle').textContent = mm[0] === 'z' ? '物体和夹爪的高度' : '物体和夹爪的水平移动';
        refreshChart();
      } }, mm[1]);
    $('metrics').appendChild(b);
  });
  radioKeys($('metrics'));
  function keySwatch(s, btn) {
    var old = btn.querySelector('svg'); if (old) old.remove();
    var ns = 'http://www.w3.org/2000/svg', svg = document.createElementNS(ns, 'svg'), ln = document.createElementNS(ns, 'line');
    svg.setAttribute('width', '24'); svg.setAttribute('height', '10'); svg.setAttribute('aria-hidden', 'true');
    ln.setAttribute('x1', '1'); ln.setAttribute('x2', '23'); ln.setAttribute('y1', '5'); ln.setAttribute('y2', '5');
    ln.setAttribute('stroke-width', '3'); ln.setAttribute('stroke-linecap', 'round');
    ln.setAttribute('stroke', CH.vis[s.key] ? 'var(--s' + CH.slots[s.key] + ')' : 'var(--unk)');
    if (s.kind !== 'object') ln.setAttribute('stroke-dasharray', '6 4');
    svg.appendChild(ln); btn.insertBefore(svg, btn.firstChild);
  }
  D.phys.series.forEach(function (s) {
    if (s.kind !== 'object' && CH.slots[s.key] == null) return;
    var val = h('span', { class: 'v' }), btn = h('button', { class: 'key', type: 'button', 'aria-pressed': CH.vis[s.key] ? 'true' : 'false',
      onclick: function () {
        if (CH.vis[s.key]) { CH.vis[s.key] = false; if (s.kind === 'object') { free.push(CH.slots[s.key]); free.sort(); delete CH.slots[s.key]; } }
        else {
          if (s.kind === 'object') {
            if (!free.length) { CH.msg = '最多同时显示 6 个物体，请先取消一个再选。'; CH.msgUntil = Date.now() + 5000; drawChart(); return; }
            CH.slots[s.key] = free.shift();
          }
          CH.vis[s.key] = true;
        }
        btn.setAttribute('aria-pressed', CH.vis[s.key] ? 'true' : 'false'); keySwatch(s, btn); refreshChart();
      } }, h('span', { text: s.label }), val);
    CH.keyEls[s.key] = val; keySwatch(s, btn);
    $('keys').appendChild(h('li', null, btn));
  });
  var cv = $('chart'), dragging = false;
  function tAt(ev) { var r = cv.getBoundingClientRect(), G = CH.geom; return G ? clamp((ev.clientX - r.left - G.m.l) / G.pw, 0, 1) * G.dur : 0; }
  cv.addEventListener('pointerdown', function (ev) { dragging = true; try { cv.setPointerCapture(ev.pointerId); } catch (e) {} seek(tAt(ev)); });
  cv.addEventListener('pointermove', function (ev) { if (dragging) seek(tAt(ev)); else if (ev.pointerType === 'mouse') { S.hover = tAt(ev); drawChart(); } });
  cv.addEventListener('pointerup', function () { dragging = false; });
  cv.addEventListener('pointercancel', function () { dragging = false; });
  cv.addEventListener('pointerleave', function () { if (S.hover != null) { S.hover = null; drawChart(); } });
});

/* ---------- footer ---------- */
safe('页脚', function () {
  if (D.journal) {
    $('journalbox').appendChild(h('details', { class: 'card' }, h('summary', { text: '模型自己写的抓取日志（grasp-journal.md）' }), h('pre', { class: 'journal', tabindex: '0', text: D.journal })));
  }
  var src = D.tl.source ? '动作与视频时间的对应来自：' + D.tl.source + (D.tl.approx ? '（估算，可能有偏差）' : '（按 25 帧/秒逐帧推算）') + '。' : '';
  $('foot').textContent = src + ' 奖励为原版 RoboDojo 奖励函数离线计算，非官方评测成绩。本页含仿真器内部状态，仅供人工复盘，不得提供给仍在实验中的模型。生成：'
    + ((D.gen && D.gen.tool) || '') + ' ' + ((D.gen && D.gen.version) || '') + ' · ' + ((D.gen && D.gen.time) || '');
});

/* ---------- layout plumbing & start ---------- */
function onResize() {
  var st = $('stage'), sticky = getComputedStyle(st).position === 'sticky';
  document.documentElement.style.setProperty('--stageH', (sticky ? st.offsetHeight : 0) + 'px');
  fitGlyphs(); placePlayhead(); refreshChart();
}
safe('启动', function () {
  if (window.ResizeObserver) { new ResizeObserver(onResize).observe($('chartbox')); new ResizeObserver(onResize).observe($('tlbar')); }
  window.addEventListener('resize', onResize);
  if (window.matchMedia) {
    var mq = window.matchMedia('(prefers-color-scheme: dark)');
    if (mq.addEventListener) mq.addEventListener('change', refreshChart); else if (mq.addListener) mq.addListener(refreshChart);
  }
  onResize();
  var first = 0;
  D.cams.some(function (c, i) { if (c.exists || c.alt) { first = i; return true; } return false; });
  if (D.cams.length) loadCam(first); else showMsg([h('p', { text: '没有视频信息。' })], false);
  renderTime(true);
});
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    sys.exit(main())
