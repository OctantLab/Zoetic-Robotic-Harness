# Harness operations tools

These commands document the v0.3 workflow. Run them from the repository root. Use `python3 work/isaac_storage.py` to check the mounted data container first. Keep queue state and logs under `.isaac-test-data/work/ora-task-compat/_ops/`.

```bash
PY=ora-runtime/robodojo-runtime/env/bin/python
TOOLS=work/ora-task-compat/tools
```

| Tool | Purpose and usage |
| --- | --- |
| `queue_runner.py` | Run `$PY "$TOOLS/queue_runner.py" NAME` with one `<task> <seed> [launcher options]` per line in `_ops/NAME.queue.txt`. Robot profiles determine concurrency and GPU memory. Insufficient memory blocks launch. Two consecutive early failures within five minutes stop the queue. |
| `finalize_runs.sh` | Render and verify video, remove eligible motion frames, generate replay, finalize storage, and optionally slim records. Options include `--once`, `--since '2026-11-09 00:00'`, and `--tier keep` or `--tier lean`. |
| `render_review_video.py` | Pass a run directory to render three motion-only H.265 views at 25 fps and 1× simulation speed. |
| `run_replay.py` | Pass a run directory and optionally `--alt-video-dir DIR` for H.264 copies. Generates `replay.html` with video, decisions, action outcomes, and height plots. |
| `ora_viewer_export.py` | [Export runs to the ORA viewer](README-viewer.md). |
| `slim_run.py` | Pass one or more completed run directories. Choose `--tier lossless` or `--tier lean`. Review the plan before `--apply`. Lean mode retains reports, video, and text only and requires explicit approval. |
| `delete_motion_frames.py` | Called by finalization to delete original motion frames after video checks. Review the [retention policy](../../STORAGE_AND_REPORTING_GUIDE.md) first. |

## Historical acceptance and test commands

The host-only acceptance example opens simulator coordinates and waives admission. Keep these results separate from policy evaluations.

```bash
"$PY" work/ora-task-compat/robodojo_generic/launch_formal.py --mode acceptance --task "$TASK" --layout-id "$LAYOUT" --robot "$ROBOT" --privileged-scene-info --model-backends disabled --reach-map --parallel --waive-admission
"$PY" work/ora-task-compat/robodojo_generic/test_composite.py
```

Archived v0.2 `legacy-session-scripts/` use obsolete paths. Treat them as historical references.
