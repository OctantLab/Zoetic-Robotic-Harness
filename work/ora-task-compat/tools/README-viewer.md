# View generic harness runs in the local ORA viewer

M14 Replay and reporting · `ora_viewer_export.py` creates a derived view of a `robodojo_generic` run. It leaves the original run and ORA source untouched, writes no `seal.json`, and keeps `official_success` at `null`.

## Export and open

The examples assume an ORA checkout and an experiment volume containing the runs. Substitute your run directories or set `MANIFEST` to a local manifest.

```bash
cd "$(git rev-parse --show-toplevel)"
G=.isaac-test-data/work/ora-task-compat/generic
python3 work/ora-task-compat/tools/ora_viewer_export.py \
    "$G/deposit_coin/formal-c4a33c1f" "$G/push_T/formal-66698b46"

# Alternative batch export
python3 work/ora-task-compat/tools/ora_viewer_export.py --manifest "$MANIFEST"

cd ORA && .venv/bin/python -m viewer.app \
    --outputs-root ../.isaac-test-data/work/ora-task-compat/_viewer-export \
    --host 127.0.0.1 --port 5012
```

Open [All](http://127.0.0.1:5012/?view=all) or [Behavioral](http://127.0.0.1:5012/?view=attempts). Press Ctrl-C to stop.

- The manifest maps each configuration name to an array of records with `task`, `seed`, and `run`. Runs live under `<generic>/<task>/<run>`. Use `--only-config NAME`, `--limit N`, or `--experiment NAME` to filter or group exports. The default experiment for direct export is `generic-harness`.
- Output goes to `<workspace>/<experiment-or-config>/runs/<run_id>/` under the mounted volume. IDs use `<task>-s<seed>-<formal-id>` and append `.<experiment>` when needed for uniqueness.
- Repeated exports replace only their own directories marked by `export-manifest.json`. With ORA’s interpreter, `--verify-with-viewer` exercises registry, trajectory compilation, and timeline generation. Add `--verify-http` to check pages using Flask’s test client without starting a server.

## Why runs appear as attempts

The Formal tab requires a seal and a valid evaluation. These exports are unsealed behavioral attempts. The unofficial `original_reward` and `final_condition` fields come from the harness’s offline RoboDojo readout.

| Viewer field | Source |
| --- | --- |
| Step | One round from `calls/NNN.json` and `public/history/round-NNNN.json` |
| Policy-visible image | Current public `public/observations/<obs>/<cam>/rgb.jpg` at call start |
| Tool images | New camera views after actions or observations and perception `public_previews` in WebP |
| Model response | Observation, judgment, uncertainty, information needed, next action, verification, and previous result. Text after `export context` is exporter metadata. |
| Tool cards | Recorded arguments and results |
| Runtime action and receipt | First physical action and `receipts/action-NNNN.json`, falling back to action results. Other actions remain in tool cards and the footnote. |
| Usage and latency | Provider usage and `call_timing` aggregated in `runtime-metrics.json`. Missing token counts stay null. |
| Source | First 12 characters of the SHA-256 of `source-fingerprint.json` |

`generic-policy-state/` copies the original state with repaired RGB paths. The viewer reads the synthesized per-round `policy-state/`. The public packet sequence identifies the corresponding step.

## Limitations

- The native video player may return 503. Use `/artifact/<run_id>/review-video/head-motion-only.mp4` for the linked review video.
- `unpriced_model` indicates missing prices. The costs page covers LIBERO only. The Composition page describes ORA policies.
- Public images show what the model could access. Actual reads are unknown. Runs without published observations have no images.
- Interrupted runs appear as `incomplete`, `faulted`, or `stopped`. Missing final history is reconstructed where possible from `private-tool-events.jsonl`. Missing results appear as `result_not_recorded`.
- If timestamps are absent, the exporter assigns successive 1 ms offsets after the call. `unix_s_basis` identifies these placeholders.
- **Do not edit exported files in place.** Images, receipts, video, and `source/` may share inodes with the original. Deleting originals leaves those blocks allocated. Cross-filesystem exports copy automatically. Use `--copy` to force copies.
