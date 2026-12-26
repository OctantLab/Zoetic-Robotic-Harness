# Zoetic Robotic Harness v2.0.1

ZRH runs dual-arm manipulation tasks, compares model policies, and collects observations and action records for later analysis. Keep this package in `work/zoetic-v2/` alongside the [shared workspace](../README.md). Record the exact commit as well as the release number when reporting a run.

## Inspect a configuration

Run these commands from `work/zoetic-v2/`. The dry run validates the configuration and prints JSON without allocating a run directory or starting the simulator.

```bash
python3 -B -m zoetic --version
python3 -B -m zoetic run --task deposit_coin --mode formal --info-mode sensor_only --dry-run
```

## Architecture

| Module | Implementation and responsibilities |
| --- | --- |
| M01 Run management and M03 Coordination | [runner.py](zoetic/runner.py) schedules runs, executes tool calls in order, and writes eight-part experience records after each round. The comparison queue validates the suite and admits the next process when the previous one reaches `running`. |
| M02 Model access | [agent_host.py](zoetic/agent_host.py) and [prompts.py](zoetic/prompts.py) connect policy drivers and construct model inputs. The host records request tokens and model time (`model_own_s`) privately. |
| M04 Observations, M05 Tools and M08 Kinematics | [tools.py](zoetic/tools.py) publishes observations on demand and handles projection, table estimation, linear motion, and gripper commands. [kinematics.py](zoetic/kinematics.py) solves forward and inverse kinematics and checks clearance. |
| M10 Simulation and M11 Host evaluation | [sim_robodojo.py](zoetic/sim_robodojo.py) exposes the robot through `RobotBackend`. The host uses `SimInspector` for offline evaluation and keeps simulator object state out of sensor-only inputs. |
| M13 Audit and storage | [protocol.py](zoetic/protocol.py) defines immutable settings, action receipts, evaluation records, and comparison rules. [storage.py](zoetic/storage.py) checks the data mount, writes files atomically, and maintains a SQLite WAL database with a SHA-256 chain of requests. |
| M14 Replay and reporting | [viewer.py](zoetic/viewer.py) generates reports and replay pages. [The CLI](zoetic/__main__.py) exposes `run`, `verify-suite`, and `inspect-db`. |

## Choose the information available to the model

- `sensor_only` is the default. The model receives head and wrist RGB-D views, calibration, and robot readings. The observation identifies whether the table plane came from declared calibration or a depth estimate.
- `spatial_open` adds simulated object poses and sizes. Model runs enable spatial guidance automatically.
- `full_feasibility` adds scene information, task source, and success conditions for feasibility and asset checks.
- `--clean` omits handwritten operational advice. `--no-clean` restores it. Select tools separately.

A **task run** spans one complete attempt. A **round** covers observation, model response, and tool execution. A round can involve several **requests** to the model provider.

## Run examples

Prepare the [experiment volume](../STORAGE_AND_REPORTING_GUIDE.md), external simulation runtime, assets, and model credentials first. Qualification and model runs can use paid services. Set `sensor_proof` and `spatial_proof` to the absolute `qualification_proof` paths returned by their respective qualification commands.

```bash
# Host acceptance with no policy model
python3 -m zoetic run --task deposit_coin --mode acceptance

# Sensor-only qualification and a short run
python3 -m zoetic run --task deposit_coin --mode qualification --info-mode sensor_only --clean
python3 -m zoetic run --task deposit_coin --layout-id 33 --mode smoke --info-mode sensor_only --clean --qualification-proof "$sensor_proof" --max-rounds 5

# Qualification and a formal run with simulated object coordinates
python3 -m zoetic run --task deposit_coin --mode qualification --info-mode spatial_open --spatial-guidance first
python3 -m zoetic run --task deposit_coin --mode formal --info-mode spatial_open --eval-seed 0 --layout-id 33 --qualification-proof "$spatial_proof"
```

Formal and smoke runs start after the native scene, cameras, and robot initialize. The extra stability check is recorded as skipped with zero steps. Select `settle_check` or `acceptance` explicitly for the 500-step diagnostic.

## Compare and inspect runs

```bash
python3 -m zoetic verify-suite --suite-json suite.json --vary-axis info_mode
python3 -m zoetic inspect-db /path/to/run.db --section eval
```

When using `--config-json`, put all task settings in that file. Save the resolved configuration. Within one version, every task, seed, and layout combination needs the same set of values for the variable under study. Check independent repetitions separately.

For cross-version comparisons, use `--vary-axis route_skill` with a manifest containing `cells` and `runs`. Each cell specifies `task`, `eval_seed`, `layout_id`, and `replicate`. Each run specifies `replicate`, `arm`, and `run_dir`. The arms are `a_atomic` and `a_legacy_composite` for v0.6.1 and `b_atomic` for v2.0.1. The checker reads configurations, commits, and layout digests to establish comparability.

## Interpret results

The host writes `EvalReadout` at the end of a task run. Read `report.md` or `replay.html` for four complementary views.

1. Original score, reward, time limit, and unmet conditions.
2. The result after excluding `all_robot_back_to_origin` and the conditions that remain unmet.
3. Physical checks, including maximum mesh penetration in millimeters, open-gripper support ratio, and detailed findings. Insufficient evidence remains unknown.
4. The model’s completion claim and final self-check compared with the physical evidence.

## Request history and provider limits

With single-run memory enabled, the Responses gateway keeps one complete set of current RGB views and replaces older sets with read-only paths when it recognizes them. Completed-round `function_call_output` entries over 8,192 JSON bytes become references under `/public/history/` keyed by SHA-256. Current feedback and unrecognized images remain intact. After recognized context compression, the gateway tries to restore current camera images if none remain and size limits permit. Other drivers retain their original formats.

In `run.db`, `model_requests.req_blob` holds the sent payload. For rewritten requests, `request_context.original_blob` holds the original CLI payload. Join on `seq` and decompress with zlib. The report and `summary.json` include image counts, bytes, repetition, and cache usage. Repetition measures JSON bytes across prior attempts in the same process. It does not directly measure token or cost savings.

MiniMax subscription error `2056` ends the current policy loop and pauses new MiniMax calls. The shared hold file is `work/zrh-minimax-subscription/hold-2056.json` on the verified volume. An operator must confirm service recovery before archiving it. Interrupted runs remain recorded. ZRH does not automatically resume or purchase quota.

## License and origin

This directory is an independent implementation inspired by [ORA](https://github.com/hao-ai-lab/ORA) from UC San Diego’s Hao AI Lab. See the [Apache License 2.0](LICENSE) and [NOTICE](NOTICE).
