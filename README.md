# Zoetic Robotic Harness (ZRH)

**English** · [简体中文](README.zh-CN.md) · [Releases](https://github.com/OctantLab/Zoetic-Robotic-Harness/releases)

Zoetic Robotic Harness lets you run language models on dual-arm manipulation tasks in RoboDojo. A model receives camera images and robot readings, calls tools to move the arms and grippers, and gets a record of what the robot actually did.

A gripper can finish closing while the object stays on the table. ZRH records the command, measured finger gap, camera observations, and the model’s own assessment so you can trace where the attempt went wrong.

## Choose a version

| Release | What it contains | M01 · Run management |
| --- | --- | --- |
| [v2.0.1](https://github.com/OctantLab/Zoetic-Robotic-Harness/releases/tag/v2.0.1) | The [Zoetic Python package](work/zoetic-v2/), shared workspace, and v0.6.1 source | [`python3 -m zoetic`](work/zoetic-v2/zoetic/__main__.py) from `work/zoetic-v2/` |
| [v0.6.1](https://github.com/OctantLab/Zoetic-Robotic-Harness/releases/tag/v0.6.1) | The [original harness](work/README.md), robot adapters, and replay tools | [`launch_formal.py`](work/ora-task-compat/robodojo_generic/launch_formal.py) |

Start with **v2.0.1** for new experiments. Keep the full directory tree. The v2 package uses storage utilities, robot geometry, and model adapters elsewhere in `work/`.

## Try a configuration without a simulator

On Linux with Git and Python 3.11, you can validate a sensor-only configuration without a GPU, simulator, or model credentials.

```bash
git clone https://github.com/OctantLab/Zoetic-Robotic-Harness.git
cd Zoetic-Robotic-Harness
(
  cd work/zoetic-v2
  python3 -B -m zoetic --version
  python3 -B -m zoetic run --task deposit_coin --mode formal --info-mode sensor_only --dry-run
)
```

Look for `ZRH v2.0.1` and a JSON object with `"dry_run": true`. Its `validated_config` field shows the resolved robot, layout, policy, and observation settings.

You can also inspect the v0.6.1 launcher from the repository root.

```bash
cat work/HARNESS_VERSION
python3 -B work/ora-task-compat/robodojo_generic/launch_formal.py --help
```

## Prepare for a simulation

The dry run checks configuration values only. Before running a task, set up the external dependencies below.

| Module | What to prepare |
| --- | --- |
| M10 · Simulation backend | Isaac Sim, RoboDojo, scene and robot assets, and an ORA checkout. See the [upstream revision and patches](work/ora-local/). |
| M13 · Audit and storage | A writable experiment volume. Set `ZRH_STORAGE_UUID` and `ZRH_STORAGE_MOUNT` outside Git and follow the [storage guide](work/STORAGE_AND_REPORTING_GUIDE.md). |
| M02 · Model access | A configured model driver and host credentials. The v2 [sandbox](work/zoetic-v2/zoetic/sandbox.py) expects Bubblewrap and the Python 3.11 environment under `ora-runtime/robodojo-runtime/`. |

The default DeepSeek and Gemini credential files are `~/.config/zrh/deepseek.md` and `~/.config/zrh/gemini.md`. Keep them outside the repository. For a v2 model run, use `--mode qualification` to generate a fresh record, then supply its path with `--qualification-proof` in `smoke` or `formal` mode.

The [v2 examples](work/zoetic-v2/README.md) and [v0.6.1 guide](work/README.md) cover setup and command-line options.

## Compare what the model can observe

In v2, `--info-mode` controls the information available to the model.

| Mode | Available information |
| --- | --- |
| `sensor_only` (default) | Head and wrist cameras, calibration, robot readings, and action feedback. Depth can be disabled. |
| `spatial_open` | Adds simulator queries for object poses and dimensions. |
| `full_feasibility` | Adds scene data, task source, and success conditions for feasibility studies. |

For a controlled comparison, keep the task, seed, layout, and model fixed and vary one setting. The [comparison checks](work/zoetic-v2/zoetic/protocol.py) help detect unintended differences between configurations.

## Inspect a v2 run

Open `replay.html` to follow the robot’s actions or `report.md` to read the findings. For comparisons across runs, use `summary.json`.

| Question | Evidence |
| --- | --- |
| What did the model see? | M04 · Observation publishing and M13 · Audit and storage link individual requests in [`run.db`](work/zoetic-v2/zoetic/storage.py) to observation files. |
| Did the arm reach its target? | M05 · Tools and M07 · Execution return an [action receipt](work/zoetic-v2/zoetic/protocol.py) with the stop reason, executed steps, and measured errors when available. |
| Did the task succeed? | M11 · Host evaluation and M14 · Replay and reporting [compare](work/zoetic-v2/zoetic/viewer.py) the original score, the result without the return-to-home requirement, physical checks, and the model’s self-assessment. |

## History and licensing

Use the release tags `v2.0.1` and `v0.6.1` to reproduce the published source snapshots. Branches under `v2/` and `v0/` retain the original development histories. The earlier tags `zoetic-v2.0.1` and `harness-v0.6.1` predate the packaging changes. If you have a checkout from before the history rewrite, clone this repository afresh.

The v2 package under `work/zoetic-v2/` includes its [Apache License 2.0](work/zoetic-v2/LICENSE) and [NOTICE](work/zoetic-v2/NOTICE). The v0.6.1 ORA patches are accompanied by the [upstream license](work/ora-local/UPSTREAM_LICENSE) and [upstream notice](work/ora-local/UPSTREAM_NOTICE). External dependencies retain their own licenses.
