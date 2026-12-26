# Local vision policy for 27B-class models

**Status on 2026-11-09** · Seven CPU tests passed against a scripted service. Simulation and live model integration were still untested.

The prototype replaces the v0.3 sandboxed Codex policy with a local HTTP client and adds a skill layer above the existing tools. It reuses the simulator, observations, action channel, host recorder, offline evaluation, and run loop.

## Design rationale

A review of 154 Astra runs in the historical `generic/handoff-20261109/` archive informed these design choices. The right column describes intended behavior. It does not establish a performance improvement.

| Observation | Design response |
| --- | --- |
| Median input was 155K tokens per round. Repeated images and context accounted for about 80% in the original estimate. | Stateless calls with a roughly 3,700-character manual, a state card under 3,000 characters, and up to three images. |
| Grasping took three or four rounds. | `pick` localizes again, selects a reachable grasp, closes, tests a lift, and reports `grip_state` within one round. |
| 23–33% of rounds had no motion. A run used `reach_map` 15–37 times. | Allow up to six steps per round including read-only look, find, point, and note operations. Require a robot action at the end and omit `reach_map`. |
| Two tasks alone had 247 near-identical grasp retries. | Reject identical failed calls when the scene has stayed unchanged. After two consecutive failures on one object, the state card suggests a different arm or target. |
| Some objects fell in transit or were released 10–30 mm above support. | Slow loaded motion and use `place_and_release` to withhold release if the arm cannot reach the placement approach. |
| v0.2 lacked the home-position convention. | Retain the historical task protocol and allow one retry if `finish` detects a load, closed fingers, or an arm away from home. |
| B601 required repeated depth calculations. | `find` uses masks and depth to estimate center, size, top, and support height. `point` back-projects a pixel. |
| Deeply nested arguments and long replies | Offer 14 flat skills, short results, and optional JSON Schema decoding. An invalid reply consumes one step. |

Only a coarse `turn` skill handles reorientation. There are no dedicated pushing or pressing skills.

## Data boundary

The state card uses the current run’s public observations, robot state, measured skill results, and model notes. All object locations are estimates. The client accepts loopback endpoints, ignores environment proxies, and gives the model no tools for filesystem, network, or code execution. Requests are logged before transmission. Images are identified by public path and hash. Missing usage remains `null`. The manual excludes prior task results, seed-specific advice, and trajectory templates.

## Implementation

| Files | Role |
| --- | --- |
| `lp_skills.py`, `lp_ledger.py` | Skill definitions, validation, v0.3 mappings, results, ledger, and state card |
| `lp_policy.py`, `lp_client.py` | Multi-step loop with the `formal_cli.policy_call` signature and audited OpenAI-compatible requests |
| `lp_worker.py`, `lp_launch.py` | Reuse the formal worker with policy, fingerprint, and pool substitutions. The launcher changes the worker command. |
| `lp_preflight.py` | Check loopback, model listing, schema support, image input, and coordinates |
| `lp_samples.py` | Queue teacher corrections and export training rows |
| `lp_mock_server.py`, `test_lp.py` | Scripted service and CPU tests |
| `models/qwen-27b.json` | Example service settings with unverified port, model ID, and coordinate convention |

## Historical usage

From the repository root, run the CPU tests. The remaining commands assume a running local service, a configured Python environment, and output paths on the mounted experiment volume. The prototype uses an admission waiver because the three CLI proofs do not cover local policies.

```bash
ora-runtime/robodojo-runtime/env/bin/python -B work/ora-task-compat/local_policy/test_lp.py
cd work/ora-task-compat/local_policy
python3 lp_preflight.py models/qwen-27b.json "$OUTPUT_DIR"
python3 lp_launch.py --policy-model models/qwen-27b.json --mode formal --task stack_blocks --layout-id "$LAYOUT" --robot b601 --parallel --waive-admission
python3 lp_samples.py queue "$RUN_DIR"
```

Each run adds `local-policy/` with `model-calls/`, `samples.jsonl` (inputs, raw replies, acceptance), `skill-log.jsonl`, `notes.txt`, and `teacher-queue.jsonl`.

## Open work

- Validate `grasp_execute` receipts in a scripted simulation. The prototype infers rejection from lack of physics clock advancement.
- Check `strict` decoding with `anyOf` against a live server. Use `loose` if unsupported.
- Budget roughly 16 GiB for B601 with SAM3 and Contact-GraspNet plus 17–20 GiB for a 4-bit 27B model. Concurrent use exceeds 32 GiB. Consider lower precision or scheduling separately.
- Integrate preflight with admission and replace worker substitutions with a formal `--policy local` interface.
- Establish separate training and evaluation seed pools before interpreting training gains.
