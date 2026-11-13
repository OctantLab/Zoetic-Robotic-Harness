# Shared information board — read-only replay prototype

Research prototype for "several models read one shared record and manage one or more robots" (modules M03 coordination,
M13 audit; branch `multiagent-blackboard`, not merged, not wired into the harness). Pure Python; no simulator, no model
calls. Design note: `collab/notes/20261113-claude-多模型共享信息-研究.md`.

| File | What it is |
|---|---|
| `schema.py` | Entry format (`zoetic.blackboard.entry.v0`), the 16 kinds, and the table of which role may write which kind |
| `board.py` | Append-only log, the rules checked on append (seats, references, reviews), and the state computed from the log |
| `geometry.py` | Segment / path distances |
| `replay.py` | One finished task run -> `events.jsonl`, `snapshots/round-NNNN.json`, `replay-summary.json` |
| `replay_all.py` | Replays every recorded model run and totals the results |
| `conflict_stats.py` | Two-arm occupancy statistics over recorded runs |
| `test_blackboard.py` | 12 offline tests: `python3 -m unittest test_blackboard` (run inside this folder) |

    python3 replay.py <run dir> --out <Test container>/work/ora-task-compat/_ops/multiagent/<name>
    python3 replay_all.py <generic root> --out <...>/_ops/multiagent/replay-<date>/all
    python3 conflict_stats.py <generic root> --out <...>/_ops/multiagent/conflict-stats-<date>

What is and is not shown by this prototype:

- Reads only `config.json` (a fixed list of keys), `public/history/`, `public/observations/*/packet.json`, `receipts/` and,
  when present, `ledger/round-*.json`. Any path with a component starting `private-` is refused (`replay.public`).
- The recorded runs have one model. It is replayed as the role `executor` holding every seat. The other four roles
  exist only in the permission table and the tests; no model has ever written to a board.
- Occupancy claims are derived after the fact from measured gripper motion (`derived_in_replay`), with a placeholder
  radius of 0.08 m; arm links are not included.
- A receipt is attached to a round by the action ids and observation capture times in that round's tool results. On the
  257 recorded model runs: 8,499 of 8,515 by a call's own result, 12 by the next round's starting observation, 4 unplaced.
- `conflict_stats.py` part B is a gripper-only proxy and compares paths in space, not time.
- Not done: live writing during a run, concurrent writers, any model role, any link to `spatial/scene_space`.
