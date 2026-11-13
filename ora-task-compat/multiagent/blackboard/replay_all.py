"""Replay every recorded model run into a board and total the results (robustness check of replay.py; host side).

Usage: replay_all.py <generic records root> --out <directory> [--keep N]     N = how many full boards to write (default 0)
"""
import json
import sys
from pathlib import Path

try: from . import replay
except ImportError: import replay


def main(argv):
    if len(argv) < 2 or '--out' not in argv: print(__doc__); return 2
    root, out = Path(argv[1]), Path(argv[argv.index('--out') + 1])
    keep = int(argv[argv.index('--keep') + 1]) if '--keep' in argv else 0
    rows, errors, totals, ages, call_ages, known_by, failures, snapshot_bytes = [], [], {}, {}, {}, {}, {}, []
    for config in sorted(root.glob('*/*/config.json')):
        folder = config.parent
        if not list((folder / 'public' / 'history').glob('round-*.json')): continue
        name = f'{folder.parent.name}__{folder.name}'
        try: board, summary = replay.replay(folder, out / 'boards' / name if len(rows) < keep else None, 'all')
        except Exception as error: errors.append({'run': name, 'error': repr(error)[:300]}); continue
        for key, value in summary['entries_by_kind'].items(): totals[key] = totals.get(key, 0) + value
        for target, source in ((ages, 'at_action_start'), (call_ages, 'at_tool_call_start')):
            for key, value in summary['information_age'][source].items(): target[key] = target.get(key, 0) + value
        for item in summary['per_round']: known_by[item['observation_known_by']] = known_by.get(item['observation_known_by'], 0) + 1
        for item in summary['actions_not_reached']:
            key = f"{item['tool']}|{item['failure_code']}"; failures[key] = failures.get(key, 0) + 1
        snapshot_bytes.append(len(json.dumps(board.state(), ensure_ascii=False)))
        rows.append({'run': name, 'rounds': summary['rounds'], 'receipts': summary['receipts'], 'entries': summary['entries'],
                     'matched': summary['receipts_matched_to_rounds'], 'not_reached': len(summary['actions_not_reached']),
                     'information_mode': summary['information_mode'], 'model': summary['config'].get('policy_model')})
    snapshot_bytes.sort()
    matched = {}
    for row in rows:
        for key, value in row['matched'].items(): matched[key] = matched.get(key, 0) + value
    result = {'schema': 'zoetic.blackboard.replay-all.v0', 'runs_replayed': len(rows), 'runs_failed': errors,
              'rounds': sum(row['rounds'] for row in rows), 'receipts': sum(row['receipts'] for row in rows),
              'entries': sum(row['entries'] for row in rows), 'entries_by_kind': totals, 'receipts_matched_to_rounds': matched,
              'round_observation_known_by': known_by,
              'information_age': {'unit': 'world changes since the observation the round was decided on', 'at_tool_call_start': call_ages, 'at_action_start': ages},
              'actions_not_reached_by_tool_and_code': dict(sorted(failures.items(), key=lambda item: -item[1])),
              'final_state_bytes': {'median': snapshot_bytes[len(snapshot_bytes) // 2] if snapshot_bytes else None, 'max': snapshot_bytes[-1] if snapshot_bytes else None}}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'replay-all.json').write_text(json.dumps(result, ensure_ascii=False, indent=1))
    (out / 'replay-all-by-run.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    print(json.dumps({key: value for key, value in result.items() if key != 'actions_not_reached_by_tool_and_code'}, ensure_ascii=False, indent=1))
    print(json.dumps(dict(list(result['actions_not_reached_by_tool_and_code'].items())[:25]), ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__': sys.exit(main(sys.argv))
