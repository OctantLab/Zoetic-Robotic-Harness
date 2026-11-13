"""How often did the two arms' plans overlap in space in recorded runs, and how often did an action fail for it?

Usage: conflict_stats.py <generic records root> --out <directory> [--near 0.10,0.15,0.20]

Host-side offline statistics over finished task runs (no simulator, no model calls). Inputs per run: config.json (fixed
keys), public/history/round-*.json, public/observations/*/packet.json, receipts/action-*.json. Nothing named
'private-*' is opened and nothing here is written anywhere a model reads.

Two kinds of evidence, kept apart:
  A. The harness's own verdict. Before a move the harness screens the moving arm's links against the other arm
     (inter-arm screen, module M08). A receipt whose failure code contains 'inter_arm' is an action that was refused
     or cut short for that reason. This is a full-link check, made at the time.
  B. A geometric proxy computed here from measured gripper positions only (the links and elbows are NOT included, so
     it undercounts link-level closeness): how close the moving gripper's path came to the other gripper; and, for
     rounds in which the model moved both arms one after the other, how close the two paths of that round are — the
     cases that would need coordination if the two arms were moved at the same time or by two different executors.
"""
import json
import sys
from pathlib import Path

try: from . import replay, geometry
except ImportError: import replay, geometry

MOTION = ('move_pose', 'recover_motion')
MOVED_M = 0.01


def moved(receipt, arm):
    before, after = (receipt.get('before') or {}).get(arm), (receipt.get('after') or {}).get(arm)
    return bool(before and after) and geometry.distance(replay.position(before), replay.position(after)) >= MOVED_M


def run_stats(folder, near):
    run = replay.Run(folder)
    if not run.receipts: return None
    arms = sorted((run.receipts[0].get('before') or {}))
    out = {'run': f'{Path(folder).parent.name}/{Path(folder).name}', 'task': run.config.get('task'), 'robot': run.config.get('robot'),
           'model': run.config.get('policy_model'), 'harness_release': run.config.get('harness_release'),
           'information_mode': replay.information_mode(run.config), 'with_model': bool(run.rounds), 'arms': arms,
           'rounds': len(run.rounds), 'receipts': len(run.receipts)}
    if len(arms) < 2: return dict(out, dual_arm=False)
    motion = [r for r in run.receipts if r.get('action') in MOTION]
    single = [r for r in motion if len(r.get('target_arms') or []) == 1]
    both = [r for r in motion if len(r.get('target_arms') or []) == 2]
    inter = [r for r in run.receipts if 'inter_arm' in str(r.get('failure_code'))]
    # proxy 1: moving gripper path against the other (parked) gripper
    closest, by_outcome = [], {'reached': [], 'not_reached': []}
    for receipt in single:
        arm = receipt['target_arms'][0]; other = next(a for a in arms if a != arm)
        if not ((receipt.get('before') or {}).get(arm) and (receipt.get('after') or {}).get(arm) and (receipt.get('before') or {}).get(other)): continue
        gap = geometry.point_segment_distance(replay.position(receipt['before'][other]), replay.position(receipt['before'][arm]), replay.position(receipt['after'][arm]))
        closest.append(gap); by_outcome['reached' if receipt.get('execution_status') == 'reached' else 'not_reached'].append(gap)
    lock = [geometry.lockstep_distance(*(replay.position(receipt[when][arm]) for arm in arms for when in ('before', 'after'))) for receipt in both
            if all((receipt.get(when) or {}).get(arm) for arm in arms for when in ('before', 'after'))]
    # proxy 2: rounds in which the model's plan moved both arms; closeness of the two paths of that round
    plan, how = replay.assign_receipts(run) if run.rounds else ([], {})
    rounds_any = rounds_both = 0; round_gaps = []
    for calls in plan:
        receipts = [run.receipts[i] for call in calls for i in call]
        paths = {arm: replay.arm_path([r for r in receipts if r.get('action') in MOTION], arm) for arm in arms}
        active = [arm for arm in arms if len(paths[arm]) >= 2 and geometry.path_length(paths[arm]) >= MOVED_M]
        rounds_any += bool(active)
        if len(active) == 2:
            rounds_both += 1; round_gaps.append(geometry.path_distance(paths[arms[0]], paths[arms[1]]))
    # after an inter-arm refusal: does the same arm's next motion go through?
    after = {'next_same_arm_motion_reached': 0, 'next_same_arm_motion_not_reached': 0, 'no_later_motion_of_that_arm': 0}
    for receipt in inter:
        index = run.receipt_index[receipt['action_id']]; target = receipt.get('target_arms') or []
        later = next((r for r in run.receipts[index + 1:] if r.get('action') in MOTION and set(r.get('target_arms') or []) & set(target)), None)
        after['no_later_motion_of_that_arm' if later is None else 'next_same_arm_motion_reached' if later.get('execution_status') == 'reached'
              else 'next_same_arm_motion_not_reached'] += 1
    count = lambda values: {f'below_{limit:.2f}_m': sum(1 for v in values if v < limit) for limit in near}
    arm_moves = {arm: sum(1 for r in motion if arm in (r.get('target_arms') or []) and moved(r, arm)) for arm in arms}
    return dict(out, dual_arm=True, motion_actions=len(motion), single_arm_motions=len(single), two_arm_motions=len(both),
                moves_by_arm=arm_moves, both_arms_used=all(arm_moves.values()),
                inter_arm_refusals=len(inter), inter_arm_codes=sorted({str(r.get('failure_code')) for r in inter}), after_inter_arm_refusal=after,
                not_reached_motions=sum(1 for r in motion if r.get('execution_status') != 'reached'),
                single_arm_gap=dict(count(closest), n=len(closest)),
                single_arm_gap_by_outcome={key: dict(count(values), n=len(values)) for key, values in by_outcome.items()},
                two_arm_lockstep_gap=dict(count(lock), n=len(lock)),
                rounds_with_motion=rounds_any, rounds_moving_both_arms=rounds_both, round_path_gap=dict(count(round_gaps), n=len(round_gaps)),
                receipts_matched_to_rounds=how)


def total(rows, near):
    keys = [f'below_{limit:.2f}_m' for limit in near] + ['n']
    add = lambda field: {key: sum(row[field][key] for row in rows) for key in keys}
    by_outcome = {outcome: {key: sum(row['single_arm_gap_by_outcome'][outcome][key] for row in rows) for key in keys} for outcome in ('reached', 'not_reached')}
    codes, tasks = {}, {}
    for row in rows:
        for code in row['inter_arm_codes']: codes[code] = codes.get(code, 0) + 1
        if row['inter_arm_refusals']: tasks[row['task']] = tasks.get(row['task'], 0) + row['inter_arm_refusals']
    return {'runs': len(rows), 'rounds': sum(row['rounds'] for row in rows), 'receipts': sum(row['receipts'] for row in rows),
            'motion_actions': sum(row['motion_actions'] for row in rows), 'not_reached_motions': sum(row['not_reached_motions'] for row in rows),
            'runs_using_both_arms': sum(row['both_arms_used'] for row in rows),
            'single_arm_motions': sum(row['single_arm_motions'] for row in rows), 'two_arm_motions': sum(row['two_arm_motions'] for row in rows),
            'A_harness_inter_arm_refusals': {'actions': sum(row['inter_arm_refusals'] for row in rows), 'runs': sum(1 for row in rows if row['inter_arm_refusals']),
                                             'runs_by_code': codes, 'actions_by_task': tasks,
                                             'afterwards': {key: sum(row['after_inter_arm_refusal'][key] for row in rows) for key in rows[0]['after_inter_arm_refusal']} if rows else {}},
            'B_gripper_only_proxy': {'single_arm_motion_vs_parked_gripper': add('single_arm_gap'), 'same_by_outcome': by_outcome,
                                     'two_arm_motion_lockstep': add('two_arm_lockstep_gap'),
                                     'rounds_with_motion': sum(row['rounds_with_motion'] for row in rows),
                                     'rounds_moving_both_arms': sum(row['rounds_moving_both_arms'] for row in rows),
                                     'round_paths_of_the_two_arms': add('round_path_gap')}}


def main(argv):
    if len(argv) < 2 or '--out' not in argv: print(__doc__); return 2
    root, out = Path(argv[1]), Path(argv[argv.index('--out') + 1])
    near = [float(x) for x in (argv[argv.index('--near') + 1] if '--near' in argv else '0.10,0.15,0.20').split(',')]
    rows, skipped = [], []
    for config in sorted(root.glob('*/*/config.json')):
        try: row = run_stats(config.parent, near)
        except Exception as error: skipped.append({'run': str(config.parent.relative_to(root)), 'error': repr(error)[:200]}); continue
        if row: rows.append(row)
    dual = [row for row in rows if row.get('dual_arm')]
    groups = {'model_runs': [row for row in dual if row['with_model']], 'scripted_runs_without_model': [row for row in dual if not row['with_model']]}
    for robot in sorted({row['robot'] or 'unrecorded' for row in dual if row['with_model']}):
        groups[f'model_runs_{robot}'] = [row for row in dual if row['with_model'] and (row['robot'] or 'unrecorded') == robot]
    for mode in sorted({row['information_mode'] for row in dual if row['with_model']}):
        groups[f'model_runs_{mode}'] = [row for row in dual if row['with_model'] and row['information_mode'] == mode]
    summary = {'schema': 'zoetic.multiagent.conflict-stats.v0', 'root': str(root), 'near_m': near,
               'runs_with_receipts': len(rows), 'dual_arm_runs': len(dual), 'runs_skipped': skipped,
               'groups': {name: total(group, near) for name, group in groups.items() if group},
               'limits': ['B uses gripper positions only; arm links and elbows are not included, so link-level closeness is undercounted',
                          'B compares paths in space, not in time: the arms were moved one after the other in these runs',
                          'A counts actions refused or cut short, not tasks failed; whether a task failed because of it is not established here',
                          'a run directory with no public/history is counted as scripted (no model)']}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'conflict-stats.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    (out / 'conflict-stats-by-run.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    print(json.dumps({name: summary['groups'][name] for name in ('model_runs', 'scripted_runs_without_model') if name in summary['groups']}, ensure_ascii=False, indent=1))
    print('skipped', len(skipped))
    return 0


if __name__ == '__main__': sys.exit(main(sys.argv))
