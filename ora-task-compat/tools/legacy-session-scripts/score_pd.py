import json, glob, os
from collections import Counter

BASE = '/srv/zrh/.isaac-test-data/work/ora-task-compat/generic/delivery-rescore-20261108'
TL = BASE + '/timelines'
OUT = BASE + '/scores'

READONLY_ALWAYS_WASTED = {'action_query', 'artifact_read'}
OK_STATUS = {'reached', 'completed'}
NONFAIL_FAILURES = {'gripper_stalled_before_target', 'gripper_not_reached'}


def is_physical(t):
    return 'status' in t or t['tool'] == 'grasp_execute'


def failed(t):
    if t['tool'] == 'grasp_execute' and 'status' not in t:
        return True  # refused by clearance gate
    st = t.get('status')
    if st in OK_STATUS:
        return False
    if t.get('failure') in NONFAIL_FAILURES:
        return False
    return st is not None


def sig(t):
    return t['tool']


def classify(d, ov, default_phys):
    """ov: dict key 'R.i' or 'R.tool' -> category; default_phys: category for ok physical actions."""
    res = []
    seg_seen = {}  # tool -> round first seen in current state segment
    last_ro_tool = None
    gripper_seen_in_round = Counter()
    for r in d['rounds']:
        R = r['round']
        for i, t in enumerate(r.get('tools', [])):
            tool = t['tool']
            key_i, key_t = f'{R}.{i}', f'{R}.{tool}'
            fail = is_physical(t) and failed(t)
            if key_i in ov:
                cat = ov[key_i]
            elif key_t in ov:
                cat = ov[key_t]
            elif tool == 'finish_episode':
                cat = 'support'
            elif not is_physical(t):
                if tool in READONLY_ALWAYS_WASTED:
                    cat = 'wasted'
                elif tool == 'observe' and last_ro_tool == 'observe':
                    cat = 'wasted'
                elif tool in seg_seen and seg_seen[tool] < R:
                    cat = 'wasted'  # same query repeated in a later round with no state change
                else:
                    cat = 'support'
            elif fail:
                cat = 'wasted'
            elif tool == 'wait_ticks':
                cat = 'wasted'
            elif tool == 'set_gripper' and gripper_seen_in_round[(R, json.dumps(t.get('args')))] > 0:
                cat = 'wasted'
            else:
                cat = default_phys
            if tool == 'set_gripper':
                gripper_seen_in_round[(R, json.dumps(t.get('args')))] += 1
            # state segment bookkeeping
            if is_physical(t) and not fail:
                seg_seen = {}
                last_ro_tool = None
            elif not is_physical(t):
                seg_seen.setdefault(tool, R)
                last_ro_tool = tool
            res.append(dict(round=R, idx=i, tool=tool, cat=cat, failed=fail))
    return res


def summarize(d, res, wasted_reasons, harmful_reasons):
    acts = Counter(x['cat'] for x in res)
    nfail = sum(1 for x in res if x['failed'])
    rounds_np = sum(1 for r in d['rounds'] if not any(('status' in t) for t in r.get('tools', [])))
    wex = []
    for x in res:
        if x['cat'] == 'wasted':
            k = f"{x['round']}.{x['idx']}"
            reason = wasted_reasons.get(k) or wasted_reasons.get(f"{x['round']}.{x['tool']}")
            if reason is None:
                if x['failed']:
                    t = d['rounds'][[rr['round'] for rr in d['rounds']].index(x['round'])]['tools'][x['idx']]
                    reason = f"failed: {t.get('status')} {t.get('failure') or ''}".strip()
                elif x['tool'] in READONLY_ALWAYS_WASTED:
                    reason = 're-query of an action result already returned'
                elif x['tool'] == 'wait_ticks':
                    reason = 'idle wait with no task need (state check could ride on next action)'
                elif x['tool'] == 'observe':
                    reason = 'observe right after observe'
                elif x['tool'] == 'set_gripper':
                    reason = 'duplicate gripper command in same round, no effect'
                else:
                    reason = 'same query repeated with no state change since last call'
            wex.append(dict(round=x['round'], tool=x['tool'], reason=reason))
    hex_ = [dict(round=x['round'], tool=x['tool'], reason=harmful_reasons.get(f"{x['round']}.{x['tool']}", harmful_reasons.get(f"{x['round']}.{x['idx']}", 'made state worse')))
            for x in res if x['cat'] == 'harmful']
    return dict(total=len(res), productive=acts['productive'], support=acts['support'], wasted=acts['wasted'],
                harmful=acts['harmful'], failed=nfail), dict(total=len(d['rounds']), no_physical_action=rounds_np), wex, hex_


def compress_examples(wex, n=12):
    # keep distinct reasons first, then fill
    out, seen = [], set()
    for w in wex:
        k = (w['tool'], w['reason'][:40])
        if k not in seen:
            out.append(w); seen.add(k)
    for w in wex:
        if len(out) >= n:
            break
        if w not in out:
            out.append(w)
    return sorted(out[:n], key=lambda w: w['round'])


def write(cfg):
    f = f"{TL}/{cfg['config']}__{cfg['task']}__s{cfg['seed']}.json"
    d = json.load(open(f))
    res = classify(d, cfg.get('ov', {}), cfg.get('default_phys', 'productive'))
    actions, rounds, wex, hex_ = summarize(d, res, cfg.get('wreason', {}), cfg.get('hreason', {}))
    ms = cfg['milestones']
    prog = round(sum(m['weight'] * m['award'] for m in ms), 1)
    out = dict(config=d['config'], task=d['task'], seed=d['seed'], run=d['run'], milestones=ms,
               progress_score=prog, own_success=cfg['own_success'], near_success=prog >= 80,
               actions=actions, rounds=rounds, wasted_examples=compress_examples(wex),
               harmful_examples=hex_, key_failure=cfg['key_failure'], notes=cfg['notes'])
    os.makedirs(OUT, exist_ok=True)
    p = f"{OUT}/{d['config']}__{d['task']}__s{d['seed']}.json"
    json.dump(out, open(p, 'w'), ensure_ascii=False, indent=1)
    return out
