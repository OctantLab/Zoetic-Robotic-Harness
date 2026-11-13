"""The board: an append-only log plus the current state computed from it.

Rules enforced on append (beyond schema.check): references must exist; a review must point at a proposal; only the
holder of the execution seat for an arm may write a claim or a world-changing proposal for that arm (other roles'
proposals are stored as alternatives, never executable); a superseded entry must exist and have the same kind and role.
"""
import json
from pathlib import Path

try: from . import schema, geometry
except ImportError: import schema, geometry

RECENT_RECEIPTS = 8


class Board:
    def __init__(self): self.log, self.by_id = [], {}

    def append(self, item):
        schema.check(item)
        for ref in item['basis']['entries']:
            if ref not in self.by_id: raise schema.Rejected(f'basis names an entry that is not on the board: {ref}')
        kind, role, body = item['kind'], item['author']['role'], item['body']
        if kind == 'review' and self.by_id[item['basis']['entries'][0]]['kind'] != 'proposal':
            raise schema.Rejected('a review must point at a proposal')
        if item.get('supersedes'):
            old = self.by_id.get(item['supersedes'])
            if old is None or old['kind'] != kind or old['author']['role'] != role:
                raise schema.Rejected('supersedes must name an earlier entry of the same kind by the same role')
        arms = body.get('arms') or ([item['subject']['arm']] if item['subject'].get('arm') else [])
        if kind in ('claim', 'proposal') and arms and role in schema.MODEL_ROLES:
            seats, me = self.seats(), (role, item['author'].get('instance'))
            executable = all(arm in seats and (seats[arm]['role'], seats[arm].get('instance')) == me for arm in arms)
            if kind == 'claim' and not executable: raise schema.Rejected(f'{role} does not hold the execution seat for {arms}')
            if kind == 'proposal': body['executable'] = executable
        item = dict(item, seq=len(self.log), id=f'bb-{len(self.log):06d}')
        self.log.append(item); self.by_id[item['id']] = item
        return item['id']

    def seats(self):
        """arm -> {'role', 'instance', 'since'} from control entries; the last grant or handover wins."""
        seats = {}
        for item in self.log:
            if item['kind'] != 'control': continue
            body = item['body']
            for arm in body.get('arms', []):
                if body['event'] == 'revoke': seats.pop(arm, None)
                else: seats[arm] = {'role': body['to_role'], 'instance': body.get('to_instance'), 'since': item['id']}
        return seats

    def state(self, round_index=None):
        """Current state. Every world-dependent item shown carries `stale`: written before the latest world change."""
        log = self.log
        mutation = max((item['written']['world_mutation'] for item in log), default=0)
        last_round = max((item['written']['round'] for item in log), default=0)
        superseded = {item['supersedes'] for item in log if item.get('supersedes')}
        done_actions = {item['body'].get('action_id') for item in log if item['kind'] == 'action_receipt'}
        reviews, answered, settled = {}, set(), set()
        for item in log:
            if item['kind'] == 'review': reviews.setdefault(item['basis']['entries'][0], []).append(item)
            if item['kind'] == 'answer': answered.update(item['basis']['entries'])
            if item['kind'] in ('decision', 'action_receipt', 'tool_result'): settled.update(item['basis']['entries'])
        live = [item for item in log if item['id'] not in superseded]
        show = lambda item: dict(brief(item), **({'stale': item['written']['world_mutation'] < mutation} if schema.KINDS[item['kind']] else {}))
        last = lambda kind: next((show(item) for item in reversed(live) if item['kind'] == kind), None)
        per = lambda kind, key: {key(item): show(item) for item in live if item['kind'] == kind}
        claims = [item for item in live if item['kind'] == 'claim' and claim_active(item, mutation, done_actions)]
        proposals = [dict(show(item), reviews=[{'id': r['id'], 'verdict': r['body']['verdict'], 'by': r['author']['role']}
                                               for r in reviews.get(item['id'], [])])
                     for item in live if item['kind'] == 'proposal' and item['id'] not in settled and item['written']['round'] == last_round]
        counts = {}
        for item in log: counts[item['kind']] = counts.get(item['kind'], 0) + 1
        state = {'schema': schema.STATE_SCHEMA, 'round': round_index,
                 'as_of': {'seq': len(log) - 1, 'world_mutation': mutation,
                           'sim_s': next((item['written'].get('sim_s') for item in reversed(log) if item['written'].get('sim_s') is not None), None)},
                 'latest_observation': last('observation'), 'robot': per('robot_state', lambda item: item['subject']['arm']),
                 'seats': self.seats(), 'intents': per('intent', lambda item: item['author']['role']),
                 'pending_proposals': proposals, 'active_claims': [show(item) for item in claims],
                 'claim_conflicts': claim_conflicts(claims),
                 'estimates': [show(item) for item in live if item['kind'] in ('estimate', 'assessment')],
                 'open_questions': [show(item) for item in live if item['kind'] == 'question' and item['id'] not in answered],
                 'recent_receipts': [show(item) for item in live if item['kind'] == 'action_receipt'][-RECENT_RECEIPTS:],
                 'spatial': last('spatial'), 'entries_by_kind': counts}
        shown = list(state['intents'].values()) + proposals + state['estimates'] + ([state['spatial']] if state['spatial'] else [])
        state['stale'] = [item['id'] for item in shown if item.get('stale')]
        return state

    def write(self, path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in self.log))


def brief(item):
    return {'id': item['id'], 'kind': item['kind'], 'by': item['author']['role'], 'round': item['written']['round'],
            'world_mutation': item['written']['world_mutation'], 'arm': item['subject'].get('arm'),
            'confidence': item['confidence']['level'], 'ref': item.get('ref'), 'body': item['body']}


def claim_active(item, mutation, done_actions):
    valid = item['valid']
    if valid['until'] == 'action': return valid['value'] not in done_actions
    if valid['until'] == 'world_mutation': return mutation < valid['value']
    return True


def claim_conflicts(claims):
    """Pairs of active exclusive claims by different holders on the same resource, or with regions closer than the two radii."""
    found = []
    for i, a in enumerate(claims):
        for b in claims[i + 1:]:
            same_holder = (a['author']['role'], a['author'].get('instance')) == (b['author']['role'], b['author'].get('instance'))
            if same_holder or 'shared' in (a['body']['mode'], b['body']['mode']): continue
            if a['body']['resource'] == b['body']['resource']:
                found.append({'entries': [a['id'], b['id']], 'reason': 'same_resource', 'resource': a['body']['resource']}); continue
            ra, rb = a['body'].get('region'), b['body'].get('region')
            if ra and rb and ra.get('frame') == rb.get('frame'):
                gap = geometry.path_distance(ra['path'], rb['path']) - ra['radius_m'] - rb['radius_m']
                if gap < 0: found.append({'entries': [a['id'], b['id']], 'reason': 'regions_overlap', 'gap_m': round(gap, 4)})
    return found
