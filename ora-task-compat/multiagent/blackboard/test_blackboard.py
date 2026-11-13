"""Offline tests of the shared information board prototype. Run: python3 -m unittest test_blackboard (in this folder)."""
import json
import tempfile
import unittest
from pathlib import Path

import board as boards
import geometry
import replay
import schema

W = lambda round_index=0, mutation=0: {'round': round_index, 'world_mutation': mutation, 'sim_s': None, 'wall_unix_s': None}
POSE = lambda x, y, z: {'pose_xyz_xyzw': [x, y, z, 0, 0, 0, 1], 'pose_frame': 'world', 'gripper': 1.0, 'arm_joint_qpos': [0.0] * 6}


def seated(arms_to=(('left', 'executor', 'L'), ('right', 'executor', 'R'))):
    board = boards.Board()
    for arm, role, instance in arms_to:
        board.append(schema.entry('control', 'host.arbiter', W(), {'event': 'grant', 'arms': [arm], 'to_role': role, 'to_instance': instance}))
    board.append(schema.entry('observation', 'host.observation', W(), {'observation_id': 'obs-1'}, observations=['obs-1'], confidence='measured'))
    return board


class Rules(unittest.TestCase):
    def test_role_may_only_write_its_kinds(self):
        board = seated()
        with self.assertRaises(schema.Rejected):
            board.append(schema.entry('action_receipt', 'executor', W(), {'action_id': 'a'}, instance='L'))
        with self.assertRaises(schema.Rejected):
            board.append(schema.entry('proposal', 'safety_reviewer', W(), {'tool': 'move_pose'}, observations=['obs-1']))

    def test_world_dependent_entry_needs_a_basis(self):
        with self.assertRaises(schema.Rejected):
            seated().append(schema.entry('intent', 'executor', W(), {'next_action': 'x'}, instance='L'))

    def test_model_cannot_call_its_output_measured(self):
        with self.assertRaises(schema.Rejected):
            seated().append(schema.entry('estimate', 'data_completer', W(), {'width_m': 0.02}, observations=['obs-1'], confidence='measured'))

    def test_private_reference_refused(self):
        with self.assertRaises(schema.Rejected):
            seated().append(schema.entry('note', 'host.arbiter', W(), {}, ref='private-physics.jsonl.gz'))
        with self.assertRaises(PermissionError): replay.public('/run/x/private-tool-calls.jsonl')

    def test_only_seat_holder_claims_and_others_proposals_are_not_executable(self):
        board = seated()
        mine = board.append(schema.entry('proposal', 'executor', W(), {'tool': 'move_pose', 'arms': ['left']}, observations=['obs-1'], arm='left', instance='L'))
        other = board.append(schema.entry('proposal', 'alternative_planner', W(), {'tool': 'move_pose', 'arms': ['left']}, observations=['obs-1'], arm='left', instance='P'))
        self.assertTrue(board.by_id[mine]['body']['executable']); self.assertFalse(board.by_id[other]['body']['executable'])
        with self.assertRaises(schema.Rejected):   # the right-arm executor may not claim the left arm
            board.append(schema.entry('claim', 'executor', W(), {'resource': 'arm:left', 'mode': 'exclusive'}, entries=[mine], arm='left', instance='R'))

    def test_review_points_at_a_proposal_and_shows_in_state(self):
        board = seated()
        proposal = board.append(schema.entry('proposal', 'executor', W(), {'tool': 'move_pose', 'arms': ['left']}, observations=['obs-1'], arm='left', instance='L'))
        with self.assertRaises(schema.Rejected):
            board.append(schema.entry('review', 'safety_reviewer', W(), {'verdict': 'veto'}, entries=['bb-000000']))
        board.append(schema.entry('review', 'safety_reviewer', W(), {'verdict': 'veto', 'reason': 'path crosses the other arm'}, entries=[proposal]))
        pending = board.state()['pending_proposals']
        self.assertEqual([r['verdict'] for r in pending[0]['reviews']], ['veto'])

    def test_handover_moves_the_seat(self):
        board = seated()
        board.append(schema.entry('control', 'host.arbiter', W(), {'event': 'handover', 'arms': ['left'], 'to_role': 'alternative_planner', 'to_instance': 'P'}))
        self.assertEqual(board.seats()['left']['role'], 'alternative_planner')
        board.append(schema.entry('control', 'host.arbiter', W(), {'event': 'revoke', 'arms': ['left']}))
        self.assertNotIn('left', board.seats())

    def test_claim_conflict_between_two_executors_and_release_on_receipt(self):
        board = seated()
        region = lambda path: {'frame': 'world', 'path': path, 'radius_m': 0.08}
        left = board.append(schema.entry('proposal', 'executor', W(), {'tool': 'move_pose', 'arms': ['left']}, observations=['obs-1'], arm='left', instance='L'))
        right = board.append(schema.entry('proposal', 'executor', W(), {'tool': 'move_pose', 'arms': ['right']}, observations=['obs-1'], arm='right', instance='R'))
        board.append(schema.entry('claim', 'executor', W(), {'resource': 'arm:left', 'mode': 'exclusive', 'region': region([[-0.2, 0, 1], [0.0, 0, 1]])},
                                  entries=[left], arm='left', instance='L', until='action', until_value='action-L'))
        board.append(schema.entry('claim', 'executor', W(), {'resource': 'arm:right', 'mode': 'exclusive', 'region': region([[0.2, 0, 1], [0.05, 0, 1]])},
                                  entries=[right], arm='right', instance='R', until='action', until_value='action-R'))
        conflicts = board.state()['claim_conflicts']
        self.assertEqual(len(conflicts), 1); self.assertEqual(conflicts[0]['reason'], 'regions_overlap')
        board.append(schema.entry('action_receipt', 'host.execution', W(0, 1), {'action_id': 'action-L'}, actions=['action-L'], entries=[left], confidence='measured'))
        state = board.state()
        self.assertEqual(state['claim_conflicts'], []); self.assertEqual(len(state['active_claims']), 1)

    def test_staleness_follows_world_changes(self):
        board = seated()
        intent = board.append(schema.entry('intent', 'executor', W(), {'next_action': 'x'}, observations=['obs-1'], instance='L'))
        self.assertEqual(board.state()['stale'], [])
        board.append(schema.entry('action_receipt', 'host.execution', W(0, 1), {'action_id': 'a'}, actions=['a'], confidence='measured'))
        self.assertEqual(board.state()['stale'], [intent])

    def test_log_is_append_only_and_supersede_checks_author(self):
        board = seated()
        first = board.append(schema.entry('estimate', 'data_completer', W(), {'width_m': 0.02}, observations=['obs-1'], confidence='estimated'))
        with self.assertRaises(schema.Rejected):
            board.append(schema.entry('assessment', 'second_view', W(), {}, observations=['obs-1'], supersedes=first))
        board.append(schema.entry('estimate', 'data_completer', W(), {'width_m': 0.021}, observations=['obs-1'], confidence='estimated', supersedes=first))
        self.assertEqual([item['body']['width_m'] for item in board.state()['estimates']], [0.021])
        self.assertEqual([item['seq'] for item in board.log], list(range(len(board.log))))


class Geometry(unittest.TestCase):
    def test_segment_distances(self):
        self.assertAlmostEqual(geometry.segment_distance((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)), 1.0)
        self.assertAlmostEqual(geometry.segment_distance((0, 0, 0), (1, 0, 0), (0.5, -1, 0.3), (0.5, 1, 0.3)), 0.3)
        self.assertAlmostEqual(geometry.segment_distance((0, 0, 0), (0, 0, 0), (3, 4, 0), (3, 4, 0)), 5.0)
        self.assertAlmostEqual(geometry.point_segment_distance((2, 1, 0), (0, 0, 0), (1, 0, 0)), 2 ** 0.5)
        self.assertAlmostEqual(geometry.lockstep_distance((0, 0, 0), (1, 0, 0), (1, 0, 0), (0, 0, 0)), 0.0)   # they swap places
        self.assertAlmostEqual(geometry.path_distance([(0, 0, 0)], [(0, 2, 0), (5, 2, 0)]), 2.0)


class Replay(unittest.TestCase):
    def make_run(self, folder):
        folder = Path(folder)
        receipts = [
            {'action_id': 'action-' + 'a' * 32, 'action': 'move_pose', 'target_arms': ['left'], 'execution_status': 'reached', 'finished_unix_s': 10.0,
             'before': {'left': POSE(-0.3, 0, 1), 'right': POSE(0.3, 0, 1)}, 'after': {'left': POSE(-0.1, 0, 1), 'right': POSE(0.3, 0, 1)}},
            {'action_id': 'action-' + 'b' * 32, 'action': 'move_pose', 'target_arms': ['right'], 'execution_status': 'planner_failed', 'failure_code': 'inter_arm_collision:move',
             'finished_unix_s': 20.0, 'before': {'left': POSE(-0.1, 0, 1), 'right': POSE(0.3, 0, 1)}, 'after': {'left': POSE(-0.1, 0, 1), 'right': POSE(0.3, 0, 1)}}]
        packets = [('obs-' + '0' * 16, 0, 1.0, None), ('obs-' + '1' * 16, 1, 11.0, receipts[0]['action_id']), ('obs-' + '2' * 16, 2, 21.0, None)]
        for index, receipt in enumerate(receipts):
            path = folder / 'receipts' / f'action-{index:04d}.json'; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(receipt))
        for obs, sequence, captured, action in packets:
            path = folder / 'public' / 'observations' / obs / 'packet.json'; path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({'observation_id': obs, 'sequence': sequence, 'captured_unix_s': captured, 'simulation_seconds': captured / 10,
                                        'action_result': {'action_id': action} if action else None, 'cameras': {'head': {}},
                                        'proprioception': {'end_effectors': {'left': POSE(-0.3, 0, 1), 'right': POSE(0.3, 0, 1)}}}))
        rounds = [
            {'round': 0, 'report': {'observation': packets[0][0] + ': start', 'next_action': 'move left then right', 'needed_information': 'none'},
             'tool_results': [{'name': 'move_pose', 'arguments': {'targets': {'left': [0, 0, 0]}}, 'result': {'observation_id': packets[1][0]}},
                              {'name': 'move_pose', 'arguments': {'targets': {'right': [0, 0, 0]}}, 'result': {'action_result': {'action_id': receipts[1]['action_id']}}}]},
            {'round': 1, 'report': {'observation': packets[2][0] + ': after', 'next_action': 'look', 'needed_information': 'where is the cup'},
             'tool_results': [{'name': 'observe', 'arguments': {}, 'result': {'packet': {'observation_id': packets[2][0]}}}]}]
        for record in rounds:
            path = folder / 'public' / 'history' / f'round-{record["round"]:04d}.json'; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(record))
        (folder / 'config.json').write_text(json.dumps({'task': 't', 'robot': 'b601', 'policy_model': 'm', 'secret_token': 'never copied'}))
        (folder / 'private-offline-evaluation.json').write_text('{"marker": "PRIVATE-MARKER-7731"}')
        return folder

    def test_replay_orders_events_and_never_touches_private_files(self):
        with tempfile.TemporaryDirectory() as scratch:
            run, out = self.make_run(Path(scratch) / 'run'), Path(scratch) / 'out'
            board, summary = replay.replay(run, out)
            self.assertEqual(summary['receipts_matched_to_rounds']['unplaced'], 0)
            self.assertEqual([row['actions_executed'] for row in summary['per_round']], [2, 0])
            self.assertEqual(summary['information_age']['at_tool_call_start'], {'0': 1, '1': 1})   # the second move started one world change later
            self.assertEqual(len(summary['actions_not_reached']), 1)
            self.assertEqual(summary['entries_by_kind']['claim'], 2)   # one derived claim per world-changing call that reached the execution channel
            written = ''.join(path.read_text() for path in out.rglob('*') if path.is_file())
            self.assertNotIn('PRIVATE-MARKER-7731', written); self.assertNotIn('never copied', written)
            kinds = [item['kind'] for item in board.log]
            self.assertLess(kinds.index('observation'), kinds.index('intent')); self.assertLess(kinds.index('proposal'), kinds.index('action_receipt'))
            first = json.loads((out / 'snapshots' / 'round-0000.json').read_text())
            self.assertEqual(first['entries_by_kind'].get('intent'), None)   # the decision-time snapshot is taken before the executor writes
            self.assertEqual(json.loads((out / 'snapshots' / 'round-0001.json').read_text())['as_of']['world_mutation'], 2)
            self.assertEqual(len(json.loads((out / 'snapshots' / 'final.json').read_text())['open_questions']), 1)


if __name__ == '__main__': unittest.main()
