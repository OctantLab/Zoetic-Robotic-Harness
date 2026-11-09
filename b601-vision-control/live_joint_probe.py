"""Tiny live joint-interface probe using only approved sensor packets.

Starts the existing headless sensor fixture, moves joint1 by 0.01 rad, returns,
then verifies revoked/expired commands are rejected. No bottle/gripper action,
LLM, environment pose, scene geometry or visual-success inference is used.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

from audit import AuditLog, canonical
from broker import Broker, QueueActuator, atomic_json
from observations import SensorStore


def fresh(store, after_ns, timeout_s=5):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        value = store.read()
        if value['packet']['timestamp_ns'] > after_ns:
            return value
        time.sleep(.03)
    raise TimeoutError('No fresh joint/camera observation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--serve-seconds', type=float, default=40.)
    args = parser.parse_args()
    data = Path(os.environ['ISAAC_DATA_ROOT']).resolve()
    output = args.out or data/'outputs'/('b601-live-joint-probe-'+datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%dT%H%M%S'))
    output = output.resolve()
    if not output.is_relative_to(data):
        raise ValueError('Probe output must stay on ISAAC_DATA_ROOT')
    output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent
    audit = AuditLog(output/'audit')
    sim_output = output/'simulator'
    report = {'passed': False, 'model_requests': 0, 'bottle_actions': 0,
              'gripper_commands': 0, 'scope': 'tiny joint actuator/feedback/lease probe, not grasp/place validation',
              'observation_source': 'SensorStore approved RGB-D/robot packet only'}
    broker = None
    with (output/'simulator.log').open('wb') as log:
        process = subprocess.Popen([sys.executable, str(source/'sensor_service.py'), '--out', str(sim_output),
                                    '--frames', '3', '--serve-seconds', str(args.serve_seconds), '--no-video'],
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        report['simulator_pid'] = process.pid
        atomic_json(output/'process.json', {'probe_pid': os.getpid(), 'simulator_pid': process.pid})
        print('PROBE_START', output, 'simulator_pid', process.pid, flush=True)
        try:
            deadline = time.monotonic() + 100
            next_notice = time.monotonic() + 20
            while not (sim_output/'sensor_smoke_report.json').is_file():
                if process.poll() is not None:
                    raise RuntimeError('Simulator exited before sensor readiness')
                if time.monotonic() >= deadline:
                    raise TimeoutError('Simulator did not become ready')
                if time.monotonic() >= next_notice:
                    print('PROBE_WAITING_FOR_SENSOR_STARTUP', flush=True)
                    next_notice += 20
                time.sleep(.1)
            store = SensorStore(sim_output/'sensor_packets', audit)
            config = json.loads((source/'robot.json').read_text())
            actuator = QueueActuator(sim_output/'command_queue')
            broker = Broker(store, audit, config, actuator=actuator, episode_id='live-joint-probe')
            # Initial smoke snapshots precede the serving play() transition.
            # Establish a fresh, settled feedback baseline once physics is live.
            fresh(store, time.monotonic_ns())
            time.sleep(2.)
            fresh(store, time.monotonic_ns())
            lease = broker.begin(60.)
            first = broker.call('observe', {})['packet']
            initial = list(first['robot']['joint_positions'])
            target = list(initial)
            target[0] += .01
            print('PROBE_MOVE_JOINT1', initial[0], target[0], flush=True)
            forward = broker.call('move_joints', {'positions': target, 'duration_s': 1.})
            moved = fresh(store, time.monotonic_ns())['packet']
            actual = list(moved['robot']['joint_positions'])
            error = abs(actual[0] - target[0])
            report.update(initial_joints=initial, requested_joints=target, moved_joints=actual,
                          requested_delta_rad=.01, actual_delta_rad=actual[0]-initial[0],
                          forward_error_rad=error, forward_request=forward,
                          moved_observation_id=moved['observation_id'])
            if error > .005:
                raise AssertionError('Joint1 did not track the requested tiny move')
            reverse = broker.call('move_joints', {'positions': initial, 'duration_s': 1.})
            returned = fresh(store, time.monotonic_ns())['packet']
            returned_q = list(returned['robot']['joint_positions'])
            return_error = max(abs(a-b) for a, b in zip(initial, returned_q))
            report.update(returned_joints=returned_q, return_max_error_rad_or_m=return_error,
                          return_request=reverse, returned_observation_id=returned['observation_id'])
            if return_error > .005:
                raise AssertionError('Return-to-initial tracking exceeded tolerance')
            print('PROBE_TRACKED_AND_RETURNED', report['actual_delta_rad'], return_error, flush=True)
            broker.stop('probe completed, revoke lease')
            blocked = False
            try:
                broker.call('move_joints', {'positions': initial, 'duration_s': 1.})
            except RuntimeError:
                blocked = True
            if not blocked:
                raise AssertionError('Revoked broker lease admitted a movement')
            # Exercise the adapter rejection boundary with a no-displacement,
            # already-expired request and the revoked lease. It must never move.
            rid = 'probe-expired-no-displacement'
            request = {'request_id': rid, 'lease_id': lease, 'op': 'move_joints',
                       'args': {'positions': returned_q, 'duration_s': 1.},
                       'expires_monotonic_ns': time.monotonic_ns()-1}
            audit.record('expired_command_probe', canonical(request), {'episode_id': 'live-joint-probe'})
            atomic_json(sim_output/'command_queue'/'commands'/f'{rid}.json', request)
            reply_path = sim_output/'command_queue'/'replies'/f'{rid}.json'
            deadline = time.monotonic()+5
            while not reply_path.exists() and time.monotonic()<deadline:
                time.sleep(.02)
            reply = json.loads(reply_path.read_text())
            audit.record('expired_command_reply', canonical(reply), {'episode_id': 'live-joint-probe'})
            if reply != {'request_id': rid, 'ok': False, 'error': 'rejected'}:
                raise AssertionError('Adapter did not reject expired revoked request')
            final = fresh(store, time.monotonic_ns())['packet']
            final_q = list(final['robot']['joint_positions'])
            drift = max(abs(a-b) for a,b in zip(returned_q, final_q))
            if drift > .005:
                raise AssertionError('Robot changed after lease revocation')
            report.update(passed=True, broker_revoked_request_blocked=blocked,
                          adapter_expired_request=reply, post_revoke_joints=final_q,
                          post_revoke_max_drift_rad_or_m=drift,
                          final_observation_id=final['observation_id'])
            print('PROBE_PASSED', json.dumps({k:report[k] for k in ('actual_delta_rad','forward_error_rad',
                  'return_max_error_rad_or_m','post_revoke_max_drift_rad_or_m')}), flush=True)
        except BaseException as exc:
            report['error'] = type(exc).__name__
            (output/'FAILED.txt').write_text(traceback.format_exc())
            raise
        finally:
            if broker:
                broker.stop('probe finalization')
            atomic_json(output/'joint_probe_report.json', report)
            atomic_json(output/'audit_head.json', audit.verify())
            try:
                process.wait(timeout=args.serve_seconds+30)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            report['simulator_returncode'] = process.returncode
            if process.returncode != 0:
                stamp=datetime.now(ZoneInfo('Asia/Singapore')).isoformat(timespec='seconds')
                with (source.parents[1]/'COORDINATION.md').open('a') as handle:
                    fcntl.flock(handle,fcntl.LOCK_EX)
                    handle.write(f'| {stamp} | codex | GPU0；B601微小关节接口验证 | 自身仿真PID{process.pid}已退出{process.returncode}；{output}，动作验证passed={report["passed"]} | 已结束 | 已释放 |\n')
                    handle.flush()
            atomic_json(output/'joint_probe_report.json', report)
            print('PROBE_SIMULATOR_EXIT', process.returncode, flush=True)
    return 0 if report['passed'] and report['simulator_returncode']==0 else 1


if __name__=='__main__':
    raise SystemExit(main())
