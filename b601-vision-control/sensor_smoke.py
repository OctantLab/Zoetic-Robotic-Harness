"""Native Isaac smoke: paired sensors, telemetry and video; no grasp or transfer.

Run with the existing Isaac runtime after sourcing no-wrapper-environment.sh.
All output belongs under ISAAC_DATA_ROOT. Default invocation never reads command
requests. --serve-seconds explicitly enables the lease-protected joint queue.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import time
import traceback
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

from isaac_adapter import ROOT, IsaacSensorAdapter, RobotCommandQueue, atomic_json, start_simulation
from media import VideoRecorder
from depth_codec import load_depth

MOTION_CAPTURE_INTERVAL_S=0.1


def coordination(content, status):
    stamp = datetime.now(ZoneInfo('Asia/Singapore')).isoformat(timespec='seconds')
    with (ROOT / 'COORDINATION.md').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.write(f'| {stamp} | codex | GPU0；B601视觉传感器适配器 | {content} | 本次验证结束时 | {status} |\n')
        handle.flush()


def check_coordination():
    leases = {}
    for line in (ROOT / 'COORDINATION.md').read_text().splitlines():
        fields = [column.strip() for column in line.strip().strip('|').split('|')]
        if len(fields) != 6:
            continue
        _, who, resource, _, _, status = fields
        if 'GPU' in resource.upper() and '无GPU' not in resource and not resource.startswith('无'):
            if who.lower() not in ('codex', 'codex启动器'):
                leases[who] = status
    occupied = {who: status for who, status in leases.items() if status.startswith('占用')}
    if occupied:
        raise RuntimeError(f'Another engineer has a GPU lease: {occupied}')


def inspect_packet(path: Path):
    packet = json.loads(path.read_text())
    assert set(packet) == {'observation_id', 'timestamp_ns', 'cameras', 'robot', 'calibration'}
    assert packet['calibration'] == {'status': 'unavailable'}
    assert set(packet['robot']) == {'joint_positions', 'joint_velocities', 'measured_efforts',
                                   'effort_units', 'gripper_opening_m', 'timestamp_ns'}
    assert len(packet['robot']['joint_positions']) == len(packet['robot']['joint_velocities']) == 8
    assert np.isfinite(packet['robot']['joint_positions']).all()
    assert np.isfinite(packet['robot']['joint_velocities']).all()
    if packet['robot']['measured_efforts'] is not None:
        assert len(packet['robot']['measured_efforts']) == 8
        assert np.isfinite(packet['robot']['measured_efforts']).all()
    stats = {}
    for name, camera in packet['cameras'].items():
        assert set(camera) == {'rgb', 'depth', 'intrinsics', 'depth_unit', 'timestamp_ns'}
        assert set(camera['intrinsics']) == {'fx', 'fy', 'cx', 'cy', 'width', 'height'}
        value = {}
        for field in ('rgb', 'depth'):
            if camera[field] is not None:
                relative = Path(camera[field])
                assert not relative.is_absolute() and len(relative.parts) == 1
        if camera['rgb'] is not None:
            rgb = np.asarray(Image.open(path.parent / camera['rgb']))
            assert rgb.shape == (960, 1280, 3) and rgb.dtype == np.uint8
            assert float(rgb.std()) > 1, (name, 'RGB is blank')
            value['rgb_std'] = float(rgb.std())
        if camera['depth'] is not None:
            depth = load_depth(path.parent / camera['depth'])
            assert depth.shape == (960, 1280) and depth.dtype == np.float32
            valid = np.isfinite(depth) & (depth > 0)
            assert valid.mean() > .01, (name, 'No useful positive depth')
            value['depth_valid_fraction'] = float(valid.mean())
            value['depth_median_m'] = float(np.median(depth[valid]))
        stats[name] = value
    text = path.read_text()
    for forbidden in ('/World/', '.usd', 'prim_path', 'camera_to_world', 'random_seed', 'bottle_pose'):
        assert forbidden not in text
    return packet, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path)
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--seed',type=int,help='Environment reset only; never exported to the LLM')
    parser.add_argument('--time-mode',choices=['decision_step','realtime'],default='decision_step')
    parser.add_argument('--video-mode',choices=['wallclock','motion_only'],default='wallclock')
    parser.add_argument('--frames', type=int, default=4)
    parser.add_argument('--serve-until-stop', action='store_true')
    parser.add_argument('--serve-seconds', type=float, default=0)
    parser.add_argument('--codec', choices=['hevc'], default='hevc')
    parser.add_argument('--no-video', action='store_true', help='Explicitly disable derivative video; raw RGB-D is still archived')
    args = parser.parse_args()
    if not 3 <= args.frames <= 1000 or not 0 <= args.serve_seconds <= 3600:
        parser.error('frames must be 3..1000; serve-seconds must be 0..3600')
    data = Path(os.environ['ISAAC_DATA_ROOT']).resolve()
    output = args.out or data / 'outputs' / ('b601-sensor-smoke-' + datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%dT%H%M%S'))
    output = output.resolve()
    if not output.is_relative_to(data):
        raise ValueError('Isaac sensor outputs must use migrated ISAAC_DATA_ROOT')
    output.mkdir(parents=True, exist_ok=False)
    check_coordination()
    coordination(f'双相机RGB-D/关节传感器验证；无抓取动作、无模型请求；{output}', '占用')
    app = adapter = queue = None
    videos = {}
    passed = False
    try:
        atomic_json(output / 'process.json', {'isaac_pid': os.getpid()})
        app, world, robot, stage, cameras = start_simulation(output, headless=not args.gui, seed=args.seed)
        adapter = IsaacSensorAdapter(world, robot, stage, cameras, output / 'sensor_packets')
        queue = RobotCommandQueue(robot, output / 'command_queue',robot_model=json.loads(Path(__file__).with_name('robot.json').read_text()))
        world._b601_truth.command_queue=queue
        # A rendered update can contain two 120 Hz physics steps. Advance the
        # controller from the physics clock, never once per 60 Hz render loop.
        def control_step(dt):
            if dt>0:queue.tick(dt)
        world.add_physics_callback('b601_robot_commands',callback_fn=control_step)
        atomic_json(output/'time-mode.json',{'mode':args.time_mode,'video_mode':args.video_mode,
            'waiting_video':'omitted' if args.video_mode=='motion_only' else 'hold last capture',
            'physics_paused_during_decision':args.time_mode=='decision_step'})
        if not args.no_video:
            videos = {name: VideoRecorder(output / 'videos' / (name + '.mp4'), codec=args.codec, fps=10,
                                          stream_id=name) for name in cameras}
        observations, checks = [], []
        for index in range(args.frames):
            for _ in range(12):
                world.step(render=True)
            path = adapter.capture()
            packet, stats = inspect_packet(path)
            for name, camera in packet['cameras'].items():
                rgb = np.asarray(Image.open(path.parent / camera['rgb']))
                depth = load_depth(path.parent / camera['depth'])
                if name in videos:
                    videos[name].add_frame(rgb, camera['timestamp_ns'], frame_id=packet['observation_id'], depth=depth)
            observations.append(str(path))
            checks.append(stats)
            print('SENSOR_FRAME', index, path, flush=True)
        video_manifests = {name: video.close() for name, video in videos.items()}
        # Verify independently selectable channels cannot expose a stale buffer.
        modes = {'fixed': {'rgb': False, 'depth': True}, 'wrist': {'rgb': True, 'depth': False}}
        adapter.set_channels(modes)
        mode_path = adapter.capture()
        mode_packet, _ = inspect_packet(mode_path)
        assert mode_packet['cameras']['fixed']['rgb'] is None
        assert mode_packet['cameras']['wrist']['depth'] is None
        assert not (mode_path.parent / 'fixed-rgb.jpg').exists()
        assert not list(mode_path.parent.glob('wrist-depth.*'))
        adapter.set_channels({name: {'rgb': False, 'depth': False} for name in cameras})
        off_path = adapter.capture()
        off_packet, _ = inspect_packet(off_path)
        assert all(camera['rgb'] is None and camera['depth'] is None for camera in off_packet['cameras'].values())
        assert list(off_path.parent.iterdir()) == [off_path]
        adapter.set_channels({name: {'rgb': True, 'depth': True} for name in cameras})
        restore_path = adapter.capture()
        inspect_packet(restore_path)
        report = {'passed': True, 'motion_commands_executed': 0,
                  'model_requests': 0, 'observations': observations,
                  'restored_observation': str(restore_path), 'checks': checks,
                  'switch_test': {'rgb_and_depth_independent': True, 'off_no_cached_frames': True},
                  'video_manifests': video_manifests,
                  'calibration': 'unavailable; no world extrinsics exported',
                  'effort_source': 'simulated measured joint effort, never applied command effort',
                  'effort_error': adapter.effort_error,
                  'limitations': ['sensor smoke only, no grasp/place validation',
                                  'rendered ideal camera depth is not a physical D405 noise model',
                                  'simultaneous render state; timestamps are host monotonic acquisition times']}
        atomic_json(output / 'sensor_smoke_report.json', report)
        print('SENSOR_SMOKE_PASSED', output, flush=True)
        if args.serve_seconds or args.serve_until_stop:
            # Replicator channel/snapshot setup can leave the timeline paused.
            # An enabled queue must advance real physics, not just its own timer.
            world.play()
            # Sparse captures: startup, explicit observe, action start/end and
            # active motion. No periodic disk writes during LLM waiting.
            videos = {}
            index_path=output/'videos'/'sparse-captures.jsonl'
            index_path.parent.mkdir(parents=True,exist_ok=True)
            end = None if args.serve_until_stop else time.monotonic() + args.serve_seconds
            next_capture = 0
            capture_requests=output/'command_queue'/'capture_requests'
            capture_requests.mkdir(exist_ok=True)
            first=True
            motion_segment=0
            segment_id=None
            with index_path.open('x') as recording:
                while app.is_running() and (end is None or time.monotonic() < end):
                    if (output / 'stop_requested.json').is_file(): break
                    was_active=queue.active is not None
                    had_commands=any(queue.commands.glob('*.json'))
                    requests=list(capture_requests.glob('*.json'))
                    if (was_active or had_commands) and segment_id is None:
                        motion_segment+=1
                        segment_id=motion_segment
                    if was_active or had_commands or args.time_mode=='realtime':
                        world.play();world.step(render=True)
                    else:
                        world.pause();app.update()
                    active=queue.active is not None
                    capture_now=(first or requests or had_commands or (was_active and not active)
                                 or (active and time.monotonic()>=next_capture))
                    if capture_now:
                        path=adapter.capture()
                        packet=json.loads(path.read_text())
                        reason=('initial' if first else 'explicit_observe' if requests else
                                'command_start' if had_commands else 'command_end' if not active else 'motion')
                        recording.write(json.dumps({'timestamp_ns':packet['timestamp_ns'],
                            'simulation_seconds':float(world.current_time),'reason':reason,
                            'motion_segment_id':segment_id,
                            'motion_segment_terminal':segment_id is not None and queue.active is None,
                            'cameras':{name:str(path.parent/c['rgb']) for name,c in packet['cameras'].items()}})+'\n')
                        recording.flush();os.fsync(recording.fileno())
                        atomic_json(output/'command_queue'/'capture_completed.json',{'timestamp_ns':packet['timestamp_ns']})
                        for request in requests: request.unlink(missing_ok=True)
                        first=False
                        next_capture=time.monotonic()+MOTION_CAPTURE_INTERVAL_S
                    if segment_id is not None and queue.active is None:
                        segment_id=None
                    time.sleep(.001)
        passed = True
        return 0
    except BaseException:
        (output / 'FAILED.txt').write_text(traceback.format_exc())
        raise
    finally:
        for video in videos.values():
            if not video._closed:
                video.abort('sensor smoke interrupted')
        if queue:
            world.remove_physics_callback('b601_robot_commands')
            queue.close()
        if app and 'world' in locals():
            world.pause()
        if adapter:
            adapter.close()
        if 'world' in locals() and getattr(world,'_b601_truth',None):
            world._b601_truth.close()
            from private_truth import analyze
            analyze(output/'private_truth')
        # Fast shutdown may exit the process inside close(). Persist completed
        # work first; only the parent supervisor attests actual process exit.
        atomic_json(output / 'exit_requested.json', {'passed': passed, 'pid': os.getpid(),
                    'shutdown_mode': 'supported_kit_fast_shutdown',
                    'full_extension_teardown_verified': False})
        if app:
            app.close(wait_for_replicator=False)


if __name__ == '__main__':
    # Kit may return from graceful shutdown with Python extension teardown
    # threads still alive. All files/leases are closed in main's finally block;
    # terminate this standalone process explicitly so CUDA contexts are freed.
    import sys
    try:
        exit_code = main()
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
