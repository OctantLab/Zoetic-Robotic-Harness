"""One bounded live sensor -> isolated LLM -> robot trial with token accounting.

Run with the Isaac Python after sourcing no-wrapper-environment.sh. This host
supervisor does not supply environment information to the isolated controller.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from audit import AuditLog
from broker import atomic_json
from native_codex import token_usage_summary


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--rounds', type=int, default=40)
    parser.add_argument('--seconds', type=int, default=3600, help='Stop between model calls after this budget; never truncate an in-flight call')
    parser.add_argument('--time-mode',choices=['decision_step','realtime'],default='decision_step')
    parser.add_argument('--video-mode',choices=['wallclock','motion_only'],default='motion_only')
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('provider.codex-astra.json'))
    parser.add_argument('--seed',type=int,help='Independent simulation reset, hidden from LLM')
    parser.add_argument('--calibration',type=Path,help='Independent calibration JSON, valid for unchanged camera mounts')
    parser.add_argument('--capability-attestation',type=Path,required=True)
    args = parser.parse_args()
    def interrupted(_signal,_frame):
        raise KeyboardInterrupt('trial supervisor interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    if not 1 <= args.rounds <= 100 or not 30 <= args.seconds <= 3600:
        parser.error('rounds 1..100; seconds 30..3600')
    if args.seed is not None and not 0<=args.seed<2**32:
        parser.error('seed must be in [0,2**32)')
    source = Path(__file__).resolve().parent
    if args.calibration:
        from calibration_binding import validate_bound_calibration
        validate_bound_calibration(args.calibration,source)
    data = Path(os.environ['ISAAC_DATA_ROOT']).resolve()
    output = (args.out or data/'outputs'/('b601-astra-high-'+datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%dT%H%M%S'))).resolve()
    if not output.is_relative_to(data):
        raise ValueError('Use migrated ISAAC_DATA_ROOT')
    output.mkdir(parents=True, exist_ok=False)
    sim = output/'simulator'
    episode = output/'controller'
    config = read_json(args.config)
    effort=config.get('reasoning_effort')
    if config.get('model') not in ('gpt-6-astra','gpt-6.1-terra') or effort != 'high':
        raise ValueError('This trial requires an authorized model with high effort')
    from capability_preflight import verify_attestation
    verify_attestation(args.capability_attestation,config['model'])
    report = {'model':config['model'],'reasoning_effort':effort,'max_rounds':args.rounds,
              'environment_seed':args.seed,'max_controller_seconds':args.seconds,'time_budget_policy':'stop_between_calls','llm_call_timeout_seconds':None,'task_complete':False,'started_at':datetime.now().astimezone().isoformat()}
    report['video_mode']=args.video_mode
    atomic_json(output/'trial_config.json',report)
    sensor = controller = None
    started_ns = time.monotonic_ns()
    started = started_ns/1e9
    atomic_json(output/'project_timeline.json',{'start_ns':started_ns})
    print('TRIAL_START',output,flush=True)
    try:
        with (output/'simulator.log').open('wb') as simlog, (output/'controller.log').open('wb') as controllog:
            command = [sys.executable,str(source/'sensor_service.py'),'--out',str(sim),
                       '--frames','3','--serve-until-stop','--codec','hevc','--time-mode',args.time_mode,
                       '--video-mode',args.video_mode]
            if args.gui: command += ['--gui']
            if args.video_mode=='motion_only':command += ['--no-video']
            if args.seed is not None: command += ['--seed',str(args.seed)]
            sensor = subprocess.Popen(command,stdout=simlog,stderr=subprocess.STDOUT,start_new_session=True,
                                      env=dict(os.environ,B601_PROJECT_START_NS=str(started_ns)))
            atomic_json(output/'processes.json',{'supervisor':os.getpid(),'sensor_supervisor':sensor.pid})
            ready_deadline = time.monotonic()+180
            while not (sim/'sensor_smoke_report.json').is_file():
                if sensor.poll() is not None: raise RuntimeError('sensor_startup_failed')
                if time.monotonic()>ready_deadline: raise TimeoutError('sensor_startup_timeout')
                time.sleep(.1)
            # Smoke toggles have finished; require a newer paired live packet.
            cutoff = time.monotonic_ns()
            atomic_json(sim/'command_queue/capture_requests/startup.json',{'requested_ns':cutoff})
            while True:
                packet = read_json(sim/'sensor_packets/latest.json',{})
                if packet.get('timestamp_ns',0)>cutoff: break
                if sensor.poll() is not None or time.monotonic()>ready_deadline:
                    raise RuntimeError('live_sensor_unavailable')
                time.sleep(.1)
            print('LIVE_SENSORS_READY',flush=True)
            # Every run binds task pixels to its own fresh camera image, seeded or not.
            from image_task import select_task
            task_path=select_task(sim/'sensor_packets',read_json(source/'task.json'),output/'visual-task')
            if args.video_mode=='motion_only':
                task=read_json(task_path)
                task['camera_output_note']=task['camera_output_note'].replace('视频用上一帧填满等待时间。','本次交付视频仅拼接机械动作片段，跳过等待；底部仍为原始项目/仿真采集时间。')
                atomic_json(task_path,task)
            print('FRESH_VISUAL_TARGET_READY',flush=True)
            # Use the same provisioned runtime as the successful capability
            # preflight; system Python lacks NumPy required by sensor profiles.
            controller_command = [sys.executable,str(source/'controller_launch.py'),
                '--sensor-dir',str(sim/'sensor_packets'),'--bridge',str(sim/'command_queue'),
                '--output',str(episode),'--config',str(args.config.resolve()),
                '--task',str(task_path),'--capability-attestation',str(args.capability_attestation.resolve()),'--mode','run','--rounds',str(args.rounds),'--codec','hevc']
            if args.calibration:
                controller_command += ['--calibration',str(args.calibration.resolve())]
            controller = subprocess.Popen(controller_command,
                stdout=controllog,stderr=subprocess.STDOUT,start_new_session=True)
            atomic_json(output/'processes.json',{'supervisor':os.getpid(),'sensor_supervisor':sensor.pid,'controller':controller.pid})
            deadline = time.monotonic()+args.seconds
            previous = None
            while controller.poll() is None:
                state = read_json(episode/'run_status.json',{})
                if state != previous:
                    print('MODEL_LOOP',json.dumps(state,ensure_ascii=False),flush=True);previous=state
                if sensor.poll() is not None: raise RuntimeError('sensor_service_ended')
                if time.monotonic()>deadline and not (episode/'stop_after_call.json').exists():
                    atomic_json(episode/'stop_after_call.json', {'reason':'trial_time_budget'})
                time.sleep(.5)
            report['controller_returncode'] = controller.returncode
    except BaseException as exc:
        report['supervisor_error'] = type(exc).__name__+': '+str(exc)
        print('TRIAL_INTERRUPTED',report['supervisor_error'],flush=True)
    finally:
        if controller is not None and controller.poll() is None:
            controller.send_signal(signal.SIGINT)
            try: controller.wait(timeout=30)
            except subprocess.TimeoutExpired:
                controller.kill();controller.wait();report['controller_forced_kill']=True
            report['controller_returncode']=controller.returncode
        project_end_ns=time.monotonic_ns()
        atomic_json(output/'project_timeline.json',{'start_ns':started_ns,'end_ns':project_end_ns,
                    'time_basis':'project launch through controller completion; excludes video encoding and shutdown'})
        if sensor is not None and sensor.poll() is None:
            atomic_json(sim/'stop_requested.json',{'reason':'trial controller ended','timestamp_ns':time.monotonic_ns()})
            try: sensor.wait(timeout=40)
            except subprocess.TimeoutExpired:
                sensor.terminate()
                try: sensor.wait(timeout=35)
                except subprocess.TimeoutExpired: sensor.kill();sensor.wait();report['sensor_forced_kill']=True
        report['sensor_supervisor_returncode']=sensor.returncode if sensor else None
        report['sensor_exit']=read_json(sim/'process_exit.json')
        report['run_status']=read_json(episode/'run_status.json')
        checklist=read_json(episode/'checklist_report.json',{})
        report['task_complete']=checklist.get('task_complete',False)
        trace=read_json(episode/'episode_trace.json',[])
        report['completed_decisions']=len(trace)
        requests=[];chains=[]
        for path in sorted((episode/'native-audit').glob('*/token_usage.json')):
            usage=read_json(path)
            requests.extend(dict(item,audit_session=path.parent.name) for item in usage['requests'])
            try: chains.append({'session':path.parent.name,**AuditLog(path.parent).verify()})
            except Exception as exc: chains.append({'session':path.parent.name,'error':type(exc).__name__})
        usage=token_usage_summary(requests)
        atomic_json(output/'token_usage.json',usage)
        report['tokens']=usage
        report['native_audit_chains']=chains
        timings=[read_json(path) for path in sorted((episode/'native-audit').glob('*/call_timing.json'))]
        atomic_json(output/'call_timings.json',timings)
        report['call_timings']=timings
        report['duration_seconds']=round((project_end_ns-started_ns)/1e9,3)
        try:
            if args.video_mode=='motion_only':
                from finalize_motion_videos import finalize
                video_report_name='motion-video-report.json'
            else:
                from finalize_wallclock_videos import finalize
                video_report_name='wallclock-video-report.json'
            finalize(output)
            report['video_report']=read_json(output/video_report_name)
        except Exception as exc:
            report['video_error']=type(exc).__name__+': '+str(exc)
        report['ended_at']=datetime.now().astimezone().isoformat()
        atomic_json(output/'trial_report.json',report)
        print('TRIAL_RESULT',json.dumps({'output':str(output),'task_complete':report['task_complete'],
            'completed_decisions':report['completed_decisions'],'tokens':usage['known_totals'],
            'usage_complete':usage['complete_by_field'],'run_status':report['run_status'],
            'controller_returncode':report.get('controller_returncode'),'sensor_returncode':report['sensor_supervisor_returncode']},ensure_ascii=False),flush=True)
    return 0 if report.get('controller_returncode')==0 and report.get('sensor_supervisor_returncode')==0 else 1


if __name__=='__main__': raise SystemExit(main())
