"""Two independent live B601 trials with the same native Codex model/effort."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo
from broker import atomic_json
from native_codex import token_usage_summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs=2,default=[0,1])
    p.add_argument('--rounds',type=int,default=40)
    p.add_argument('--seconds',type=int,default=3600)
    p.add_argument('--config',type=Path,default=Path(__file__).with_name('provider.codex-astra.json'))
    p.add_argument('--time-mode',choices=['decision_step','realtime'],default='decision_step')
    p.add_argument('--video-mode',choices=['wallclock','motion_only'],default='motion_only')
    p.add_argument('--calibration',type=Path,help='Independent RGB-D calibration with current host mount binding')
    p.add_argument('--capability-attestation',type=Path,required=True)
    args=p.parse_args()
    if len(set(args.seeds))!=2 or any(not 0<=s<2**32 for s in args.seeds):
        p.error('Use two distinct unsigned 32-bit seeds')
    source=Path(__file__).resolve().parent
    if args.calibration:
        from calibration_binding import validate_bound_calibration
        validate_bound_calibration(args.calibration,source)
    provider=json.loads(args.config.read_text());effort=provider['reasoning_effort']
    if provider['model'] not in ('gpt-6-astra','gpt-6.1-terra') or effort != 'high': p.error('Expected authorized model with high effort')
    from capability_preflight import verify_attestation
    verify_attestation(args.capability_attestation,provider['model'])
    if not 1<=args.rounds<=100 or not 30<=args.seconds<=3600: p.error('Invalid round or wall limit')
    root=source.parents[1]
    data=Path(os.environ['ISAAC_DATA_ROOT']).resolve()
    output=args.out.resolve()
    if not output.is_relative_to(data): raise ValueError('Use migrated data storage')
    output.mkdir(parents=True,exist_ok=False)
    lock=(root/'.runtime-connections/b601-parallel.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def coordinate(content,status):
        stamp=datetime.now(ZoneInfo('Asia/Singapore')).isoformat(timespec='seconds')
        with (root/'COORDINATION.md').open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            handle.write(f'| {stamp} | codex | GPU0；双种子并行 B601 + 两个独立 Codex CLI | {content} | 每组{args.seconds}秒后不再发起新调用；当前调用不限时 | {status} |\n')
            handle.flush();os.fsync(handle.fileno())
    coordinate(f'用户要求并行测试；种子{args.seeds}；{provider["model"]}/{effort}；两组仿真/队列/审计分离；{output}','占用')
    config={'model':provider['model'],'reasoning_effort':effort,'seeds':args.seeds,
            'round_limit_per_seed':args.rounds,'wall_limit_per_seed_s':args.seconds,'time_budget_policy':'stop_between_calls','llm_call_timeout_seconds':None,
            'independent_calibration_loaded':bool(args.calibration),'simultaneous':True,'action_rpc_timeout_s':600,
            'program_compute_budget_max_s':120,'program_approved_io_wait_max_s':600,'time_mode':args.time_mode,'motion_capture_interval_wall_s':.1,
            'video_mode':args.video_mode,
            'depth_encoding':'lossless NPZ, depth key, float32 metres','private_truth_recorder':True,
            'fixed_camera_profile':json.loads((source/'fixed_camera.json').read_text())['profile'],
            'model_data':'two RGB-D streams + robot self feedback/kinematics; no scene/reset data'}
    atomic_json(output/'parallel_config.json',config)
    children={};logs={};started=time.monotonic();error=None
    def interrupted(_signal,_frame): raise KeyboardInterrupt('parallel supervisor interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    try:
        for seed in args.seeds:
            logs[seed]=(output/f'seed-{seed}.log').open('wb')
            children[seed]=subprocess.Popen([sys.executable,str(source/'run_live_trial.py'),
                '--out',str(output/f'seed-{seed}'),'--seed',str(seed),'--rounds',str(args.rounds),
                '--seconds',str(args.seconds),'--config',str(args.config.resolve()),'--time-mode',args.time_mode,
                '--video-mode',args.video_mode,'--capability-attestation',str(args.capability_attestation.resolve())]+(['--calibration',str(args.calibration.resolve())] if args.calibration else []),stdout=logs[seed],stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(output/'processes.json',{'supervisor':os.getpid(),'trials':{str(s):c.pid for s,c in children.items()}})
        previous=None
        while any(c.poll() is None for c in children.values()):
            status={}
            for seed,child in children.items():
                path=output/f'seed-{seed}/controller/run_status.json'
                status[str(seed)]={'process_returncode':child.poll(),
                                  'model':json.loads(path.read_text()) if path.exists() else {'state':'starting'}}
            if status!=previous:
                print('PARALLEL_STATUS',json.dumps(status,ensure_ascii=False),flush=True);previous=status
            time.sleep(1)
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc)
    finally:
        for child in children.values():
            if child.poll() is None: child.send_signal(signal.SIGINT)
        for child in children.values():
            if child.poll() is None:
                try: child.wait(timeout=110)
                except subprocess.TimeoutExpired:
                    # Only this trial's own supervisor. Its child supervisors have
                    # independent bounded lifetimes and their recorded PIDs.
                    child.kill();child.wait();error='trial_supervisor_cleanup_timeout'
        for log in logs.values(): log.close()
        reports={};requests=[]
        for seed,child in children.items():
            path=output/f'seed-{seed}/trial_report.json'
            report=json.loads(path.read_text()) if path.exists() else {'error':'trial_report_missing'}
            reports[str(seed)]=report
            requests.extend(dict(item,environment_seed=seed) for item in report.get('tokens',{}).get('requests',[]))
        aggregate={'configuration':config,'duration_s':time.monotonic()-started,'supervisor_error':error,
                   'trials':reports,'aggregate_tokens':token_usage_summary(requests)}
        atomic_json(output/'parallel_report.json',aggregate)
        coordinate(f'双种子监督器结束；各组退出码{ {s:c.returncode for s,c in children.items()} }；{output}',
                   '已释放' if error!='trial_supervisor_cleanup_timeout' else '待核实子进程退出')
        print('PARALLEL_FINISHED',str(output),flush=True)
        lock.close()
    return 0 if error is None and all(c.returncode==0 for c in children.values()) else 1


if __name__=='__main__': raise SystemExit(main())
