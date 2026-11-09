"""Supervise Isaac sensors and attest actual child exit; no model or robot commands."""
from __future__ import annotations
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


def main():
    parser=argparse.ArgumentParser(description=__doc__,add_help=False)
    parser.add_argument('--out',type=Path)
    args,remaining=parser.parse_known_args()
    source=Path(__file__).resolve().parent
    data=Path(os.environ['ISAAC_DATA_ROOT']).resolve()
    output=(args.out or data/'outputs'/('b601-sensor-service-'+datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%dT%H%M%S'))).resolve()
    if not output.is_relative_to(data):
        raise ValueError('Sensor output must remain under ISAAC_DATA_ROOT')
    if output.exists():
        raise FileExistsError('Choose a new output directory')
    output.parent.mkdir(parents=True,exist_ok=True)
    child=subprocess.Popen([sys.executable,str(source/'sensor_smoke.py'),'--out',str(output),*remaining],
                           start_new_session=True)
    termination={'signal':None,'deadline':None,'killed':False}
    def forward(signum,_frame):
        if child.poll() is None:
            termination['signal']=signum
            termination['deadline']=time.monotonic()+30
            child.send_signal(signum)
    old={sig:signal.signal(sig,forward) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:
        while child.poll() is None:
            if termination['deadline'] is not None and time.monotonic()>=termination['deadline']:
                child.kill();termination['killed']=True
            time.sleep(.1)
        code=child.wait()
    finally:
        for sig,handler in old.items(): signal.signal(sig,handler)
        if child.poll() is None:
            child.terminate()
            try: child.wait(timeout=30)
            except subprocess.TimeoutExpired: child.kill();child.wait(timeout=5)
    output.mkdir(parents=True,exist_ok=True)
    requested=json.loads((output/'exit_requested.json').read_text()) if (output/'exit_requested.json').is_file() else {}
    result={'pid':child.pid,'returncode':code,'requested_signal':termination['signal'],
            'forced_kill':termination['killed'],'exit_requested_recorded':(output/'exit_requested.json').is_file(),
            'sensor_checks_passed':requested.get('passed') is True,
            'shutdown_mode':'supported_kit_fast_shutdown','full_extension_teardown_verified':False}
    path=output/'process_exit.json';temporary=path.with_suffix('.tmp')
    with temporary.open('w') as handle:
        json.dump(result,handle,ensure_ascii=False,indent=2);handle.flush();os.fsync(handle.fileno())
    os.replace(temporary,path)
    stamp=datetime.now(ZoneInfo('Asia/Singapore')).isoformat(timespec='seconds')
    with (source.parents[1]/'COORDINATION.md').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        handle.write(f'| {stamp} | codex | GPU0；B601传感器服务监督器 | 已确认自身Isaac子进程{child.pid}实际退出{code}；{output}；采用Kit支持的快速退出，非完整扩展卸载验证 | 已结束 | 已释放 |\n')
        handle.flush();os.fsync(handle.fileno())
    print('SENSOR_SERVICE_EXIT',json.dumps(result),flush=True)
    return (0 if result['sensor_checks_passed'] else 1) if code==0 else (code if code>0 else 128-code)


if __name__=='__main__': raise SystemExit(main())
