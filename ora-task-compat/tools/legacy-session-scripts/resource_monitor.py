"""Host-only 5 s resource sampler for the simulation pipeline; appends one JSON line per sample."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path
out=Path(sys.argv[1]);D=Path('/srv/zrh/.isaac-test-data/work/ora-task-compat/stack_blocks_by_language')
STOP=out/'STOP'
def cpu():
    a=list(map(int,open('/proc/stat').readline().split()[1:]));return sum(a),a[3]+a[4]
def mem():
    m={l.split(':')[0]:int(l.split()[1]) for l in open('/proc/meminfo')}
    return (m['MemTotal']-m['MemAvailable'])/1048576,m['MemTotal']/1048576,(m['SwapTotal']-m['SwapFree'])/1048576
def gpu():
    q=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=30).stdout.strip().split(', ')
    p=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=30).stdout.strip().splitlines()
    procs=[]
    for row in p:
        pid,used=[x.strip() for x in row.split(',')]
        try:cmd=open(f'/proc/{pid}/cmdline','rb').read().replace(b'\0',b' ').decode(errors='replace')[:160]
        except OSError:cmd='?'
        procs.append({'pid':int(pid),'mem_mib':int(used),'cmd':cmd})
    return {'util_pct':float(q[0]),'mem_used_mib':float(q[1]),'mem_total_mib':float(q[2]),'power_w':float(q[3]),'temp_c':float(q[4]),'procs':procs}
def active():
    runs=[p for p in D.iterdir() if p.is_dir() and p.name.split('-')[0] in ('compat','models','integration','qualification','smoke','formal')]
    live=[]
    for r in runs:
        st=r/'status.json'
        try:
            if json.loads(st.read_text()).get('state') in ('running','gpu_running'):live.append(r.name)
        except Exception:pass
    return live
t0,i0=cpu()
with (out/'samples.jsonl').open('a') as f:
    while not STOP.exists():
        time.sleep(5);t1,i1=cpu();used,total,swap=mem()
        try:g=gpu()
        except Exception as e:g={'error':repr(e)}
        rec={'t':time.time(),'cpu_pct':round(100*(1-(i1-i0)/max(1,t1-t0)),1),'load1':os.getloadavg()[0],'ram_used_gib':round(used,2),'ram_total_gib':round(total,2),
             'swap_used_gib':round(swap,2),'storage_free_gib':round(shutil.disk_usage('/mnt/zrh-storage').free/2**30,1),
             'container_free_gib':round(shutil.disk_usage(str(D)).free/2**30,1),'gpu':g,'active_runs':active()}
        t0,i0=t1,i1;f.write(json.dumps(rec)+'\n');f.flush()
