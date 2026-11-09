"""Host-only: per-physics-sample B601 drive parameter constancy from private drive diagnostics."""
import gzip,hashlib,json,shutil,sys,time
from pathlib import Path
ROOT=Path('/srv/zrh');sys.path.insert(0,str(ROOT/'work/ora-b601-pickup'))
from robot_adapter import arm_drive_gains,arm_effort_limits
run=Path(sys.argv[1]).resolve()
stiff,damp=arm_drive_gains();effort=arm_effort_limits()
expected={'stiffness':[stiff[f'joint{i}'] for i in range(1,7)],'damping':[damp[f'joint{i}'] for i in range(1,7)],
          'effort_limit':[effort[f'joint{i}'] for i in range(1,7)]}
samples=0;failures=[]
for line in gzip.open(run/'private-drive-diagnostics/physics.jsonl.gz','rt'):
    r=json.loads(line)
    if r.get('kind')!='physics':continue
    samples+=1
    for arm,v in r['arms'].items():
        for key,want in expected.items():
            got=[float(x) for x in v[key][:6]]
            if any(abs(a-b)>1e-4 for a,b in zip(got,want)):
                failures.append({'physics_step':r['physics_step'],'arm':arm,'field':key,'actual':got})
readback=json.loads((run/'drive-readback.json').read_text())
gravity={arm:(r['gravity_disabled_config'] is False and all(v is False for v in r['gravity_disabled_by_body'].values())) for arm,r in readback.items()}
src=ROOT/'work/ora-b601-pickup/robot_adapter.py'
proof={'passed':samples>0 and not failures and all(gravity.values()),'physics_samples':samples,
       'actual_parameters_match_source_every_sample':not failures,'expected':expected,'gravity_enabled_at_start':gravity,
       'failures':failures[:50],'failure_count':len(failures),
       'scope':'physical sample drive constancy; gains are existing simulation tuning, force caps are source robot design limits',
       'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'created_unix':time.time(),
       'producer':'drive_constancy.py (host-only, reproducible; copy saved in this run)'}
shutil.copyfile(__file__,run/'drive_constancy.producer.py')
tmp=run/'drive-parameter-constancy.json.tmp';tmp.write_text(json.dumps(proof,indent=2));tmp.replace(run/'drive-parameter-constancy.json')
print(proof['passed'],samples,len(failures),gravity)
