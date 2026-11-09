"""Host process supervisor: persist abrupt exits without altering policy decisions."""
import subprocess,sys,json,time,os
from pathlib import Path
base=Path(__file__).resolve().parent
previous=(base/'latest-trial.json').read_text() if (base/'latest-trial.json').exists() else None
with (base/'trial-supervised.log').open('w') as log:
 p=subprocess.Popen([sys.executable,'-u',str(base/'run_trial.py'),*sys.argv[1:]],stdout=log,stderr=subprocess.STDOUT)
 r=None
 while p.poll() is None:
  try:
   text=(base/'latest-trial.json').read_text();d=json.loads(text)
   if text!=previous and d.get('pid')==p.pid:r=Path(d['directory'])
  except (OSError,ValueError):pass
  time.sleep(1)
 if r is None:raise SystemExit('trial exited before run identification; inspect trial-supervised.log')
 (r/'process-exit.json').write_text(json.dumps({'pid':p.pid,'returncode':p.returncode,'observed_exit_unix':time.time()},indent=2))
 if not (r/'trial_report.json').exists():
  last=json.loads((r/'trial-status.json').read_text()) if (r/'trial-status.json').exists() else {}
  report={**last,'status':'interrupted','reason':'process exited before final report','returncode':p.returncode,'verified_task_success':None,'usage':json.loads((r/'token_usage.json').read_text()) if (r/'token_usage.json').exists() else [],'private_recording':'potentially incomplete'}
  for name in ('trial-status.json','trial_report.json'):(r/name).write_text(json.dumps(report,indent=2))
 subprocess.run([str(base.parents[1]/'ORA/.venv/bin/python'),str(base/'finalize_trial.py'),str(r)],stdout=log,stderr=subprocess.STDOUT)
