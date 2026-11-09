"""H.265 MP4 on project time; supports sparse new and legacy dense recordings."""
import argparse,json,tempfile,time
from pathlib import Path
import numpy as np
from PIL import Image
from sparse_video import encode
from broker import atomic_json


def finalize(root):
 root=Path(root);results=[]
 trials=sorted(root.glob('seed-*')) if not (root/'simulator').is_dir() else [root]
 for trial in trials:
  timeline_path=trial/'project_timeline.json'
  timeline=json.loads(timeline_path.read_text()) if timeline_path.exists() else None
  sparse=trial/'simulator/videos/sparse-captures.jsonl'
  if sparse.exists():
   if not timeline or 'end_ns' not in timeline:raise ValueError('Completed project timeline required')
   records=[json.loads(s) for s in sparse.read_text().splitlines() if s.strip()]
   records=[r for r in records if timeline['start_ns']<=r['timestamp_ns']<=timeline['end_ns']]
   for camera in ('fixed','wrist'):
    rows=[{'path':r['cameras'][camera],'timestamp_ns':r['timestamp_ns']} for r in records]
    output=sparse.parent/f'{camera}-wallclock.mp4'
    if output.exists():
     prior=json.loads(output.with_suffix('.timeline.json').read_text())
     if prior['project_start_ns']!=timeline['start_ns'] or prior['project_end_ns']!=timeline['end_ns']:raise ValueError('Existing video belongs to another interval')
     results.append(prior)
    else:results.append(encode(rows,timeline['start_ns'],timeline['end_ns'],output))
  else:
   # Legacy files have only capture timestamps: explicitly report capture span,
   # never infer missing project boundaries from a rounded duration.
   for index in sorted((trial/'simulator/videos').glob('*-continuous.mkv.frames.jsonl')):
    records=[json.loads(s) for s in index.read_text().splitlines() if s.strip()]
    if not records:continue
    with tempfile.TemporaryDirectory(prefix='b601-legacy-') as tmp:
     rows=[]
     for i,r in enumerate(records):
      p=Path(tmp)/f'{i:08}.png';Image.fromarray(np.load(r['rgb']['path'],allow_pickle=False)).save(p)
      rows.append({'path':str(p),'timestamp_ns':r['capture_timestamp_ns']})
     start=timeline['start_ns'] if timeline else rows[0]['timestamp_ns']
     end=timeline['end_ns'] if timeline else rows[-1]['timestamp_ns']+40_000_000
     output=index.with_name(index.name.replace('-continuous.mkv.frames.jsonl','-wallclock.mp4'))
     result=encode(rows,start,end,output);result['time_basis']='project clock' if timeline else 'legacy capture span only'
     results.append(result)
 atomic_json(root/'wallclock-video-report.json',{'status':'complete','videos':results})
 return results

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--wait',action='store_true');args=p.parse_args()
 if args.wait:
  while not (args.root/'parallel_report.json').exists():time.sleep(5)
 try:finalize(args.root)
 except Exception as exc:
  atomic_json(args.root/'wallclock-video-error.json',{'error_type':type(exc).__name__,'message':str(exc)})
  raise
