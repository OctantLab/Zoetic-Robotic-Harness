"""Review only command-active capture segments; never extend frames over CLI waits.

Retains original JPEG pixels/footer. Within each segment, playback follows
simulation time at 1x, excluding rendering/capture and CLI wall-clock overhead.
No private truth or model input is used/changed by this host-only exporter.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from sparse_video import encode
from broker import atomic_json


def motion_rows(records, camera):
    groups=[]
    for r in records:
        sid=r.get('motion_segment_id')
        if sid is None:continue
        if not groups or groups[-1][0]!=sid:groups.append((sid,[]))
        groups[-1][1].append(r)
    ids=[g[0] for g in groups]
    if len(ids)!=len(set(ids)):raise ValueError('Noncontiguous segment ID')
    rows=[];segments=[];cursor=0
    for sid,group in groups:
        stamps=[r['timestamp_ns'] for r in group]
        if any(b<=a for a,b in zip(stamps,stamps[1:])):raise ValueError('Nonmonotonic segment')
        sim=[r['simulation_seconds'] for r in group]
        if any(not math.isfinite(t) for t in sim) or any(b<a for a,b in zip(sim,sim[1:])):
            raise ValueError('Invalid or decreasing simulation clock')
        duration_ms=round((sim[-1]-sim[0])*1000)
        if duration_ms<2:continue  # No advancing simulation interval to show.
        duration=duration_ms*1_000_000
        # MP4 millisecond resolution: keep the latest capture in each time bin.
        # Represent the terminal state in the final millisecond, without adding
        # invented simulation time or losing it at the next segment's cut.
        samples={}
        for r,t in zip(group,sim):
            ms=min(duration_ms-1,round((t-sim[0])*1000))
            samples[ms]={'path':r['cameras'][camera], 'timestamp_ns':cursor+ms*1_000_000}
        rows.extend(samples.values())
        segments.append({'id':sid,'video_start_s':cursor/1e9,'duration_s':duration/1e9,
                         'source_start_ns':stamps[0],'source_end_ns':stamps[-1],
                         'simulation_start_s':group[0]['simulation_seconds'],
                         'simulation_end_s':group[-1]['simulation_seconds'],
                         'terminal_capture':bool(group[-1].get('motion_segment_terminal')),
                         'samples':len(group),'encoded_source_samples':len(samples),
                         'simulation_duration_s':sim[-1]-sim[0],
                         'wall_capture_duration_s':(stamps[-1]-stamps[0])/1e9})
        cursor+=duration
    return rows,cursor,segments


def finalize(root, output_root=None):
    root=Path(root);results=[]
    if output_root:
        output_root=Path(output_root).resolve()
        output_root.mkdir(parents=True,exist_ok=True)
    trials=sorted(p for p in root.glob('seed-*') if p.is_dir()) if not (root/'simulator').is_dir() else [root]
    for trial in trials:
        clock=json.loads((trial/'project_timeline.json').read_text())
        if 'end_ns' not in clock:raise ValueError('Completed project timeline required')
        index=trial/'simulator/videos/sparse-captures.jsonl'
        records=[json.loads(s) for s in index.read_text().splitlines() if s.strip()]
        records=[r for r in records if clock['start_ns']<=r['timestamp_ns']<=clock['end_ns']]
        if not records or any('motion_segment_id' not in r for r in records):
            raise ValueError('Explicit motion segment metadata required')
        fingerprint=hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()
        for camera in ('fixed','wrist'):
            rows,end,segments=motion_rows(records,camera)
            if not rows:
                results.append({'camera':camera,'status':'no_motion','path':None,'duration_seconds':0})
                continue
            destination=Path(output_root)/trial.name if output_root else index.parent
            output=destination/f'{camera}-motion-simtime.mp4'
            if output.exists():
                prior=json.loads(output.with_suffix('.timeline.json').read_text())
                if prior.get('capture_index_sha256')!=fingerprint or prior.get('time_basis')!='simulation_seconds':raise ValueError('Existing video evidence mismatch')
                results.append(prior);continue
            report=encode(rows,0,end,output)
            report.update(camera=camera,video_mode='motion_only',time_basis='simulation_seconds',playback_rate=1.0,
                          waiting_policy='omit all inter-segment CLI/idle waits',startup_policy='omit startup',
                          footer_clock='unchanged original capture project/simulation time; jumps at cuts',
                          source_project_start_ns=clock['start_ns'],source_project_end_ns=clock['end_ns'],
                          project_start_ns=None,project_end_ns=None,segments=segments,
                          capture_index_sha256=fingerprint)
            atomic_json(output.with_suffix('.timeline.json'),report);results.append(report)
    atomic_json((Path(output_root) if output_root else root)/'motion-video-report.json',{'status':'complete','video_mode':'motion_only','time_basis':'simulation_seconds','videos':results})
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output-root',type=Path);a=p.parse_args();finalize(a.root,a.output_root)
