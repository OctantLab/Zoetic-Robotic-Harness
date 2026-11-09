"""CPU-only evidence and H265 review media, after the GPU worker exits."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup')]
from launch import save,digest
from isaac_storage import require_data_path


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args()
    run=require_data_path(args.run)
    from bootstrap import bind_process_paths
    bind_process_paths(run/'runtime')
    from PIL import Image,ImageDraw,ImageFont
    contacts={};kinds=Counter();errors=[]
    archives=[run/'private-drive-diagnostics/physics.jsonl.gz',run/'private-object-contacts.jsonl.gz']
    for archive in archives:
        if not archive.exists():continue
        try:
            with gzip.open(archive,'rt') as stream:
                for line in stream:
                    row=json.loads(line);kinds[str(row.get('kind','object-contact'))]+=1
                    if 'actor0' not in row:continue
                    key=(row['actor0'],row['actor1'])
                    pair=contacts.setdefault(key,dict(actor0=key[0],actor1=key[1],samples=0,separation_samples=0,
                        min_separation_m=None,peak_normal_force_N=None,physics_steps=set(),sources=set(),round_indexes=set(),contact_identity_revalidated_after_reset=True))
                    pair['samples']+=1;pair['sources'].add(row.get('source',archive.name))
                    pair['round_indexes'].add(row.get('round_index',0))
                    if archive.name=='private-object-contacts.jsonl.gz' and row.get('round_index',0)>0:
                        pair['contact_identity_revalidated_after_reset']=False
                    if row.get('physics_step') is not None:pair['physics_steps'].add((row.get('round_index',0),row['physics_step']))
                    separation=row.get('separations_m',[])
                    force=row.get('normal_forces_N',[])
                    for c in row.get('contacts',[]):
                        if c.get('separation_m') is not None:separation.append(c['separation_m'])
                        if c.get('normal_force_N') is not None:force.append(c['normal_force_N'])
                    import numpy as np
                    separation=np.asarray(separation).flatten().tolist();force=np.asarray(force).flatten().tolist()
                    if separation:
                        pair['separation_samples']+=len(separation)
                        pair['min_separation_m']=min(separation+[pair['min_separation_m']]) if pair['min_separation_m'] is not None else min(separation)
                    if force:pair['peak_normal_force_N']=max(abs(x) for x in force+[pair['peak_normal_force_N'] or 0])
        except Exception as exc:errors.append(dict(archive=str(archive),error=repr(exc)))
    for pair in contacts.values():
        pair['sampled_physics_steps']=len(pair['physics_steps']);pair['sampled_duration_s']=len(pair['physics_steps'])*.004
        pair['sources']=sorted(pair['sources']);del pair['physics_steps']
        pair['round_indexes']=sorted(pair['round_indexes'])
    save(run/'contact-audit-complete-archives.json',dict(pairs=list(contacts.values()),record_counts=dict(kinds),errors=errors,
        complete_no_penetration_certificate=False,scope='sampled original colliders; callback missing separation stays unknown; visual mesh intersection and unsampled high-speed tunnelling not certified',
        reset_contact_scope='Object contact filters were created for round 0. After reset respawns static geometry, their identity mapping was not requalified; round>0 object pair labels are retained raw but cannot establish contact identity.'))
    timeline=run/'execution-capture/timeline.jsonl'
    if not timeline.exists():
        print('No action timeline; contact audit saved');return
    rows=[json.loads(s) for s in timeline.read_text().splitlines()]
    capture_manifest=json.loads((timeline.parent/'manifest.json').read_text())
    capture_identity=capture_manifest.get('identity',{})
    identity_check=dict(expected_run_id=run.name,recorded_run_id=capture_identity.get('run_id'),
        expected_source_manifest_sha256=digest(run/'source-manifest.json'),recorded_source_manifest_sha256=capture_identity.get('source_manifest_sha256'))
    identity_check['passed']=(identity_check['expected_run_id']==identity_check['recorded_run_id'] and
        identity_check['expected_source_manifest_sha256']==identity_check['recorded_source_manifest_sha256'])
    groups={}
    for row in rows:
        if row.get('action_id'):groups.setdefault((row['round_index'],row['action_id']),[]).append(row)
    parts=[];segments=[];duration=0.
    for (_,aid),group in groups.items():
        start=duration
        for left,right in zip(group,group[1:]):
            delta=right['sim_time_s']-left['sim_time_s']
            if delta>0:parts.append((left,delta));duration+=delta
        if duration>start:segments.append(dict(action_id=aid,video_start_s=start,video_end_s=duration,
            sim_start_s=group[0]['sim_time_s'],sim_end_s=group[-1]['sim_time_s']))
    media=run/'qualification-media';media.mkdir(exist_ok=True)
    manifest=dict(mode='motion_only',clock='simulation_seconds',speed=1.,expected_duration_s=duration,
        segments=segments,source_resolution=[640,480],output_resolution=[1280,960],
        derived_review_only=True,original_observations_retained=True,waiting_frames_added=False,
        timestamps='source capture project and simulation time; source pixels retained above derived timebar',videos=[])
    manifest['source_capture_identity']=identity_check
    manifest['capture_completeness']={key:capture_manifest.get(key) for key in ('status','frame_count','unwritten_frames','dropped_by_reason','error')}
    manifest['postprocessor_sha256']=digest(__file__)
    ffmpeg=ROOT/'.tools/cuda128/bin/ffmpeg';ffprobe=ROOT/'.tools/cuda128/bin/ffprobe'
    if parts:
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
        frames=media/'frames';frames.mkdir(exist_ok=True)
        for camera in ('head','left_wrist','right_wrist'):
            entries=[]
            for i,(row,delta) in enumerate(parts):
                source=timeline.parent/row['images'][camera]['path'];im=Image.open(source).convert('RGB')
                scale=min(1280/im.width,904/im.height);im=im.resize((round(im.width*scale),round(im.height*scale)))
                canvas=Image.new('RGB',(1280,960));canvas.paste(im,((1280-im.width)//2,(904-im.height)//2))
                ImageDraw.Draw(canvas).text((12,920),f'{camera} | project {row["captured_unix_s"]-rows[0]["captured_unix_s"]:.3f}s | sim {row["sim_time_s"]:.3f}s | diagnostic',font=font,fill='white')
                frame=frames/f'{camera}-{i:05d}.jpg';canvas.save(frame,quality=75)
                entries.extend(["file '"+str(frame).replace("'","'\\''")+"'",f'duration {delta:.9f}'])
            entries.append(entries[-2]);playlist=media/f'{camera}.ffconcat'
            playlist.write_text('ffconcat version 1.0\n'+'\n'.join(entries)+'\n')
            temp=media/f'{camera}.encoding.mp4';target=media/f'{camera}-motion-h265.mp4'
            if not target.exists():
                subprocess.run([str(ffmpeg),'-nostdin','-v','error','-n','-f','concat','-safe','0','-i',str(playlist),'-t',str(duration),
                    '-vf','fps=25','-c:v','libx265','-preset','fast','-crf','25','-x265-params','log-level=error:pools=2',
                    '-tag:v','hvc1','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)],check=True)
                temp.replace(target)
            probe=json.loads(subprocess.check_output([str(ffprobe),'-v','error','-select_streams','v:0','-show_entries',
                'stream=codec_name,width,height:format=duration','-of','json',str(target)]))
            stream=probe['streams'][0]
            assert (stream['codec_name'],stream['width'],stream['height'])==('hevc',1280,960)
            assert abs(float(probe['format']['duration'])-duration)<=.05
            subprocess.run([str(ffmpeg),'-nostdin','-v','error','-i',str(target),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            manifest['videos'].append(dict(path=str(target),sha256=digest(target),probe=probe,complete_decode=True))
            print('VERIFIED_VIDEO',target,flush=True)
    save(media/'media-verification.json',manifest)
    print(json.dumps(dict(duration_s=duration,segments=len(segments),contact_pairs=len(contacts),videos=len(manifest['videos']))))


if __name__=='__main__':main()
