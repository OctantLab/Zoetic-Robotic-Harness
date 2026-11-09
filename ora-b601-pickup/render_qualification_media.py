"""Review media for host qualification, without inventing an LLM trial report."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from PIL import Image, ImageDraw, ImageFont


def render(run):
    run=Path(run).resolve();root=Path(__file__).resolve().parents[2]
    timeline=run/'execution-capture/timeline.jsonl';rows=[json.loads(v) for v in timeline.read_text().splitlines()]
    out=run/'qualification-media';out.mkdir(exist_ok=True)
    groups={}
    for row in rows:
        if row.get('action_id'):groups.setdefault((row['round_index'],row['action_id']),[]).append(row)
    parts=[];segments=[];duration=0.
    for (_,aid),group in groups.items():
        start=duration
        for left,right in zip(group,group[1:]):
            dt=right['sim_time_s']-left['sim_time_s']
            if dt>0:parts.append((left,dt));duration+=dt
        if duration>start:segments.append(dict(action_id=aid,video_start_s=start,video_end_s=duration,
            sim_start_s=group[0]['sim_time_s'],sim_end_s=group[-1]['sim_time_s']))
    manifest=dict(mode='motion_only',clock='simulation_seconds',speed=1,expected_duration_s=duration,
        segments=segments,no_motion=not bool(parts),source_resolution=[640,480],output_resolution=[1280,960],
        waiting_frames_added=False,hold_note='Post-action hold evidence is in observations/private assessment, not added to motion video.',videos=[])
    ffmpeg=root/'.tools/cuda128/bin/ffmpeg';ffprobe=root/'.tools/cuda128/bin/ffprobe'
    if parts:
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22)
        frames=out/'frames';frames.mkdir(exist_ok=True)
        for camera in ('head','left_wrist','right_wrist'):
            target=out/f'{camera}-motion-h265.mp4'
            if not target.exists():
                entries=[]
                for i,(row,dt) in enumerate(parts):
                    source=timeline.parent/row['images'][camera]['path']
                    im=Image.open(source).convert('RGB');scale=min(1280/im.width,904/im.height)
                    im=im.resize((round(im.width*scale),round(im.height*scale)))
                    canvas=Image.new('RGB',(1280,960));canvas.paste(im,((1280-im.width)//2,(904-im.height)//2))
                    ImageDraw.Draw(canvas).text((18,918),f'{camera} | project {row["captured_unix_s"]-rows[0]["captured_unix_s"]:.3f}s | sim {row["sim_time_s"]:.3f}s | frame {row["capture_index"]}',font=font,fill='white')
                    frame=frames/f'{camera}-{i:05d}.jpg';canvas.save(frame,quality=75)
                    entries.extend(["file '"+str(frame).replace("'","'\\''")+"'",f'duration {dt:.9f}'])
                entries.append(entries[-2]);playlist=out/f'{camera}.ffconcat'
                playlist.write_text('ffconcat version 1.0\n'+'\n'.join(entries)+'\n')
                temp=out/f'{camera}.encoding.mp4'
                subprocess.run([str(ffmpeg),'-nostdin','-v','error','-n','-f','concat','-safe','0','-i',str(playlist),
                    '-t',str(duration),'-vf','fps=25','-c:v','libx265','-preset','fast','-crf','25',
                    '-x265-params','log-level=error:pools=2','-tag:v','hvc1','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)],check=True)
                temp.rename(target)
            probe=json.loads(subprocess.check_output([str(ffprobe),'-v','error','-select_streams','v:0',
                '-show_entries','stream=codec_name,width,height:format=duration','-of','json',str(target)]))
            stream=probe['streams'][0]
            assert (stream['codec_name'],stream['width'],stream['height'])==('hevc',1280,960)
            assert abs(float(probe['format']['duration'])-duration)<=.05
            subprocess.run([str(ffmpeg),'-nostdin','-v','error','-i',str(target),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            manifest['videos'].append(dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                probe=probe,complete_decode=True))
    (out/'media-verification.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args()
    print(json.dumps(render(a.run),indent=2))
