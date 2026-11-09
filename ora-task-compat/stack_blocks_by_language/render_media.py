"""CPU-only motion_only H265; PTS comes from simulation seconds per action."""
import argparse,json,subprocess,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import require_data_path
sys.path.insert(0,str(ROOT/'work/ora-b601-pickup'))
from bootstrap import bind_process_paths

def save(p,v):
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--delivery-1280',action='store_true');parser.add_argument('--remove-encoded-staging',action='store_true');args=parser.parse_args();run=require_data_path(args.run)
    bind_process_paths(run/'runtime')
    source=run/'execution-capture';rows=[json.loads(x) for x in (source/'timeline.jsonl').read_text().splitlines()]
    actions={}
    for r in rows:
        if r['action_id'] is not None:actions.setdefault(r['action_id'],[]).append(r)
    dest=run/'media';dest.mkdir(exist_ok=True);mapping=[];offset=0.
    for action,records in actions.items():
        # At identical simulation time retain the last actual acquisition.
        by_time={r['sim_time_s']:r for r in records};records=[by_time[t] for t in sorted(by_time)]
        for i,r in enumerate(records[:-1]):
            duration=records[i+1]['sim_time_s']-r['sim_time_s']
            if duration<=0:continue
            mapping.append({'action_id':action,'capture_index':r['capture_index'],'simulation_seconds':r['sim_time_s'],
                'captured_unix_s':r['captured_unix_s'],'video_pts_s':offset,'duration_s':duration,'images':r['images']})
            offset+=duration
    if not mapping:save(dest/'media.json',{'status':'no_motion'});return
    videos=[];start=min(r['captured_unix_s'] for r in rows)
    epoch_source='first_capture'
    for name in ('diagnostic-request.json','request.json'):
        request=run/name
        if request.exists() and 'created_unix' in json.loads(request.read_text()):
            start=json.loads(request.read_text())['created_unix'];epoch_source=name;break
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20) if args.delivery_1280 else None
    for camera in ('head','left_wrist','right_wrist'):
        directory=dest/camera;directory.mkdir(exist_ok=True);parts=['ffconcat version 1.0']
        native=None;created=[]
        for i,r in enumerate(mapping):
            image=Image.open(source/r['images'][camera]['path']).convert('RGB');native=image.size
            if args.delivery_1280:
                frame=Image.new('RGB',(1280,960),'#151b25');shown=ImageOps.contain(image,(1280,904),Image.Resampling.BICUBIC)
                frame.paste(shown,((1280-shown.width)//2,(904-shown.height)//2));footer_y=904
            else:
                frame=Image.new('RGB',(image.width,image.height+56),'#151b25');frame.paste(image,(0,0));footer_y=image.height
            draw=ImageDraw.Draw(frame)
            draw.text((8,footer_y+3),f'{camera} | project {r["captured_unix_s"]-start:.3f}s | simulation {r["simulation_seconds"]:.3f}s',fill='white',font=font)
            draw.text((8,footer_y+29),'host diagnostic | motion_only | simulation 1x'+(' | native 640x480' if args.delivery_1280 else ''),fill='white',font=font)
            path=directory/(f'{i:06d}.jpg' if args.delivery_1280 else f'{i:06d}.png')
            if args.delivery_1280:frame.save(path,quality=75)
            else:frame.save(path)
            created.append(path)
            duration=r['duration_s']-(.004 if i==len(mapping)-1 else 0.)
            parts.extend(["file '"+str(path)+"'",'option framerate 250',f'duration {duration:.9f}'])
        parts.extend(["file '"+str(path)+"'",'option framerate 250'])
        concat=directory/'frames.ffconcat';concat.write_text('\n'.join(parts)+'\n')
        target=dest/(camera+'-motion-only.mp4')
        cmd=[str(ROOT/'.tools/cuda128/bin/ffmpeg'),'-v','error','-y','-safe','0','-i',str(concat),'-t',f'{offset:.9f}','-fps_mode','vfr','-enc_time_base','1/250','-c:v','libx265','-bf','0','-preset','fast','-crf','24','-x265-params','log-level=error:pools=4','-tag:v','hvc1','-video_track_timescale','250000','-pix_fmt','yuv420p',str(target)]
        subprocess.run(cmd,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        probe=json.loads(subprocess.check_output([str(ROOT/'.tools/cuda128/bin/ffprobe'),'-v','error','-show_streams','-show_format','-of','json',str(target)],text=True))
        assert abs(float(probe['format']['duration'])-offset)<=.0041,'video duration differs from simulation timeline'
        subprocess.run([str(ROOT/'.tools/cuda128/bin/ffmpeg'),'-v','error','-i',str(target),'-f','null','-'],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        videos.append({'camera':camera,'path':str(target),'native_resolution':list(native),'video_resolution':list(frame.size),
            'codec':probe['streams'][0]['codec_name'],'duration_s':float(probe['format']['duration']),'fully_decoded':True,
            'reconstructible_encoding_staging_removed':args.remove_encoded_staging,'encoding_staging_frames':len(created)})
        # These files were generated above from retained originals solely for
        # the encoder. Never delete source execution captures or numeric data.
        if args.remove_encoded_staging:
            for path in created:path.unlink()
    save(dest/'time-mapping.json',mapping)
    save(dest/'media.json',{'status':'complete','mode':'motion_only','timing':'per-action simulation_seconds 1x','expected_motion_seconds':offset,
        'time_quantization':'ffconcat image demuxer and encoder time base 1/250 second; simulation-step timing','lossy':True,
        'raw_evidence_retained':True,'not_full_original_RGB_archive':True,'project_time_epoch_unix':start,'project_time_epoch_source':epoch_source,
        'display_upscaled':args.delivery_1280,'delivery_jpeg_quality':75 if args.delivery_1280 else None,
        'footer_height_px':56,'display_only_exclude_from_geometry':True,'videos':videos})
    print(json.dumps(videos),flush=True)
if __name__=='__main__':main()
