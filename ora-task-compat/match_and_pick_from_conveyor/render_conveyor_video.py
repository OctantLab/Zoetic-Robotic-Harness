"""CPU-only 1 Hz sampled conveyor review, 1x simulated time; original frames retained."""
from pathlib import Path
import hashlib,json,subprocess,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup')]
from isaac_storage import require_data_path
run=require_data_path(sys.argv[1])
from bootstrap import bind_process_paths
bind_process_paths(run/'runtime')
from PIL import Image,ImageDraw,ImageFont
frames=json.loads((run/'media-frames.json').read_text())
start_label=('belt-overhead-empty-approach' if any(r['label']=='belt-overhead-empty-approach' for r in frames) else 'action-6')
rows=[r for r in frames if r['label']==start_label or (r['label'].startswith('belt-') and r['label'][5:].isdigit())]
rows.sort(key=lambda r:r['simulation_seconds']);duration=rows[-1]['simulation_seconds']-rows[0]['simulation_seconds']
out=run/'qualification-media';out.mkdir(exist_ok=True);folder=out/'conveyor-frames';folder.mkdir(exist_ok=True)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22);entries=[];mapping=[]
for i,(left,right) in enumerate(zip(rows,rows[1:])):
    source=Path(left['root'])/'head.png';im=Image.open(source).convert('RGB');scale=min(1280/im.width,904/im.height);im=im.resize((round(im.width*scale),round(im.height*scale)))
    canvas=Image.new('RGB',(1280,960));canvas.paste(im,((1280-im.width)//2,(904-im.height)//2))
    ImageDraw.Draw(canvas).text((16,917),f'head | project {left["project_seconds"]:.3f}s | sim {left["simulation_seconds"]:.3f}s | sampled 1 Hz',font=font,fill='white')
    p=folder/f'{i:04d}.jpg';canvas.save(p,quality=75)
    dt=right['simulation_seconds']-left['simulation_seconds'];entries.extend([f"file '{p}'",f'duration {dt:.9f}'])
    mapping.append({'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'simulation_seconds':left['simulation_seconds'],'project_seconds':left['project_seconds'],'video_seconds':left['simulation_seconds']-rows[0]['simulation_seconds'],'duration_s':dt})
entries.append(entries[-2]);playlist=out/'conveyor.ffconcat';playlist.write_text('ffconcat version 1.0\n'+'\n'.join(entries)+'\n')
target=out/'head-conveyor-sampled-h265.mp4';tmp=out/'head-conveyor.encoding.mp4';ffmpeg=ROOT/'.tools/cuda128/bin/ffmpeg';ffprobe=ROOT/'.tools/cuda128/bin/ffprobe'
subprocess.run([str(ffmpeg),'-nostdin','-v','error','-y','-f','concat','-safe','0','-i',str(playlist),'-t',str(duration),'-vf','fps=25','-c:v','libx265','-preset','fast','-crf','25','-x265-params','log-level=error:pools=2','-tag:v','hvc1','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True);tmp.replace(target)
probe=json.loads(subprocess.check_output([str(ffprobe),'-v','error','-show_entries','stream=codec_name,width,height:format=duration','-of','json',str(target)]));assert abs(float(probe['format']['duration'])-duration)<.05
subprocess.run([str(ffmpeg),'-nostdin','-v','error','-i',str(target),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
meta={'mode':'motion_only','speed':1,'clock':'simulation_seconds','source_sampling_hz':1,'source_resolution':[640,480],'output_resolution':[1280,960],'duration_s':duration,'mapping':mapping,'video':str(target),'probe':probe,'complete_decode':True,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'claim_boundary':'sampled 1 Hz review; holds source images between samples, not full original-frame coverage or continuous collision evidence; no source deleted'}
p=out/'conveyor-media-verification.json';t=p.with_suffix('.json.tmp');t.write_text(json.dumps(meta,indent=2));t.replace(p);print(json.dumps({k:v for k,v in meta.items() if k!='mapping'},indent=2))
