"""H.265 MP4 review from sparse captures, on an explicit project clock.

No idle-frame image duplication. Startup has a labelled blank card, never a
future observation backdated as evidence. Frames are held until the next capture.
"""
from pathlib import Path
import json,subprocess,tempfile
from PIL import Image,ImageDraw
from media import find_ffmpeg


def schedule(rows,start_ns,end_ns):
    if type(start_ns) is not int or type(end_ns) is not int or end_ns<=start_ns:
        raise ValueError('Invalid project interval')
    if not rows: raise ValueError('No recorded frames')
    stamps=[r['timestamp_ns'] for r in rows]
    if any(type(t) is not int for t in stamps) or any(b<=a for a,b in zip(stamps,stamps[1:])):
        raise ValueError('Capture times must increase')
    if stamps[0]<start_ns or stamps[-1]>end_ns:raise ValueError('Capture outside project interval')
    # Millisecond track resolution; samples closer than 1ms cannot be represented.
    pts=[round((t-start_ns)/1e6) for t in stamps]
    end=round((end_ns-start_ns)/1e6)
    if end<2 or any(b<=a for a,b in zip(pts,pts[1:])):raise ValueError('Sub-millisecond timeline')
    result=[dict(path=str(Path(r['path']).resolve()),pts_ms=t) for r,t in zip(rows,pts)]
    if result[0]['pts_ms']>0:result.insert(0,dict(path=None,pts_ms=0))
    # A terminal sample gives MP4 an exact last-frame duration of 1ms.
    terminal_path=result[-1]['path']
    result=[r for r in result if r['pts_ms']<end-1]
    if not result:raise ValueError('Recording interval too short')
    result.append(dict(path=terminal_path,pts_ms=end-1))
    return result,end


def encode(rows,start_ns,end_ns,output,*,ffmpeg=None):
    points,duration=schedule(rows,start_ns,end_ns)
    output=Path(output)
    if output.suffix!='.mp4':raise ValueError('Use MP4')
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with Image.open(rows[0]['path']) as im:size=im.size
    with tempfile.TemporaryDirectory(prefix='b601-sparse-') as tmp:
        tmp=Path(tmp)
        card=tmp/'startup.jpg'
        im=Image.new('RGB',size,(15,22,30));ImageDraw.Draw(im).text((30,30),'PROJECT START - waiting for first camera capture',fill='white');im.save(card,quality=75)
        lines=['ffconcat version 1.0']
        for i,p in enumerate(points):
            path=p['path'] or str(card)
            # ffconcat single quote escaping, including spaces in migrated storage.
            escaped=path.replace("'", "'\\''")
            lines += [f"file '{escaped}'",'option framerate 1000']
            if i+1<len(points):lines.append(f"duration {(points[i+1]['pts_ms']-p['pts_ms'])/1000:.3f}")
        manifest=tmp/'frames.ffconcat';manifest.write_text('\n'.join(lines)+'\n')
        partial=output.with_suffix('.partial.mp4')
        cmd=[find_ffmpeg(ffmpeg),'-nostdin','-y','-v','error','-f','concat','-safe','0','-i',str(manifest),'-an','-fps_mode','vfr','-enc_time_base','1:1000','-c:v','libx265','-preset','ultrafast','-x265-params','pools=2:frame-threads=1:bframes=0:log-level=error','-pix_fmt','yuv420p','-tag:v','hvc1','-video_track_timescale','1000','-movflags','+faststart','-t',f'{duration/1000:.3f}',str(partial)]
        subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        partial.replace(output)
    report={'path':str(output),'codec':'hevc','container':'mp4','sample_count':len(rows),'encoded_sample_count':len(points),'project_start_ns':start_ns,'project_end_ns':end_ns,'duration_seconds':duration/1000,'timestamp_quantization_seconds':.001,'waiting_policy':'hold previous capture; no repeated screenshots','startup_policy':'labelled blank until first capture','footer_clock':'capture time; playback timeline is project elapsed time'}
    output.with_suffix('.timeline.json').write_text(json.dumps(report,indent=2))
    return report
