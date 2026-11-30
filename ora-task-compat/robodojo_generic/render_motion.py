"""Derived H265 motion_only media at 1x simulation time; preserves raw frames."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import tempfile
from motion_chunks import open_frame, recover
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import require_data_path


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args()
    run=require_data_path(args.run)
    sys.path.insert(0,str(ROOT/'work/ora-b601-pickup'))
    from bootstrap import bind_process_paths
    from formal_io import save
    save(run/'video-process-paths.json',bind_process_paths(run/'runtime/video'))
    if any((run/"motion-frames").glob("chunk-*.sqlite")):
        recover(run)
    rows=[json.loads(line) for line in (run/'motion-timeline.jsonl').read_text().splitlines()]
    groups={}
    for row in rows:groups.setdefault(row['action_id'],[]).append(row)
    timeline=[];clock=0.
    for action,frames in groups.items():
        by_time={r['simulation_seconds']:r for r in frames}
        ordered=sorted(by_time.items())
        if len(ordered)<2:continue
        start=ordered[0][0];end=ordered[-1][0]
        for t,row in ordered:timeline.append({'pts_s':clock+t-start,'source':row})
        clock+=end-start
    # Two action boundary images can share PTS. The later boundary wins; all
    # original captures remain in the complete source timeline.
    timeline=list({round(row['pts_s'],9):row for row in timeline}.values())
    timeline.sort(key=lambda r:r['pts_s'])
    videos=[]
    for camera in ('head','left_wrist','right_wrist'):
        with tempfile.TemporaryDirectory(dir=run/'runtime/video') as staging:
            lines=['ffconcat version 1.0']
            for i,row in enumerate(timeline):
                path=run/row['source']['paths'][camera]
                if path.parent.suffix == '.zip':
                    extracted = Path(staging) / path.name
                    with open_frame(path, row['source']['frame_hashes'][camera]) as source:
                        extracted.write_bytes(source.read())
                    path = extracted
                lines.append("file '"+str(path).replace("'","'\\''")+"'")
                lines.append('option framerate 250')
                if i+1<len(timeline):lines.append(f"duration {timeline[i+1]['pts_s']-row['pts_s']:.9f}")
            concat=Path(staging)/(camera+'-motion.ffconcat');concat.write_text('\n'.join(lines)+'\n')
            video=run/(camera+'-motion-only.mp4')
            subprocess.run([str(ROOT/'.tools/cuda128/bin/ffmpeg'),'-hide_banner','-loglevel','warning','-y','-safe','0','-f','concat','-i',str(concat),
                '-fps_mode','vfr','-enc_time_base','1/250','-c:v','libx265','-bf','0','-preset','fast','-crf','25',
                '-x265-params','pools=2:log-level=error','-pix_fmt','yuv420p','-tag:v','hvc1','-video_track_timescale','250000',str(video)],check=True)
        probe=json.loads(subprocess.check_output([str(ROOT/'.tools/cuda128/bin/ffprobe'),'-v','error','-show_streams','-show_format','-of','json',str(video)],text=True))
        stream=probe['streams'][0]
        assert (stream['codec_name'],stream['width'],stream['height'])==('hevc',640,536)
        assert abs(float(probe['format']['duration'])-clock)<=.008,'video duration differs from simulation timeline'
        subprocess.run([str(ROOT/'.tools/cuda128/bin/ffmpeg'),'-v','error','-i',str(video),'-fps_mode','passthrough','-enc_time_base','1/250','-f','null','-'],check=True)
        videos.append({'camera':camera,'path':str(video),'decode_verified':True,'probe':probe})
    output={'mode':'motion_only','codec':'H265/MP4','speed':1,'timing_basis':'actual simulation_seconds within each action',
        'expected_duration_s':clock,'source_frame_count':len(rows),'encoded_frame_count':len(timeline),
        'resolution':[640,536],'original_camera_resolution':[640,480],'added_timestamp_bar_px':56,
        'lossy':True,'original_frames_retained':True,'does_not_archive_all_observation_RGB':True,
        'mapping':timeline,'videos':videos}
    temp=run/'video-manifest.json.tmp';temp.write_text(json.dumps(output,indent=2));temp.replace(run/'video-manifest.json')
    print(json.dumps({'run':str(run),'expected_duration_s':clock,'videos':[v['path'] for v in videos]},indent=2))


if __name__=='__main__':main()
