"""Delete one run's motion-frames after its 3 review videos are verified and cover the full timeline (user-authorized 2026-11-05)."""
import json, shutil, hashlib, sys, time
from pathlib import Path
r = Path(sys.argv[1]); mf = r/'motion-frames'
files = [f for f in mf.iterdir() if f.is_file()] if mf.is_dir() else []
if any(f.name.startswith('chunk-') for f in files): print('kept: chunk archives contain original motion evidence', r); sys.exit(0)
if not files: sys.exit(0)
vr, vm, tl = r/'review-video/video-report.json', r/'review-video/video-time-map.json', r/'motion-timeline.jsonl'
if not (vr.exists() and vm.exists() and tl.exists()): print('kept: no verified video/map', r); sys.exit(0)
vids = json.loads(vr.read_text()).get('videos', [])
ok = len(vids) == 3 and all(v.get('fully_decoded') and (r/'review-video'/v['file']).stat().st_size > 0 for v in vids)
mapping = json.loads(vm.read_text())['mapping']; n = sum(1 for _ in open(tl))
if not ok or len(mapping) != n or len(files) != 3*n: print('kept: coverage mismatch', r); sys.exit(0)
# v0.4.21: the videos must also have the length of the timeline they were built from (render_review_video.py records it).
# Reports written before v0.4.21 do not carry this check; their frames are kept until the video is rendered again.
if not all(v.get('duration_matches_timeline') is True for v in vids): print('kept: video length not verified against the timeline', r); sys.exit(0)
span = mapping[-1]['sim_time_s'] - mapping[0]['sim_time_s'] if len(mapping) > 1 else 0
size = sum(f.stat().st_size for f in files)
(r/'motion-frames-deletion.json').write_text(json.dumps({'authorized_by': 'user 2026-11-05', 'time': time.time(), 'deleted_files': len(files), 'bytes': size,
    'timeline_frames': n, 'merged_frames_est_at_25fps': max(0, n-(round(span*25)+1)),
    'videos_sha256': {v['camera']: hashlib.sha256((r/'review-video'/v['file']).read_bytes()).hexdigest() for v in vids},
    'limitation': 'lossy %s CRF18, 25 fps CFR at 1x sim time; denser source frames merged; pixels not recoverable' % {'h264': 'H.264', 'hevc': 'HEVC'}.get(vids[0].get('codec'), 'HEVC')}, indent=1))
shutil.rmtree(mf); print('deleted', r, size)
