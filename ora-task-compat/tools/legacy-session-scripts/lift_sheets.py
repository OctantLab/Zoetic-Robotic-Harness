"""Per run: video frames around each object's maximum lift (head + nearest wrist), for visual grasp verification."""
import gzip, json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

G = Path('/srv/zrh/.isaac-test-data/work/ora-task-compat/generic')
PAD = {'arx_x5': .1501, 'b601': -.0075}


def frame_at(video, idx, tmp):
    FF = '/srv/zrh/.tools/cuda128/bin/ffmpeg'
    dur = float(subprocess.run([FF.replace('ffmpeg', 'ffprobe'), '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(video)],
                               capture_output=True, text=True).stdout.strip() or 0)
    t = max(0., min(idx/25., dur-.08))
    subprocess.run([FF, '-v', 'error', '-y', '-ss', f'{t:.3f}', '-i', str(video), '-frames:v', '1', str(tmp)], check=True)
    return Image.open(tmp).convert('RGB')


def sheet(run_rel, out):
    r = G/run_rel; cfg = json.load(open(r/'config.json')); pad = PAD[cfg.get('robot', 'b601')]
    first, best = {}, None
    for l in gzip.open(r/'private-physics.jsonl.gz', 'rt'):
        row = json.loads(l)
        pads = {a: np.array(v['pose_xyz_xyzw'][:3]) + pad*Rotation.from_quat(v['pose_xyz_xyzw'][3:]).as_matrix()[:, 0]
                for a, v in row['robot']['end_effectors'].items()}
        for b in row['blocks']:
            q = np.array(b['position_m']); first.setdefault(b['label'], q); dz = q[2]-first[b['label']][2]
            if best is None or dz > best['dz']:
                arm = min(pads, key=lambda a: np.linalg.norm(q-pads[a]))
                best = dict(dz=dz, label=b['label'], sim=row['step']*.004, arm=arm, dist=float(np.linalg.norm(q-pads[arm])))
    m = json.load(open(r/'review-video/video-time-map.json'))['mapping']
    sims = np.array([x['sim_time_s'] for x in m])
    tiles = []
    for dt in (-1.5, 0., 1.5):
        i = int(np.argmin(np.abs(sims-(best['sim']+dt))))
        row = []
        for cam in ('head', f'{best["arm"]}_wrist'):
            img = frame_at(r/f'review-video/{cam}-motion-only.mp4', m[i]['frame'], out.with_suffix('.tmp.png')).resize((480, 360))
            ImageDraw.Draw(img).text((6, 6), f'{cam} sim {sims[i]:.1f}s ({dt:+.1f}s)', fill=(255, 255, 0))
            row.append(img)
        tiles.append(row)
    W = Image.new('RGB', (960, 3*360+30), (20, 20, 20))
    ImageDraw.Draw(W).text((6, 8), f'{run_rel}  {best["label"]} max lift {best["dz"]*1000:.0f} mm  nearest pad {best["arm"]} {best["dist"]*100:.1f} cm', fill=(255, 255, 255))
    for k, row in enumerate(tiles):
        for j, img in enumerate(row): W.paste(img, (480*j, 30+360*k))
    W.save(out); out.with_suffix('.tmp.png').unlink(missing_ok=True)
    return best


if __name__ == '__main__':
    outdir = Path(sys.argv[1]); outdir.mkdir(exist_ok=True)
    for rel in sys.argv[2:]:
        b = sheet(rel, outdir/(rel.replace('/', '__')+'.png'))
        print(rel, b['label'], round(b['dz']*1000), b['arm'], round(b['dist']*100, 1))
