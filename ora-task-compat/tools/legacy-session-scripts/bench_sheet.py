"""Key-frame contact sheet for cloth bench runs: per trial, head + acting wrist at pressed / closed / lifted."""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
SMALL = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
out_dir = Path(sys.argv[1]); out_dir.mkdir(parents=True, exist_ok=True)
for run in map(Path, sys.argv[2:]):
    rows = json.load(open(run/'cloth-bench-results.json'))
    tl = {json.loads(l)['index']: json.loads(l) for l in open(run/'motion-timeline.jsonl')}
    for i, r in enumerate(rows):
        cams = ['head', f'{r["arm"]}_wrist']; keys = ['pressed', 'closed', 'lifted_and_held']
        W, H = 480, 396  # 640x(480+56) scaled 0.75
        sheet = Image.new('RGB', (W*3, H*2 + 90), 'white'); d = ImageDraw.Draw(sheet)
        held = '夹住' if r['held'] else 'NOT HELD'
        d.text((10, 8), f'{run.name}  trial {i}: {r["arm"]} arm, {r["effort_N"]:.0f} N, fingertip {r["fingertip_below_surface_m"]*1000:.0f} mm below cloth surface, close opening {r["close_opening"]}', fill='black', font=FONT)
        d.text((10, 36), f'finger qpos after close {r["finger_qpos_closed"][0]*1000:.1f} mm  |  sleeve rise after lift+hold {r["keypoint_rise_m"]*1000:.1f} mm  |  max particle rise {r["max_particle_rise_m"]*1000:.1f} mm  |  {"HELD" if r["held"] else "NOT HELD"}', fill='firebrick' if not r['held'] else 'darkgreen', font=FONT)
        for c, key in enumerate(keys):
            for k, cam in enumerate(cams):
                idx = r['key_frames'][key]; im = Image.open(run/tl[idx]['paths'][cam]).resize((W, H))
                sheet.paste(im, (c*W, 90 + k*H))
                d.rectangle([c*W, 90 + k*H, c*W + 230, 90 + k*H + 22], fill='black')
                d.text((c*W + 4, 90 + k*H + 2), f'{key} · {cam}', fill='white', font=SMALL)
        sheet.save(out_dir/f'{run.name}-trial{i}.png')
        print(out_dir/f'{run.name}-trial{i}.png')
