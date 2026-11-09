import json, os, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
G=Path('/srv/zrh/.isaac-test-data/work/ora-task-compat/generic/hang_mugs')
OUT=Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
F=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20); f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
RUNS=[('formal-e1b19b68','astra','13'),('formal-b0c9a98b','terra','13'),('formal-0166c351','astra','10'),('formal-9a1133f1','terra','10')]
for run,model,seed in RUNS:
    obs=G/run/'public/observations'; dirs=sorted([d for d in obs.iterdir() if d.is_dir()],key=os.path.getmtime)
    first,last=dirs[0],obs/json.load(open(obs/'latest.json'))['observation_id']
    tiles=[('start · head',first/'head/rgb.jpg'),('end · head',last/'head/rgb.jpg'),('end · left_wrist',last/'left_wrist/rgb.jpg'),('end · right_wrist',last/'right_wrist/rgb.jpg')]
    W,H=640,480; sheet=Image.new('RGB',(W*2,H*2+50),'white'); d=ImageDraw.Draw(sheet)
    d.text((10,12),f'hang_mugs seed {seed} · {model} · {run}  (start = first observation, end = final observation after last action)',fill='black',font=F)
    for i,(lab,p) in enumerate(tiles):
        x,y=(i%2)*W,50+(i//2)*H; sheet.paste(Image.open(p).convert('RGB').resize((W,H)),(x,y))
        d.rectangle([x,y,x+190,y+22],fill='black'); d.text((x+4,y+2),lab,fill='white',font=f)
    sheet.save(OUT/f'hang_mugs-seed{seed}-{model}-start-end.png'); print(OUT/f'hang_mugs-seed{seed}-{model}-start-end.png')
