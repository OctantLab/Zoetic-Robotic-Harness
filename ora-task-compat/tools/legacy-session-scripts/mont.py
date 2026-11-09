import sys
from PIL import Image, ImageDraw
fs=sys.argv[2:]; ims=[Image.open(f) for f in fs]; w,h=ims[0].size
cols=3; rows=(len(ims)+cols-1)//cols
M=Image.new('RGB',(w*cols,h*rows))
for i,(f,im) in enumerate(zip(fs,ims)):
    M.paste(im.resize((w,h)),((i%cols)*w,(i//cols)*h)); ImageDraw.Draw(M).text(((i%cols)*w+5,(i//cols)*h+5),f.split('/')[-1],fill=(255,0,0))
M.save(sys.argv[1],quality=80)
