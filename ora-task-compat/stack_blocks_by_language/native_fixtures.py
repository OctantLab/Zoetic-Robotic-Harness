"""Unpredictable synthetic image/depth challenges; never task/seed evidence."""
import hashlib,secrets
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from formal_io import CAMERAS,save,write_depth


def matches(proof,expected,checks):
    return (all(proof.get(k) is True for k in checks)
            and proof.get('vision_tokens')==expected['vision_tokens']
            and proof.get('depth_sha256')==expected['depth_sha256'])


def build(run,public):
    expected={'vision_tokens':{},'depth_sha256':{}}
    rng=np.random.default_rng(secrets.randbits(64));images=[]
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',78)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',24)
    for camera in CAMERAS:
        d=public/'observations/probe'/camera;d.mkdir(parents=True)
        a=rng.uniform(.2,2.,(480,640)).astype(np.float32)
        a.view(np.uint32)[0,:3]=[0x7fc01234,0x7f800000,0xff800000]
        write_depth(d/'depth.npz',a)
        expected['depth_sha256'][camera]=hashlib.sha256(a.tobytes(order='C')).hexdigest()
        token=''.join(secrets.choice('ABCDEFHJKMNPRTUVWXYZ23456789') for _ in range(6))
        expected['vision_tokens'][camera]=token
        image=Image.new('RGB',(640,480),tuple(int(x) for x in rng.integers(185,245,3)))
        draw=ImageDraw.Draw(image);draw.text((24,24),camera,fill='black',font=small)
        box=draw.textbbox((0,0),token,font=font);width=box[2]-box[0]
        draw.rounded_rectangle((24,145,616,315),radius=12,fill='white',outline='black',width=3)
        draw.text(((640-width)/2,172),token,fill='black',font=font)
        draw.text((24,420),'Synthetic interface fixture; no robot task data',fill='black',font=small)
        path=d/'rgb.jpg';image.save(path,quality=75);images.append(path)
        save(d/'calibration.json',{'source':'synthetic interface fixture','depth_kind':'optical Z','units':'metres'})
    save(run/'private-fixture-expectations.json',expected)
    return expected,images
