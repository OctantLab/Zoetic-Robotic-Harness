"""Review timestamp overlay, fixed native dimensions and JPEG quality 75."""
from PIL import Image,ImageDraw,ImageFont

def elapsed_clock(seconds):
 ms=max(0,round(seconds*1000));h,ms=divmod(ms,3600000);m,ms=divmod(ms,60000);sec,ms=divmod(ms,1000)
 return f'{h:02}:{m:02}:{sec:02}.{ms:03}'

def save_camera_jpeg(rgb,path,camera,project_seconds,simulation_seconds):
 image=Image.fromarray(rgb).convert('RGB')
 if image.size!=(1280,960):raise ValueError('Expected native 1280x960')
 draw=ImageDraw.Draw(image);font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',24)
 draw.rectangle((0,904,1279,959),fill=(15,22,30));draw.line((0,904,1279,904),fill=(73,159,196),width=2)
 draw.text((22,916),'顶部相机' if camera=='fixed' else '腕部相机',font=font,fill=(235,242,248))
 draw.text((250,916),'项目耗时 '+elapsed_clock(project_seconds),font=font,fill=(235,242,248))
 draw.text((760,916),'仿真时间 '+elapsed_clock(simulation_seconds),font=font,fill=(235,242,248))
 image.save(path,format='JPEG',quality=75,subsampling=2,optimize=True)
