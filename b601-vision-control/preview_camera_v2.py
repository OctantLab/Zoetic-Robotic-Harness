"""Render a native 1280x960 sample; does not start a policy trial."""
from pathlib import Path
import os,time,json,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from isaac_adapter import start_simulation,IsaacSensorAdapter,atomic_json
from sensor_smoke import check_coordination,coordination
root=Path(__file__).resolve().parent
out=Path(os.environ.get('CAMERA_PREVIEW_OUT', str(root/'camera-preview-1280')))
out.mkdir(parents=True,exist_ok=True)
start=time.monotonic()
app=adapter=None
try:
 check_coordination()
 coordination('1280x960 JPEG75格式预览；无LLM调用，无抓取动作','占用')
 # An explicit preview capture command, not an actual LLM-issued action.
 atomic_json(out/'preview-command.json',{'op':'capture_preview','source':'user_requested_format_preview','submitted_monotonic_ns':time.monotonic_ns()})
 app,world,robot,stage,cameras=start_simulation(out/'runtime',seed=0)
 adapter=IsaacSensorAdapter(world,robot,stage,cameras,out/'raw-preview',resolution=(1280,960))
 for _ in range(12):world.step(render=True)
 path=adapter.capture()
 packet=json.loads(path.read_text())
 elapsed=time.monotonic()-start
 sim=float(world.current_time)
 def clock(s):
  ms=round(s*1000);h,ms=divmod(ms,3600000);m,ms=divmod(ms,60000);sec,ms=divmod(ms,1000)
  return f'{h:02}:{m:02}:{sec:02}.{ms:03}'
 font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',24)
 image=Image.open(path.parent/packet['cameras']['fixed']['rgb']).convert('RGB')
 draw=ImageDraw.Draw(image)
 draw.rectangle((0,904,1279,959),fill=(15,22,30))
 draw.line((0,904,1279,904),fill=(73,159,196),width=2)
 draw.text((22,916),'顶部相机',font=font,fill=(235,242,248))
 draw.text((250,916),'项目耗时 '+clock(elapsed),font=font,fill=(235,242,248))
 draw.text((760,916),'仿真时间 '+clock(sim),font=font,fill=(235,242,248))
 target=out/'top-camera-1280x960-q75.jpg'
 image.save(target,format='JPEG',quality=75,subsampling=2,optimize=True)
 atomic_json(out/'preview-metadata.json',{'image':str(target),'native_render_resolution':[1280,960],'jpeg_quality':75,'project_elapsed_seconds':elapsed,'simulation_elapsed_seconds':sim,'footer_pixels':[0,904,1280,960],'footer_is_overlay_not_sensor_pixels':True,'capture_trigger':'explicit_user_preview_command','actual_llm_called':False,'production_pipeline_migrated':False})
 print('PREVIEW_READY',target,flush=True)
finally:
 if adapter:adapter.close()
 coordination('1280x960 JPEG75预览结束','已释放')
 if app:app.close(wait_for_replicator=False)
sys.stdout.flush();os._exit(0)
