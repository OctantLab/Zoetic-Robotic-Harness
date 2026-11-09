"""Select a fresh target from TOP RGB alone after environment randomization.

No scene files, object poses, robot kinematics, random seed or camera extrinsics
are consumed. This selects the user's requested leftmost blue-cap vial on the
upper platform inside the image-annotated ROI, and retains image-annotated B.
"""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def blue_cap_components(rgb, roi_xyxy=(195,12,317,196)):
    if rgb.ndim!=3 or rgb.shape[2]!=3: raise ValueError('Expected RGB image')
    height,width=rgb.shape[:2]
    scale=(width*height)/(640*480)
    # This ROI is a 2D visual annotation of the platform in prior approved RGB,
    # not a projection of an environment coordinate or a simulator segmentation.
    r,g,b = np.moveaxis(rgb.astype(float),-1,0)
    mask = (b>85) & (b>r*1.35) & (b>g*1.10)
    x0,y0,x1,y1=roi_xyxy
    if not (0<=x0<x1<=width and 0<=y0<y1<=height): raise ValueError("Invalid visual ROI")
    roi = np.zeros(mask.shape,bool); roi[y0:y1,x0:x1] = True
    mask &= roi
    seen = np.zeros(mask.shape,bool); found=[]
    for y,x in zip(*np.nonzero(mask)):
        if seen[y,x]: continue
        stack=[(int(y),int(x))];seen[y,x]=True;pixels=[]
        while stack:
            cy,cx=stack.pop();pixels.append((cx,cy))
            for dy,dx in ((0,-1),(0,1),(-1,0),(1,0)):
                ny,nx=cy+dy,cx+dx
                if 0<=ny<height and 0<=nx<width and mask[ny,nx] and not seen[ny,nx]:
                    seen[ny,nx]=True;stack.append((ny,nx))
        a=np.array(pixels);lo=a.min(axis=0);hi=a.max(axis=0)
        if 20*scale<=len(a)<=500*scale and np.all(hi-lo>=3):
            found.append({'center_uv':np.rint(a.mean(axis=0)).astype(int).tolist(),
                          'cap_bbox_xyxy':[int(lo[0]),int(lo[1]),int(hi[0]+1),int(hi[1]+1)],
                          'pixel_area':len(a)})
    return sorted(found,key=lambda item:item['center_uv'][0])


def select_task(sensor_dir, template, output):
    sensor_dir=Path(sensor_dir).resolve();output=Path(output)
    packet=json.loads((sensor_dir/'latest.json').read_text())
    path=(sensor_dir/packet['cameras']['fixed']['rgb']).resolve()
    if not path.is_relative_to(sensor_dir): raise ValueError('RGB path escaped sensor boundary')
    image_bytes=path.read_bytes()
    rgb=np.array(Image.open(path).convert('RGB'))
    caps=blue_cap_components(rgb,template['visual_goal'].get('source_platform_roi_xyxy',(195,12,317,196)))
    if len(caps)!=2: raise ValueError(f'Expected two visually separated upper-platform caps; found {len(caps)}')
    task=copy.deepcopy(template);goal=task['visual_goal'];target=caps[0]
    u,v=target['center_uv']
    height,width=rgb.shape[:2]
    goal['image_size']=[width,height]
    goal['binding_status']='selected_from_current_observation'
    goal['reference_intrinsics']=packet['cameras']['fixed']['intrinsics']
    goal.update(source='selection from current top RGB blue-cap components only; no scene or reset data',
                reference_observation_id=packet['observation_id'],
                reference_rgb_sha256=hashlib.sha256(image_bytes).hexdigest())
    goal['target_A'].update(description=f'当前顶部画面左侧独立平台中画面最靠左的蓝盖瓶，初始瓶盖中心 ({u},{v})；保持该瓶身份，不能改抓输送带瓶子。',
                            initial_center_uv=[u,v],initial_bbox_xyxy=[max(0,u-24),max(0,v-20),min(width,u+36),min(height,v+64)])
    task['objective']='仅使用顶部全局与腕部两路 RGB-D，抓取顶部画面左侧独立平台最左侧的指定瓶子 A；确认抓起、摇晃，转移并放入右侧平台指定空区 B；松爪后退开，确认放稳再归位。'
    output.mkdir(parents=True,exist_ok=True)
    (output/'task.json').write_text(json.dumps(task,ensure_ascii=False,indent=2)+'\n')
    (output/('initial-top'+path.suffix)).write_bytes(image_bytes)
    preview=Image.fromarray(rgb);draw=ImageDraw.Draw(preview)
    draw.rectangle(goal['target_A']['initial_bbox_xyxy'],outline='red',width=2)
    draw.text((u-10,max(0,v-22)),'A',fill='red')
    polygon=[tuple(p) for p in goal['destination_B']['polygon_uv']]
    draw.line(polygon+[polygon[0]],fill='lime',width=2)
    draw.text(tuple(goal['destination_B']['preferred_center_uv']),'B',fill='lime')
    preview.save(output/'target-selection.png')
    (output/'image-selection.json').write_text(json.dumps({'observation_id':packet['observation_id'],
        'rgb_sha256':goal['reference_rgb_sha256'],'cap_components':caps,'selected':target,
        'source':'fixed RGB pixels only; no random seed or modeled positions'},indent=2))
    return output/'task.json'
