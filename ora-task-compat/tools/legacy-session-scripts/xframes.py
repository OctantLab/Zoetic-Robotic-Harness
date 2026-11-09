import re
from run_xyl import *
import subprocess
FF='/srv/zrh/.tools/cuda128/bin/ffmpeg'
O=D+'/frames-play_Xylophone'; os.makedirs(O,exist_ok=True)
sel={'6_arx_oracle__play_Xylophone__s10':[0,7],'1_astra_orig__play_Xylophone__s11':[0,7],'5_b601_oracle__play_Xylophone__s10':[5],'3_astra_final__play_Xylophone__s10':[6],'2_terra_final__play_Xylophone__s11':[1],'1_astra_orig__play_Xylophone__s10':[5],'6_arx_oracle__play_Xylophone__s11':[4]}
for b,bars in sel.items():
    f=D+'/timelines/'+b+'.json'
    d,st,events,credit=xyl_run(f)
    vm=json.load(open(d['review_video_dir']+'/video-time-map.json'))['mapping']
    for c in credit:
        if c[0] in bars:
            fr=[m['frame'] for m in vm if m['action_id']==c[2]]
            if not fr: print('noframe',b,c); continue
            durs=[float(x) for x in re.findall(r'^duration ([0-9.]+)',open(d['review_video_dir']+'/head.ffconcat').read(),re.M)]
            t=sum(durs[:fr[-1]])+0.001
            out=f'{O}/{b}__bar{c[0]+1}_strike_head_f{fr[-1]}.png'
            subprocess.run([FF,'-v','error','-y','-ss','%.3f'%t,'-i',d['review_video_dir']+'/head-motion-only.mp4','-frames:v','1',out])
            print(out)
