#!/bin/bash
# usage: fr.sh task run label [actsuffix|end] [cam] [crop]
FF=/srv/zrh/.tools/cuda128/bin/ffmpeg
P=/srv/zrh/ora-runtime/robodojo-runtime/env/bin/python
G=/srv/zrh/.isaac-test-data/work/ora-task-compat/generic
task=$1; run=$2; label=$3; act=$4; cam=${5:-head}; crop=${6:-}
V=$G/$task/$run/review-video/$cam-motion-only.mp4
O=$G/delivery-rescore-20261108/frames-$task; mkdir -p $O
out=$O/${label}.png
vf="scale=640:-1"; [ -n "$crop" ] && vf="crop=$crop,scale=800:-1"
if [ "$act" = end ]; then $FF -v error -y -sseof -0.3 -i $V -frames:v 1 -vf "$vf" $out
else
 t=$($P -c "
import json,subprocess
m=json.load(open('$G/$task/$run/review-video/video-time-map.json'))['mapping']
fr=[x['frame'] for x in m if x['action_id'].endswith('$act')]
d=float(subprocess.check_output(['/srv/zrh/.tools/cuda128/bin/ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0','$V']).decode())
print(max(0,min(d-0.1, fr[-1]/len(m)*d)) if fr else -1)")
 $FF -v error -y -ss $t -i $V -frames:v 1 -vf "$vf" $out
fi
echo $out
