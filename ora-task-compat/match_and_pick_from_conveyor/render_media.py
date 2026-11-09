"""CPU-only derived 1x motion video; retains all original RGB/depth evidence."""
from pathlib import Path
import json,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup')]
from isaac_storage import require_data_path
run=require_data_path(sys.argv[1])
from bootstrap import bind_process_paths
bind_process_paths(run/'runtime')
# Inherited renderer has one JSON write. Make it atomic inside this run.
original=Path.write_text
def atomic(self,data,*args,**kwargs):
    if self.suffix=='.json' and self.is_relative_to(run):
        tmp=self.with_name(self.name+'.tmp');n=original(tmp,data,*args,**kwargs);tmp.replace(self);return n
    return original(self,data,*args,**kwargs)
Path.write_text=atomic
from render_qualification_media import render
result=render(run)
print(json.dumps(result,indent=2))
