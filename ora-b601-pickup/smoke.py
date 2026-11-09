"""Fresh custom-plant smoke, without any LLM or manipulation commands."""
import sys,json,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'ORA'))
from ora.environment.benchmarks.robodojo import ACTION_CODECS
from bootstrap import build_environment
def main():
 r=ROOT/'work/ora-b601-pickup'/('smoke-'+uuid.uuid4().hex[:8]);r.mkdir()
 config={'task':'general_pickup','action_codec':ACTION_CODECS[0],'runtime_directory':str(r/'runtime'),'output_root':str(r),'robodojo_root':str(ROOT/'ora-runtime/robodojo-runtime/source/RoboDojo'),'asset_root':str(ROOT/'ora-runtime/robodojo-runtime/assets/Assets'),'physics_device':'cuda:0','renderer_gpu':0,'accept_eula':True,'required_revision':'ee67a1468510da7624a089164402359f2afc72c8','required_asset_revision':'a14409d7fae673c00499e01fd88b4457df6351b1','required_isaaclab_revision':'afca7b09d60d8beb9c1cb28b43066499940b969b','required_curobo_revision':'d17b54ce32cba095c0b000c4c58777075d11de0e','required_xpolicylab_revision':'432f82b1758c5b1202e42a3dfe014546dbc50871'}
 (r/'runtime').mkdir();(r/'runtime/graphics-compat').symlink_to(ROOT/'ora-runtime/robodojo-runtime/graphics-compat',target_is_directory=True)
 (r/'config.json').write_text(json.dumps(config,indent=2));(r.parent/'latest-smoke.txt').write_text(str(r))
 env,app,manifest=build_environment(config)
 exit_code=0
 try:
  env.reset(seed=[0]);obs=env.get_obs()
  from PIL import Image
  import numpy as np
  for camera,data in obs['vision'].items():Image.fromarray(np.asarray(data['color'])).save(r/(camera+'.png'))
  (r/'smoke-result.json').write_text(json.dumps({'passed':True,'cameras':list(obs['vision']),'instruction':obs['instruction'],'robot_swap_not_original_benchmark':True}))
  print('SMOKE_PASS',r,flush=True)
 except BaseException:
  import traceback
  (r/'smoke-error.txt').write_text(traceback.format_exc())
  traceback.print_exc()
  sys.stderr.flush()
  exit_code=1
 finally:
  if getattr(env,"truth",None):env.truth.close()
  # Evidence and recorder are closed above; Kit teardown hangs on this host.
  sys.stdout.flush();sys.stderr.flush()
  import os
  os._exit(exit_code)

if __name__=='__main__':main()
