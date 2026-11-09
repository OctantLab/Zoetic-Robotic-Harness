"""Synthetic capture-writer proof and explicit additive metadata correction."""
import argparse,json,sys,time,uuid
from pathlib import Path
from formal_io import ROOT,HERE,save,sha
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'ORA')]
from isaac_storage import ensure_storage,require_data_path


def main():
    p=argparse.ArgumentParser();p.add_argument('--amend-run',type=Path,required=True);args=p.parse_args()
    original=require_data_path(args.amend_run)
    if json.loads((original/'status.json').read_text()).get('state')!='finished':raise RuntimeError('only exited runs may receive a metadata amendment')
    root=ensure_storage(min_free_gib=1)/'work/ora-task-compat/stack_blocks_by_language'
    run=root/('capture-metadata-'+uuid.uuid4().hex[:8]);run.mkdir()
    from task_capture import JpegExecutionCapture
    from PIL import Image
    import numpy as np
    save(run/'source-manifest.json',{'synthetic_fixture':True,'version':1})
    record=JpegExecutionCapture(run,backend='robodojo',identity={'run_id':'incorrect-parent-name','source_manifest_sha256':'old'},
        cameras=['head','left_wrist','right_wrist'],config={'enabled':True,'fps':10})
    try:
        for i,phase in enumerate(('reset','action_start','control','action_end','terminal')):
            record.capture(lambda:{c:np.full((480,640,3),40+i*30,np.uint8) for c in record.cameras},
                round_index=0,sim_step=i*10,sim_time_s=i*.04,step_unit='synthetic_step',
                action_id='synthetic' if phase not in ('reset','terminal') else None,
                action_sequence=0,action='synthetic',phase=phase,force=True)
        save(run/'source-manifest.json',{'synthetic_fixture':True,'version':2})
    finally:record.close()
    manifest=json.loads((run/'execution-capture/manifest.json').read_text());rows=[json.loads(s) for s in (run/'execution-capture/timeline.jsonl').read_text().splitlines()]
    images=[]
    for row in rows:
        for metadata in row['images'].values():
            path=run/'execution-capture'/metadata['path']
            with Image.open(path) as im:im.load();ok=im.size==(640,480)
            images.append(ok and sha(path)==metadata['sha256'] and metadata['quality']==75)
    passed=manifest['identity']['run_id']==run.name and manifest['identity']['source_manifest_sha256']==sha(run/'source-manifest.json') and manifest['status']=='complete' and manifest['unwritten_frames']==0 and len(images)==15 and all(images)
    save(run/'qualification.json',{'passed':passed,'synthetic_fixture_only':True,'llm_called':False,'decoded_images':len(images),
        'source':{str(HERE/'task_capture.py'):sha(HERE/'task_capture.py')},'manifest':manifest})
    if not passed:raise RuntimeError('capture metadata qualification failed')
    old=original/'execution-capture/manifest.json';corrected=json.loads(old.read_text())
    before=dict(corrected['identity']);corrected['identity'].update(run_id=original.name,source_manifest_sha256=sha(original/'source-manifest.json'))
    corrected['additive_metadata_amendment']={'original_manifest_sha256':sha(old),'qualification':str(run/'qualification.json'),
        'reason':'task-local output root is the run itself; parent is a project directory; bind final rewritten source manifest',
        'original_identity':before,'original_file_preserved':True,'image_timeline_and_numeric_evidence_unchanged':True}
    save(original/'execution-capture/manifest.corrected.json',corrected)
    print(run/'qualification.json')


if __name__=='__main__':main()
