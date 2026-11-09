"""Add DEFLATE-1 NPZ copies with identical NPY member bytes; retain originals."""
from pathlib import Path
import hashlib,io,json,sys,zipfile
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import require_data_path
run=require_data_path(sys.argv[1]);mapping=[]
for source in sorted((run/'screenshots').glob('*/*-depth-m.npz')):
    target=source.with_name(source.stem+'.l1.npz')
    with zipfile.ZipFile(source) as archive:
        assert archive.namelist()==['depth.npy'];member=archive.read('depth.npy')
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:archive.writestr('depth.npy',member)
    with zipfile.ZipFile(target) as archive:assert archive.read('depth.npy')==member
    mapping.append({'source':str(source.relative_to(run)),'level1':str(target.relative_to(run)),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'target_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'identical_npy_member_sha256':hashlib.sha256(member).hexdigest(),'original_retained':True,'compresslevel':1})
p=run/'depth-compression-verification.json';t=p.with_suffix('.json.tmp');t.write_text(json.dumps({'copies':mapping,'verified':True,'precision_resolution_nan_inf_bits_unchanged':True},indent=2));t.replace(p)
print('DEFLATE-1 copies',len(mapping),'NPY members byte-identical; originals retained')
