"""Host challenge integrity only. No CLI, model, or native qualification claim."""
import hashlib,json,sys,unittest,uuid
from copy import deepcopy
import numpy as np
from PIL import Image
from formal_io import ROOT
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import ensure_storage
from native_fixtures import build,matches


class NativeFixtures(unittest.TestCase):
    def test_full_arrays_and_unpredictable_image_challenge(self):
        run=ensure_storage(min_free_gib=1)/'work/ora-task-compat/stack_blocks_by_language'/('fixture-unit-'+uuid.uuid4().hex[:8]);run.mkdir(mode=0o700)
        public=run/'public';public.mkdir()
        expected,images=build(run,public)
        observed={}
        for p in images:
            with Image.open(p) as image:
                image.load();self.assertEqual(image.size,(640,480))
            with np.load(p.with_name('depth.npz'),allow_pickle=False) as z:a=z['depth']
            self.assertEqual(a.shape,(480,640));self.assertEqual(a.dtype,np.float32)
            self.assertEqual(a.view(np.uint32)[0,:3].tolist(),[0x7fc01234,0x7f800000,0xff800000])
            observed[p.parent.name]=hashlib.sha256(a.tobytes(order='C')).hexdigest()
        self.assertEqual(observed,expected['depth_sha256'])
        proof={'executed':True,'vision_tokens':deepcopy(expected['vision_tokens']),'depth_sha256':observed}
        self.assertTrue(matches(proof,expected,['executed']))
        for key in ('vision_tokens','depth_sha256'):
            bad=deepcopy(proof);bad[key].pop('right_wrist')
            self.assertFalse(matches(bad,expected,['executed']))
            bad=deepcopy(proof);bad[key]['left_wrist']='incorrect'
            self.assertFalse(matches(bad,expected,['executed']))
        self.assertFalse(matches({},expected,['executed']))
        public_text=''.join(p.read_text() for p in public.rglob('*.json'))
        self.assertTrue(all(token not in public_text for token in expected['vision_tokens'].values()))
        self.assertTrue(all(digest not in public_text for digest in expected['depth_sha256'].values()))


if __name__=='__main__':unittest.main(verbosity=2)
