import base64
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
import numpy as np
from depth_codec import encode_depth,decode_depth,load_depth,MAX_BYTES

class DepthCompressionTests(unittest.TestCase):
    def test_every_float_bit_is_preserved_including_nan_payloads_and_signed_zero(self):
        bits=np.array([0,0x80000000,0x7f800000,0xff800000,0x7fc01234,0x7fa00123,1,0x3f812345],dtype=np.uint32)
        a=bits.view(np.float32).reshape(2,4);data=encode_depth(a)
        self.assertEqual(decode_depth(data).tobytes(),a.tobytes())
        with np.load(io.BytesIO(data),allow_pickle=False) as z:
            self.assertEqual(z.files,['depth']);self.assertEqual(z['depth'].tobytes(),a.tobytes())
        self.assertEqual(data,encode_depth(a))

    def test_legacy_npy_and_fortran_or_big_endian_arrays(self):
        for a in [np.asfortranarray(np.arange(12,dtype=np.float32).reshape(3,4)),np.ones((3,4),dtype='>f4')]:
            raw=io.BytesIO();np.save(raw,a,allow_pickle=False)
            for data in (raw.getvalue(),encode_depth(a)):
                b=decode_depth(data);self.assertEqual(b.dtype,a.dtype);self.assertEqual(b.tobytes(),a.tobytes())

    def test_corrupt_zip_extra_members_and_wrong_shape_rejected(self):
        data=encode_depth(np.ones((2,3),np.float32))
        with self.assertRaises(ValueError):decode_depth(data[:-8])
        with self.assertRaises(ValueError):decode_depth(data,shape=(3,2))
        archive=io.BytesIO(data)
        with zipfile.ZipFile(archive,'a') as z:z.writestr('../extra',b'secret')
        with self.assertRaises(ValueError):decode_depth(archive.getvalue())

    def test_expansion_limit_and_fake_array_allocation_rejected(self):
        raw=io.BytesIO();np.lib.format.write_array_header_1_0(raw,{'descr':'<f4','fortran_order':False,'shape':(1000000,1000000)})
        with self.assertRaises(ValueError):decode_depth(raw.getvalue())
        blob=io.BytesIO()
        with zipfile.ZipFile(blob,'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr('depth.npy',b'0'*(MAX_BYTES+1))
        with self.assertRaises(ValueError):decode_depth(blob.getvalue())

    def test_sensor_audit_sdk_and_geometry_keep_compressed_evidence(self):
        from test_boundary import BoundaryTests
        from observations import SensorStore
        f=BoundaryTests();f.setUp()
        try:
            packet=json.loads((f.root/'latest.json').read_text())
            for name,camera in packet['cameras'].items():
                path=f.root/(name+'.npz');path.write_bytes(encode_depth(np.ones((2,2),np.float32)))
                camera['depth']=path.name
            (f.root/'latest.json').write_text(json.dumps(packet))
            store=SensorStore(f.root,f.audit);result=store.rpc_observation()
            for camera in result['packet']['cameras'].values():
                path=camera['depth'];self.assertTrue(path.endswith('.npz'))
                blob=base64.b64decode(result['files'][path]);self.assertTrue(blob.startswith(b'PK'))
                self.assertEqual(decode_depth(blob).tobytes(),np.ones((2,2),np.float32).tobytes())
            self.assertEqual(store.depth_roi('fixed',[0,0,2,2])['median'],1.)
        finally:f.doCleanups()

