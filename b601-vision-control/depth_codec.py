"""Lossless, bounded NumPy depth storage; NPZ member 'depth', legacy NPY readable.

No normalization, quantization, dtype conversion or nonfinite-value replacement.
Uses standard ZIP/DEFLATE so CLI programs need only numpy.load(path)['depth'].
"""
import io
import math
from pathlib import Path
import zipfile
import numpy as np

MAX_PIXELS=3840*2160
MAX_BYTES=MAX_PIXELS*8+65536

def encode_depth(array):
    array=np.asarray(array)
    if array.ndim!=2 or not 0<array.size<=MAX_PIXELS or array.dtype.kind not in 'uif' or array.dtype.itemsize>8:
        raise ValueError('Expected bounded numeric HxW depth')
    raw=io.BytesIO();np.save(raw,array,allow_pickle=False)
    output=io.BytesIO()
    # Fixed ZIP metadata permits content-addressed audit deduplication.
    info=zipfile.ZipInfo('depth.npy');info.compress_type=zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(output,'w') as archive:
        archive.writestr(info,raw.getvalue(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=1)
    return output.getvalue()

def decode_depth(data,shape=None):
    if not isinstance(data,bytes) or len(data)>MAX_BYTES:raise ValueError('Depth payload too large')
    if data.startswith(b'PK'):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                members=archive.infolist()
                if len(members)!=1 or members[0].filename!='depth.npy' or members[0].file_size>MAX_BYTES:
                    raise ValueError('Expected one bounded depth.npy member')
                if members[0].compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED):
                    raise ValueError('Unsupported depth compression')
                with archive.open(members[0]) as stream:data=stream.read(MAX_BYTES+1)
        except (zipfile.BadZipFile,RuntimeError) as exc:raise ValueError('Invalid compressed depth') from exc
    stream=io.BytesIO(data)
    version=np.lib.format.read_magic(stream)
    if version==(1,0):dims,_,dtype=np.lib.format.read_array_header_1_0(stream)
    elif version==(2,0):dims,_,dtype=np.lib.format.read_array_header_2_0(stream)
    else:raise ValueError('Unsupported depth NPY version')
    if (len(dims)!=2 or not all(type(x) is int and x>0 for x in dims)
            or math.prod(dims)>MAX_PIXELS or dtype.kind not in 'uif' or dtype.itemsize>8
            or (shape is not None and tuple(shape)!=dims)):
        raise ValueError('Invalid depth shape or dtype')
    if len(data)-stream.tell()!=math.prod(dims)*dtype.itemsize:raise ValueError('Truncated or trailing depth data')
    stream.seek(0)
    return np.load(stream,allow_pickle=False)

def load_depth(path,shape=None):
    path=Path(path)
    if path.stat().st_size>MAX_BYTES:raise ValueError('Depth file too large')
    return decode_depth(path.read_bytes(),shape)
