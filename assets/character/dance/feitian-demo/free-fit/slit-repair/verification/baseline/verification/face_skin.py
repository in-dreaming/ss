"""Read and validate Aera's adjacent Face skin; the body material has an open neckline."""
import struct,json
from pathlib import Path
import numpy as np
def load(base):
    model=base.parents[3]/'body/metahuman_hanfu/hanfu-dancer.glb'
    raw=model.read_bytes();n=struct.unpack_from('<I',raw,12)[0];g=json.loads(raw[20:20+n]);buf=raw[28+n:]
    def attr(i):
        a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];k={'VEC3':3,'VEC4':4,'SCALAR':1}[a['type']];t=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']])
        arr=np.ndarray((a['count'],k),dtype=t,buffer=buf,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',k*t.itemsize),t.itemsize)).copy()
        return arr.astype(np.float32)/np.iinfo(t).max if a.get('normalized') else arr
    p=next(p for m in g['meshes'] for p in m['primitives'] if g['materials'][p['material']]['name']=='Face skin');a=p['attributes'];points=attr(a['POSITION']);j=attr(a['JOINTS_0']);w=attr(a['WEIGHTS_0']);faces=attr(p['indices']).reshape(-1,3).astype(np.uint32)
    probes=json.loads((base.parent/'evidence/face-reference.json').read_text(encoding='utf-8-sig')); assert len(points)==probes['count'] and np.allclose(w.sum(1),1,atol=.002)
    return points,j,w,faces,{int(z['frame']):z['verts'] for z in probes['rows']}
