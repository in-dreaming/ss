"""Apply the measured waist clearance while Aera lowers her leg and the drape closes."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np

def ease(t):
    u=np.clip(t,0,1)
    return u*u*(3-2*u)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('drape',type=Path)
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    m=json.loads((a.drape/'cache.json').read_text(encoding='utf-8-sig'))
    source=(a.drape/m['file']).read_bytes()
    expected='abcb4dd31285c46a88035ecf3a1ec9b40080b8a50826573ba1f27ccfdcff8063'
    assert hashlib.sha256(source).hexdigest()==m['sha256']==expected,'Incorrect reference drape'
    cloth=np.frombuffer(source,'<i2').astype(np.int32).reshape(m['frameCount'],m['vertexCount'],3)
    cols=np.arange(33);frames=np.arange(len(cloth))
    # Local body surface normal measured from the affected waist triangle in this dance.
    normal=np.array([-.087884,.262319,-.960971])
    radial=np.outer([1,.65,.22]+[0]*10,ease((cols-17)/2)*ease((25-cols)/2))
    envelope=ease((frames-469)/4)*ease((480-frames)/4)
    shift=.00155/m['metresPerUnit']*envelope[:,None,None,None]*radial[None,:,:,None]*normal
    cloth[:,:429]+=np.rint(shift).astype(np.int32).reshape(len(cloth),429,3)
    assert np.max(np.abs(cloth))<32768
    data=cloth.astype('<i2').tobytes()
    m['sha256']=hashlib.sha256(data).hexdigest()
    m['slitPanel']['waistClearance']={'input':expected,'surfaceNormal':normal.tolist(),'amplitudeMm':1.55,'nativeFrameWindow':[469,480],'purpose':'Avoid deepening an existing torso contact while the skirt closes.'}
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/m['file']).write_bytes(data)
    (a.output/'cache.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf8')
    print(m['sha256'])
if __name__=='__main__':main()
