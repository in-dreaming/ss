"""Extract the two complete original support rings used by the belt's position and normal."""
from pathlib import Path
import argparse,hashlib,json,numpy as np
D=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('base',type=Path);a=parser.parse_args()
meta=json.loads((a.base/'cache.json').read_text(encoding='utf-8-sig'));data=(a.base/meta['file']).read_bytes()
source=hashlib.sha256(data).hexdigest();assert source=='08d55215e8c41bbe0f16f529e7d71dbdd41460fa585018267d61af9f3015a8e5'
proxy=json.loads((D.parents[1]/'garment/proxy.json').read_text());cols=proxy['layout']['skirt']['columns'];start,count=proxy['sections']['skirt'];assert start==0 and count>=2*cols
track=np.frombuffer(data,'<i2').reshape(meta['frameCount'],meta['vertexCount'],3)[:,:2*cols].copy().tobytes()
(D/'waist.i16.bin').write_bytes(track);manifest=dict(file='../slit-repair/belt/waist.i16.bin',vertexCount=2*cols,frameCount=meta['frameCount'],frameTime=meta['frameTime'],metresPerUnit=meta['metresPerUnit'],source=source,sha256=hashlib.sha256(track).hexdigest())
(D/'source.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
