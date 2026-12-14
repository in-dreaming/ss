"""Stage a local calf correction with its original neural bake and frame-by-frame provenance."""
from pathlib import Path
import argparse,json,hashlib,shutil,numpy as np
D=Path(__file__).resolve().parents[2]; B=D/'calf-repair/baseline/physics'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
a=argparse.ArgumentParser(description=__doc__);a.add_argument('candidate',type=Path);a.add_argument('out',type=Path);a.add_argument('sources',nargs='+',type=Path);q=a.parse_args()
m=read(B/'cache.json');name=m['file'];src=q.candidate/name;ref=B/name;assert sha(ref)==m['sha256'] and sha(src)!=m['sha256']
cm=read(q.candidate/'cache.json');assert cm['sha256']==sha(src);sz=(m['frameCount'],m['vertexCount'],3);old=np.fromfile(ref,'<i2').reshape(sz);new=np.fromfile(src,'<i2').reshape(sz)
assert not np.any(old[:,429:]!=new[:,429:]);assert np.array_equal(old[:,:33],new[:,:33]);changed=np.flatnonzero(np.any(old!=new,axis=(1,2)));assert not np.any((changed>=348) & (changed<=359)) and not np.any((changed>=405)&(changed<=480));m['calfRepair']={'reference':'../calf-repair/baseline/physics','referenceSha256':sha(ref),'activeNativeFrames':[int(changed[0]),int(changed[-1])],'changedNativeFrames':len(changed),'maxProxyDeltaM':round(float(np.linalg.norm(new.astype(float)-old,axis=2).max()*m['metresPerUnit']),6),'sources':{s.resolve().relative_to(D).as_posix():sha(s) for s in q.sources},'target':'GUI frame 579, native sample 578. Local skirt drape for the backward-raised leg. Body, waist ring and ribbon unchanged.'};m['sha256']=sha(src);q.out.mkdir(exist_ok=True,parents=True);shutil.copyfile(src,q.out/name);(q.out/'cache.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(m['calfRepair'])
