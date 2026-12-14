"""Install the staged track verified against the displayed actor. Move the player entrypoint last."""
import argparse,hashlib,json,os
from pathlib import Path
D=Path(__file__).resolve().parents[1];root=D.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def replace(data,dest):
 tmp=dest.with_name(dest.name+'.publishing');tmp.write_bytes(data);os.replace(tmp,dest)
def install(q):
 m=read(q.candidate/'cache.json');ref=read(root/'physics/cache.json'); report=read(q.anchors);h=report['sourceSha256']
 assert ref['v3Active'] and sha(root/'physics/positions.i16.bin')==ref['sha256']==m['baseSha256']
 assert h['skin-contact/displacements.bin']==sha(q.candidate/m['file'])==m['sha256'] and h['skin-contact/cache.json']==sha(q.candidate/'cache.json') and h['player.mjs']==sha(q.player)
 sources={'skin-contact/displacements.bin':q.candidate/m['file'],'skin-contact/cache.json':q.candidate/'cache.json','player.mjs':q.player}
 for k,v in h.items():assert sha(sources.get(k,root/k))==v,'Input changed since anchor check: '+k
 for t in (3.17,11.77,14.60,19.266474):
  r=next(s for s in report['rows'] if abs(s['t']-t)<1e-8)
  for side in ('left','right'):
   v=r['skirt'][side];assert not(v['garmentEdges'] or v['skinEdges']) and max(v['vertexDepthMm'],v['patchDepthMm'])<=.01,(t,side,v)
 for n in [m['file'],'cache.json']:replace((q.candidate/n).read_bytes(),D/n)
 if q.index:replace(q.index.read_bytes(),root/'index.html')
 replace(q.player.read_bytes(),root/'player.mjs')
 print('Installed calibrated skirt track',m['sha256'],'over original tinyNeDO',ref['sha256'])
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__)
 for key in ('candidate','anchors','player'):a.add_argument(key,type=Path)
 a.add_argument('--index',type=Path);install(a.parse_args())
