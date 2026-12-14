"""Cut the previous/current render meshes in the same leg cross section at each reported contact."""
from pathlib import Path
import argparse,sys,json,base64,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib import font_manager
import open3d as o
D=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(D/'slit-repair/verification'));from delta import dat,a
def skin(row):
 bm,wm,_,r,sk=np.split(row,a.cuts);body=np.zeros((len(a.J),4),'f4');bm=bm.reshape(-1,4,4)
 for k in range(4):body+=a.W[:,k,None]*np.einsum('ij,ijk->ik',a.hom,bm[a.J[:,k]],optimize=False)
 return np.ascontiguousarray((body@wm.reshape(4,4))[:,:3])
def unit(x):return x/np.linalg.norm(x)
def cut(points,faces,center,n,u,v):
 tri=points[faces]-center;s=tri@n;tri=tri[(s.min(1)<0)&(s.max(1)>0)];s=tri@n
 if not len(tri):return np.empty((0,2,2))
 end=np.roll(tri,-1,axis=1);sn=np.roll(s,-1,axis=1);mask=(s<0)!=(sn<0)
 hit=(tri+(end-tri)*(s/np.where(s==sn,1,s-sn))[:,:,None])[mask]
 return (hit@np.stack([u,v],axis=1)*1000).reshape(-1,2,2)
def main(q):
 m,t,z,k=dat(q.before);m2,t2,z2,k2=dat(q.after);assert m['parts']==m2['parts'];a.init(q.before,True)
 tp=json.loads((D/'skin-contact/calibration/topology.json').read_bytes());sid=np.array(tp['sourceFaceIds']);reg=np.array(tp['regions']);f=a.clothes[1]
 old=json.loads(q.old_report.read_bytes());new=json.loads(q.new_report.read_bytes());plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
 fig,axes=plt.subplots(1,2,figsize=(10,5.1));fig.subplots_adjust(left=.07,right=.98,top=.83,bottom=.19,wspace=.16)
 fig.suptitle('裙面与真实小腿的截面',fontsize=20,x=.05,ha='left',fontweight='bold');axes=axes.ravel()
 colors=['#263B41','#BF592C','#067962'];metadata=[]
 for ax,(time,side,ch,offset) in zip(axes,[(3.17,'right','右',5),(11.77,'left','左',0)]):
  oi=int(np.argmin(abs(t-time)));ni=int(np.argmin(abs(t2-time)));assert abs(t[oi]-time)<.000001 and abs(t2[ni]-time)<.000001
  assert np.array_equal(z[oi,:k[1]],z2[ni,:k2[1]]);b=skin(z[oi]);sk=z[oi,k[1]:].reshape(-1,3);newsk=z2[ni,k2[1]:].reshape(-1,3)
  ro=next(x for x in old['rows'] if x['t']==time)['skirt'][side];rn=next(x for x in new['rows'] if x['t']==time)['skirt'][side]
  tri=sk[f[ro['patchMaxFace']]];u0,v0=a.bary_grid(40);cloud=(tri[0]+u0*(tri[1]-tri[0])+v0*(tri[2]-tri[0])).astype('f4')
  wh=a.make_scene(b,a.bodyTri);ss=wh.compute_signed_distance(o.core.Tensor(cloud),nthreads=1,nsamples=3).numpy();co=cloud[ss.argmin()]
  n=unit(b[np.unique(a.bodyTri[sid[reg==offset]])].mean(0)-b[np.unique(a.bodyTri[sid[reg==offset+2]])].mean(0))
  axis=np.eye(3)[np.argmin(abs(n))];u=unit(np.cross(n,axis));v=np.cross(n,u)
  arrays=[cut(b,a.bodyTri[sid[(reg>=offset)&(reg<offset+5)]],co,n,u,v),cut(sk,f,co,n,u,v),cut(newsk,f,co,n,u,v)]
  for seg,color,style,width in zip(arrays,colors,['solid','dashed','solid'],[2.1,2.0,2.2]):ax.add_collection(LineCollection(seg,colors=color,linestyles=style,linewidths=width))
  # The lifted hem can leave the old ankle plane entirely in the local area.
  # If the only visible intersection is the far panel, label its absence explicitly.
  box=135;after=arrays[-1];near=False
  if len(after):
   aa=after[:,0];dd=after[:,1]-aa;w0=np.clip(-np.einsum('ij,ij->i',aa,dd)/np.maximum(1e-12,(dd*dd).sum(1)),0,1);closest=aa+w0[:,None]*dd;near=bool((np.max(abs(closest),axis=1)<box-6).any())
  if not near:ax.text(.03,.96,'修正后裙摆已离开此处截面',transform=ax.transAxes,color=colors[2],fontsize=9,va='top',bbox=dict(facecolor='white',edgecolor='none',pad=2))
  ax.set_xlim(-box,box);ax.set_ylim(-box,box);ax.set_aspect('equal');ax.grid(color='#dddddd',lw=.45);ax.tick_params(labelsize=8);ax.set_title(f'{time:.2f} 秒 · {ch}小腿',loc='left',fontsize=14);ax.set_xlabel('截面坐标（毫米）',fontsize=9)
  metadata.append(dict(t=time,side=side,basePatchFace=ro['patchMaxFace'],origin=co.tolist(),normal=n.tolist(),oldDepthMm=max(ro['vertexDepthMm'],ro['patchDepthMm']),newDepthMm=max(rn['vertexDepthMm'],rn['patchDepthMm'])))
 from matplotlib.lines import Line2D
 fig.legend([Line2D([0],[0],color=c,lw=2.5,ls=ls) for c,ls in zip(colors,['-','--','-'])],['真实皮肤','修正前裙面','修正后裙面'],loc='lower center',frameon=False,ncol=3)
 q.dest.mkdir(exist_ok=True,parents=True);fig.savefig(q.dest/'sections.png',dpi=150);plt.close(fig);(q.dest/'sections.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 for k in ['before','after','old_report','new_report','dest']:p.add_argument(k,type=Path)
 main(p.parse_args())
