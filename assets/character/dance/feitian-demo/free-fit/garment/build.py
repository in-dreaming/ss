"""Fit the CC BY 4.0 Feitian mesh by nick2046 to Aera's calibrated pose (metres, Y up).
Run with Python 3, NumPy and SciPy. Inputs are read-only. See ../../wardrobe-study/ATTRIBUTION.md.
"""
from pathlib import Path
import json,struct,numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation
here=Path(__file__).resolve().parent
import argparse
_cli=argparse.ArgumentParser(description=__doc__);_cli.add_argument('--out',type=Path,default=here)
out_dir=_cli.parse_args().out;out_dir.mkdir(parents=True,exist_ok=True)
study=here.parents[1]/'wardrobe-study'
folder=here.parents[3]/'body/metahuman_hanfu'
fit=json.loads((folder/'verification/fitting.json').read_text(encoding='utf-8-sig'))
def put(name,obj): (out_dir/name).write_text(json.dumps(obj,separators=(',',':')),encoding='utf8')
def read_glb(path):
 p=path.read_bytes(); n=struct.unpack_from('<I',p,12)[0];g=json.loads(p[20:20+n]);d=p[28+n:]
 def ar(i):
  a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];t=np.dtype({5126:'<f4',5121:'u1',5123:'<u2',5125:'<u4'}[a['componentType']]);k={'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16,'SCALAR':1}[a['type']];return np.ndarray((a['count'],k),t,buffer=d,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',k*t.itemsize),t.itemsize)).copy()
 return g,ar
bones=['pelvis','spine_01','spine_02','spine_03','spine_04','spine_05','clavicle_l','clavicle_r','thigh_l','thigh_r','calf_l','calf_r']
def smooth(t):t=np.clip(t,0,1);return t*t*(3-2*t)
def weights5(p,s):
 y=p[:,1];x=p[:,0];w=np.zeros((len(p),len(bones)))
 if s=='skirt':
  pelvis=smooth((1-y)/.17);leg=.52*smooth((.99-y)/.42);side=smooth((x+.12)/.24);calf=.18*smooth((.50-y)/.35)
  w[:,0]=pelvis*(1-leg);w[:,1]=(1-pelvis)*(1-leg)*.35;w[:,2]=(1-pelvis)*(1-leg)*.65
  w[:,8]=leg*side*(1-calf);w[:,9]=leg*(1-side)*(1-calf);w[:,10]=leg*side*calf;w[:,11]=leg*(1-side)*calf
 else:
  # Pelvis translation below shoulders limits excessive whipping from chest rotation.
  chest=.52+.46*smooth((y-.45)/.78);shoulder=.32*smooth((y-1.24)/.08)*smooth((abs(x)-.04)/.06)
  w[:,0]=1-chest;w[:,4]=.13*(chest-shoulder);w[:,5]=.87*(chest-shoulder);w[:,6]=shoulder*(x>0);w[:,7]=shoulder*(x<=0)
 jj=np.argsort(-w,axis=1)[:,:4];ww=np.take_along_axis(w,jj,axis=1);ww=ww/ww.sum(1,keepdims=True);ww=np.rint(ww*255).astype(int);ww[:,0]+=255-ww.sum(1);return jj,ww
rs,cs,rr,cr=13,33,53,3
def skirt(t,u):
 # Open-front panels gently flare below the hip, with a short inset above the knee.
 gap=.018+.11*smooth((t-.23)/.72);a=gap+(2*np.pi-2*gap)*u
 rx=np.interp(t,[0,.13,.32,.70,1],[.154,.186,.201,.241,.287]);rz=np.interp(t,[0,.13,.32,.70,1],[.112,.137,.145,.176,.222]);cy=np.interp(t,[0,.12,.30,1],[.011,-.011,-.007,-.008])
 fl=.0025*np.sin(9*a+.3+1.3*t)*smooth(t/.28)
 return np.stack([-.00142+(rx+fl)*np.sin(a),1.000-.858*t,(rz+fl)*np.cos(a)+cy],axis=-1)
# Signed arc parameter spans the entire shoulder-to-shoulder drape and both free tips.
# Form a scarf across the back of the shoulders, with each tail clearing the arm posteriorly.
knots=np.array([0,.075,.16,.23,.35,.55,.72,.88,1])
kcent=np.array([[0,1.301,-.111],[.064,1.316,-.103],[.106,1.326,-.091],[.146,1.305,-.123],[.209,1.220,-.192],[.278,1.011,-.242],[.305,.801,-.280],[.351,.674,-.305],[.440,.618,-.334]])
kc=PchipInterpolator(knots,kcent,axis=0)
def ribbon(t,u):
 z=1-2*t;side=np.where(z>=0,1,-1);sz=np.abs(z);center=kc(sz);center[...,0]*=side
 # A gentle bank retains both visible edges through the shoulder and the hanging ends.
 width=np.interp(sz,[0,.17,.54,.84,1],[.044,.048,.065,.074,.058]);a=np.interp(sz,[0,.25,.55,.82,1],[1.43,1.29,.72,1.04,.79])
 # Maintain consistent oriented width vector when crossing center-back.
 d=np.stack([np.sin(sz*np.pi)*.30*side,np.cos(a)*(1-sz)*.28,np.sin(a)],axis=-1);d/=np.linalg.norm(d,axis=-1,keepdims=True)
 return center+d*((u-.5)*width)[...,None]
V=[];I=[];P=[];R=[];J=[];W=[];sections={}
def grid(name,rows,cols,fn,pin):
 st=len(V);t,u=np.meshgrid(np.linspace(0,1,rows),np.linspace(0,1,cols),indexing='ij');q=fn(t.ravel(),u.ravel());ji,w=weights5(q,name);V.extend(q.tolist());J.extend(ji.ravel().tolist());W.extend(w.ravel().tolist());R.extend([name]*len(q));P.extend([int(pin(i,j)) for i in range(rows) for j in range(cols)])
 for i in range(rows-1):
  for j in range(cols-1):
   k=st+i*cols+j;I.extend([k,k+1,k+cols,k+1,k+cols+1,k+cols])
 sections[name]=[st,len(q)]
grid('skirt',rs,cs,skirt,lambda i,j:i==0)
grid('ribbon',rr,cr,ribbon,lambda i,j:i in (22,30))
V=np.array(V)
put('proxy.json',dict(rest=V.round(7).ravel().tolist(),indices=I,regions=R,pins=P,joints=J,weights=W,sections=sections,bones=bones,fit=fit['fittingArmLocalRotations'],layout={'skirt':dict(rows=rs,columns=cs),'ribbon':dict(rows=rr,columns=cr)}))
g,ar=read_glb(study/'feitian-garments.glb')
bg,ba=read_glb(folder/'hanfu-dancer.glb')
root=np.eye(4);root[:3,:3]*=fit['fittingActorScale'];root[:3,3]=fit['fittingActorOffset']
M={}
def visit(i,parent):
 n=bg['nodes'][i];m=np.eye(4)
 if 'matrix' in n:m=np.array(n['matrix']).reshape(4,4).T
 else:
  r=fit['fittingArmLocalRotations'].get(n.get('name'),n.get('rotation',[0,0,0,1]));m[:3,:3]=Rotation.from_quat(r).as_matrix()@np.diag(n.get('scale',[1]*3));m[:3,3]=n.get('translation',[0,0,0])
 M[i]=parent@m
 for c in n.get('children',[]):visit(c,M[i])
for i in bg['scenes'][bg.get('scene',0)]['nodes']:visit(i,root)
def actual_skin():
 ni,n=next((idx,v) for idx,v in enumerate(bg['nodes']) if 'mesh' in v and bg['meshes'][v['mesh']]['name']=='BodyMesh_1')
 pr=bg['meshes'][n['mesh']]['primitives'][0];sk=bg['skins'][n['skin']];ms=np.stack([M[i] for i in sk['joints']]);palette=ms@ba(sk['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
 at=pr['attributes'];p=ba(at['POSITION']);w=ba(at['WEIGHTS_0']).astype(float);w/=w.sum(1,keepdims=True);tr=np.einsum('ab,abij->aij',w,palette[ba(at['JOINTS_0'])]);world=np.einsum('aij,aj->ai',tr[:,:3,:3],p)+tr[:,:3,3]
 return world,ba(pr['indices']).ravel().reshape(-1,3)
body,bt=actual_skin()
body_node=next(v for v in bg['nodes'] if 'mesh' in v and bg['meshes'][v['mesh']]['name']=='BodyMesh_1')
att=bg['meshes'][body_node['mesh']]['primitives'][0]['attributes']; ws=ba(att['WEIGHTS_0']).astype(float);ws/=ws.sum(1,keepdims=True)
joint_names=[bg['nodes'][i]['name'] for i in bg['skins'][body_node['skin']]['joints']]
arm_bones=np.array([any(n.startswith(k) for k in ('upperarm','lowerarm','hand','wrist')) for n in joint_names])
arm_weight=(arm_bones[ba(att['JOINTS_0'])]*ws).sum(1)
torso=arm_weight[bt].max(1)<.095
tri=body[bt];low=tri[:,:,1].min(1);high=tri[:,:,1].max(1)
def body_ray(y,a):
 org=np.array([-.00142,y,np.interp(y,[.91,1.05,1.32],[0,.008,-.021])]);ray=np.array([np.sin(a),0,np.cos(a)]);ix=np.flatnonzero((low<=y)&(high>=y)&torso);pol=tri[ix];e1=pol[:,1]-pol[:,0];e2=pol[:,2]-pol[:,0];h=np.cross(ray,e2);det=(e1*h).sum(1);ok=np.abs(det)>1e-13;det=np.where(ok,det,1);ss=org-pol[:,0];u=(ss*h).sum(1)/det;q=np.cross(ss,e1);v=(q*ray).sum(1)/det;t=(q*e2).sum(1)/det;ok&=(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(t>0)
 if not ok.any():
  if y<1.142:raise ValueError((y,a))
  return body_ray(y-.002,a)
 k=np.where(ok,t,1e9).argmin();return bt[ix[k]],np.array([1-u[k]-v[k],u[k],v[k]])
meta={};buf=bytearray()
def blob(a,t):
 while len(buf)%4:buf.append(0)
 st=len(buf);buf.extend(np.array(a,dtype=t).tobytes(order='C'));return st
def gridmap(t,u,off,rows,cols):
 f=(rows-1)*np.clip(t,0,1);g=(cols-1)*np.clip(u,0,1);i=np.minimum(f.astype(int),rows-2);j=np.minimum(g.astype(int),cols-2);fv=f-i;gu=g-j;k=off+i*cols+j;sel=(fv+gu<=1)
 ijk=np.where(sel[:,None],np.stack([k,k+1,k+cols],1),np.stack([k+1,k+cols+1,k+cols],1))
 bs=np.where(sel[:,None],np.stack([1-gu-fv,gu,fv],1),np.stack([1-fv,fv+gu-1,1-gu],1))
 return ijk,bs
for m in g['meshes']:
 name=m['name'];pr=m['primitives'][0];p=ar(pr['attributes']['POSITION']).astype(float);idx=ar(pr['indices']).ravel().reshape(-1,3);x,y,z=p.T
 if name=='bandeau':
  a=np.arctan2(x,z-4.5)
  fy=1.158+.141*(y-26.38)/(42.80-26.38)-.049*(abs(np.sin(a))**3)
  # Preserve embossed rim/beading within the thickness envelope of a body-fitted layer.
  r=np.hypot(x,z-4.5);off=[]
  for i in range(len(x)):
   da=np.abs(np.angle(np.exp(1j*(a-a[i]))));cost=(da/.18)**2+((fy-fy[i])/.014)**2;j=np.argsort(cost)[:35];radius_mid=np.median(r[j]);off.append(.007+np.clip((r[i]-radius_mid)*.006,-.003,.003))
  ijk=[];w=[]
  for h,an in zip(fy,a):
   vert,bw=body_ray(h,an);ijk.append(vert);w.append(bw)
  meta[name]=dict(kind='body',n=len(p),ind=blob(ijk,'<u4'),w=blob(w,'<f4'),distance=blob(off,'<f4'))
 elif name=='belt':
  # Belt sits over the simulated waist seam. Preserve the authored crown slope along
  # its circumference while expanding the gold ornamental ridge above the outer skirt.
  a=np.mod(np.arctan2(x/18.4,(z-1.4)/13.3),2*np.pi);u=a/(2*np.pi);width=(cs-1)*u;j=np.minimum(width.astype(int),cs-2);f=width-j
  er=np.hypot(x/18.4,(z-1.4)/13.3);ho=[];rad=[]
  for i in range(len(p)):
   near=np.abs(np.angle(np.exp(1j*(a-a[i]))))<.20
   lo,hi=np.percentile(y[near],[2,98]);h=np.clip((y[i]-lo)/max(1.5,hi-lo),0,1);ho.append(-.010+.034*h)
   lo,hi=np.percentile(er[near],[2,98]);rad.append(.005+.0065*np.clip((er[i]-lo)/max(.018,hi-lo),0,1))
  meta[name]=dict(kind='belt',n=len(p),ind=blob(j,'<u2'),w=blob(f,'<f4'),height=blob(ho,'<f4'),distance=blob(rad,'<f4'))
 elif name=='long-ribbon':
  Q,first,iv=np.unique(p.round(5),axis=0,return_index=True,return_inverse=True);faces=iv[idx];e=np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),1);e,c=np.unique(e,axis=0,return_counts=True);bd=np.unique(e[c==1]);tip=bd[Q[bd,0]>0]
  graph=coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(Q),len(Q))); row=dijkstra(graph,directed=False,indices=tip,min_only=True,unweighted=True).astype(int)
  assert (np.bincount(row)==10).all() and row.max()==102
  put('ribbon-path.json',[first[row==k].tolist() for k in range(103)])
  t=row[iv]/102;u=np.zeros(len(p));off=np.zeros(len(p));cent=np.array([Q[row==k].mean(0) for k in range(103)]);tangent=np.gradient(cent,axis=0)
  # Track the ten welded vertices around the same material cross-section from
  # tip to tip. An independent PCA sign per ring flips at the ornamental curls.
  neighbors={i:set() for i in range(len(Q))}
  for a,b in e:neighbors[a].add(b);neighbors[b].add(a)
  orders=[];counts=[]
  for k in range(103):
   ids=np.flatnonzero(row==k);valid=set(ids);ring=[min(valid)]
   while len(ring)<10:
    nxt=(neighbors[ring[-1]]&valid)-set(ring)
    if not nxt:raise ValueError('Missing source ring edge')
    ring.append(min(nxt))
   ring=np.array(ring);assert ring[-1] in neighbors[ring[0]]
   if orders:
    prev=orders[-1];choices=[np.roll(flow,offset) for flow in (ring,ring[::-1]) for offset in range(10)]
    def cost(choice):
     count=sum(int(q not in neighbors[v]) for v,q in zip(prev,choice))
     dx=Q[prev]-cent[k-1];dy=Q[choice]-cent[k];return (count,float(np.sum((dy-dx)**2)))
    ring=min(choices,key=cost);counts.append(cost(ring)[0])
   orders.append(ring)
  assert max(counts)==0
  # Relative slot ordering (five width samples on either original face) is
  # invariant even when the source strip's local width turns into depth.
  samples=Q[np.array(orders)]-cent[:,None,:];unitw=[]
  last=None
  for k,pts in enumerate(samples):
   axis=np.linalg.svd(pts,full_matrices=False)[2][0];val=pts@axis
   align=(val@last if last is not None else axis@np.cross(tangent[k],[0,0,1]));val*=np.sign(align) or 1
   val=(val-val.min())/max(1e-8,np.ptp(val));unitw.append(val);last=val-val.mean()
  # Use fixed transverse chart to avoid a collapsed or twisted sheet at narrow
  # original tips. Each source vertex retains its UV and surface orientation.
  chart=np.median(unitw,axis=0);chart=(chart-chart.min())/np.ptp(chart);i0=int(np.argmin(chart));i1=int(np.argmax(chart));phase=(np.arange(10)-i0)%10;boundary=(i1-i0)%10;thickness=np.where(phase<=boundary,1.,-1.)
  thickness[[i0,i1]]=0
  U=np.empty(len(Q));H=np.empty(len(Q))
  for k,ring in enumerate(orders):U[ring]=chart;H[ring]=.00125*thickness
  u=U[iv];off=H[iv]
  ijk,bw=gridmap(t,u,sections['ribbon'][0],rr,cr);assert ijk.min()==sections['ribbon'][0] and ijk.max()==len(V)-1 and all(np.any((ijk-sections['ribbon'][0])//cr==r) for r in (22,30));meta[name]=dict(kind='proxy',n=len(p),ind=blob(ijk,'<u2'),w=blob(bw,'<f4'),distance=blob(off,'<f4'))
 elif name=='split-skirt':
  zy=np.interp(y,[-75,12],[-1,0]);a=np.mod(np.arctan2(x/(23+.045*(12-y)),(z-zy)/(17+.035*(12-y))),2*np.pi);top=[]
  for an in a:
   delta=np.abs(np.angle(np.exp(1j*(a-an))));top.append(y[delta<.22].max())
  t=np.clip((top-y)/(np.array(top)+75.08),0,1);u=a/(2*np.pi)
  ijk,bw=gridmap(t,u,0,rs,cs)
  # Verify which side owns the ambiguous front seam in this source mesh. atan2 rounds
  # eight vertices of the left hem edge onto the right side of its angular branch cut.
  # Keep the source triangles and UVs. Store the height at the original transfer precision.
  lip=np.array([183,185,332,334,449,450,454,455]);affected=idx.reshape(-1,3)[np.isin(idx.reshape(-1,3),lip).any(axis=1)]
  neighbors=np.setdiff1d(np.unique(affected),lip)
  if len(lip)!=8 or np.max(u[neighbors])>.12 or np.min(u[lip])<.98:raise ValueError('Front slit topology changed; verify source mesh')
  ijk=ijk.astype('<u2');bw=bw.astype('<f4')
  for vi in lip:
   r=np.dot(ijk[vi]//cs,bw[vi]);ri=min(rs-2,int(r));v=r-ri;k=ri*cs
   ijk[vi]=[k,k+1,k+cs];bw[vi]=[1-v,0,v]
  r=np.hypot(x,z-zy);d=[]
  for i in range(len(x)):
   delta=np.abs(np.angle(np.exp(1j*(a-a[i]))));near=np.argsort((delta/.19)**2+((t-t[i])/.12)**2)[:22];d.append(np.clip((r[i]-np.median(r[near]))*.0011,-.002,.002))
  # The source has separate UV islands for shell, lining and piping. Carry those
  # surfaces on opposite sides of the proxy instead of collapsing them on one sheet.
  # Negative offset is outward (the proxy normal points into the skirt).
  uv=ar(pr['attributes']['TEXCOORD_0']);layer=uv[:,1]>.725
  off=np.where(layer,.006+np.array(d),-.006+np.array(d))
  assert ijk.min()//cs==0 and ijk.max()//cs==rs-1
  meta[name]=dict(kind='proxy',n=len(p),ind=blob(ijk,'<u2'),w=blob(bw,'<f4'),distance=blob(off,'<f4'))
# A plain dance lining selected from the body surface. The true triangulation splits into
# separate legs below the crotch. Filtering by radial distance excludes nearby hands.
y=tri[:,:,1];x=tri[:,:,0];z=tri[:,:,2]
lining=((y>=.719)&(y<=.945)&(abs(x)<.184)&(z<.135)&(z>-.14)).all(1)
# Shorten the back at the sides only by the original triangle loop resolution.
lin_faces=bt[lining];ids,remap=np.unique(lin_faces,return_inverse=True)
meta['lining']=dict(kind='lining',n=len(ids),ind=blob(ids,'<u4'),faces=blob(remap,'<u4'),ixCount=int(lin_faces.size))
put('transfer.json',meta);(out_dir/'transfer.bin').write_bytes(buf)
print('Generated',sections,[(k,v['n']) for k,v in meta.items()],len(buf),'bytes')

