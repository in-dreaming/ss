"""Fit actual skirt panels to the animated Aera surface, preserving cloth lengths.

Run in Blender: blender -b -P tools/scene-generation/bake-dw8-skirt.py -- <raw-capture> <output-dir>
The cache contains corrections in the pre-placement dance stage, in metres.
"""
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
from mathutils.bvhtree import BVHTree


root, out = map(Path,sys.argv[sys.argv.index('--')+1:])
meta = json.loads((root/'meta.json').read_text())
mesh_meta = meta['meshes']
counts = [m['vertices'] for m in mesh_meta]
cuts = np.cumsum(counts)[:-1]
body_faces = np.fromfile(root/'t0.bin','<u4').reshape(-1,3).tolist()
leg_faces = np.fromfile(root/'legfaces.bin','u1').astype(bool)
asset = Path('assets/character/cloth/diaochan-dw8/garments.glb').read_bytes()
length = struct.unpack_from('<I',asset,12)[0]
gltf = json.loads(asset[20:20+length])
data = asset[28+length:]
meshes = {m['name']:m for m in gltf['meshes']}
fit = json.loads(Path('assets/character/body/metahuman_hanfu/verification/fitting.json').read_text())
scale = fit['fittingActorScale']


def accessor(i):
    a = gltf['accessors'][i]
    b = gltf['bufferViews'][a['bufferView']]
    dtype = {5123:'<u2',5125:'<u4',5126:'<f4',5121:'u1'}[a['componentType']]
    n = {'SCALAR':1,'VEC3':3,'VEC4':4}[a['type']]
    return np.frombuffer(data,dtype,count=a['count']*n,
                         offset=b.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,n)


def make_panel(j):
    name = mesh_meta[j]['name']
    primitive, = meshes[name]['primitives']
    src = accessor(primitive['attributes']['POSITION'])
    idx = accessor(primitive['indices']).flatten()
    active = np.array(list(dict.fromkeys(idx)))
    rest, seam = np.unique(np.round(src[active].astype(float),6),axis=0,return_inverse=True)
    faces = seam[np.fromfile(root/f't{j}.bin','<u4').reshape(-1,3)]
    edges = np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[0,2]]]),axis=1),axis=0)
    edges = edges[edges[:,0]!=edges[:,1]]
    adj = {i:set() for i in range(len(rest))}
    for a,b in edges: adj[a].add(b); adj[b].add(a)
    spans = set()
    for a,v in adj.items():
        for b in v:
            for c in adj[b] - v - {a}: spans.add((min(a,c),max(a,c)))
    bend = np.asarray(sorted(spans),dtype=int)
    links = np.vstack([edges,bend])
    lengths = np.linalg.norm(rest[links[:,1]]-rest[links[:,0]],axis=1)*scale
    # Sewn waist follows the source waist edge. Downstream rows can move freely.
    h = np.clip((rest[:,1].max()-rest[:,1]-.012)/.12,0,1)
    mobile = h*h*(3-2*h)
    # Quadrature covers long triangles even with all three corners outside a leg.
    vi = np.arange(len(rest))
    samples = np.vstack([np.column_stack([vi,vi,vi]),
                         np.column_stack([edges,edges[:,1]]), faces])
    bary = np.vstack([np.tile([1.,0,0],(len(vi),1)),
                      np.tile([.5,.5,0],(len(edges),1)),
                      np.tile([1/3,1/3,1/3],(len(faces),1))])
    nearest = np.array([np.where(seam==i)[0][0] for i in vi])
    return dict(j=j,name=name,rest=rest,faces=faces,links=links,lengths=lengths,
                structural=len(edges),mobile=mobile,samples=samples,bary=bary,
                seam=seam,nearest=nearest,active=active,src=src)


panels = [make_panel(j) for j,m in enumerate(mesh_meta) if m.get('kind')=='skirt' and not m['name'].endswith('in')]

def body_bind():
    blob=Path('assets/character/body/metahuman_hanfu/hanfu-dancer.glb').read_bytes()
    length=struct.unpack_from('<I',blob,12)[0]
    gl=json.loads(blob[20:20+length]); raw=blob[28+length:]
    def read(index,n,dtype):
        a=gl['accessors'][index];v=gl['bufferViews'][a['bufferView']]
        return np.frombuffer(raw,dtype,a['count']*n,v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,n)
    p=next(p for m in gl['meshes'] for p in m['primitives'] if gl['materials'][p['material']]['name']=='Body skin')
    v=read(p['attributes']['POSITION'],3,'<f4')
    ix=read(p['indices'],1,{5123:'<u2',5125:'<u4'}[gl['accessors'][p['indices']]['componentType']])
    return v[list(dict.fromkeys(ix.ravel()))]


rest_body=body_bind()
waist=np.where((rest_body[:,1]>.91)&(rest_body[:,1]<1.04)&(np.abs(rest_body[:,0])<.17))[0][::5]
rest_waist=rest_body[waist]-rest_body[waist].mean(0)
lower_faces=[f for i,f in enumerate(body_faces) if leg_faces[i]]

def solve(panel, skin, tree, legtree, waistrot):
    base = skin[panel['nearest']].astype(float)
    rest, mobile = panel['rest']*scale, panel['mobile']
    a, b = panel['links'].T
    guide=base
    p=base.copy()
    indices, bary = panel['samples'], panel['bary']
    weight = np.r_[np.ones(panel['structural']),np.full(len(a)-panel['structural'],.30)]
    denom = np.bincount(np.r_[a,b],np.r_[weight,weight],minlength=len(p))
    clearance = .009
    for it in range(12):
        for _ in range(4):
            diff = p[b]-p[a]
            length = np.linalg.norm(diff,axis=1)
            change = (length-panel['lengths'])/np.maximum(.00001,length)
            corr = diff*change[:,None]*weight[:,None]
            du = np.zeros_like(p)
            np.add.at(du,a,corr*(mobile[a]/np.maximum(mobile[a]+mobile[b],1e-6))[:,None])
            np.add.at(du,b,-corr*(mobile[b]/np.maximum(mobile[a]+mobile[b],1e-6))[:,None])
            p += du/np.maximum(denom[:,None],1)
        # Soft tracking outside contacts limits drift of edges with no leg nearby.
        if it<12: p += .015*(guide-p)*mobile[:,None]
        locations = (p[indices]*bary[:,:,None]).sum(1)
        contacts = []
        for k,point in enumerate(locations):
            near,normal,face,d = tree.find_nearest(point)
            gap = float(np.dot(point-np.asarray(near),np.asarray(normal)))
            if gap < clearance:
                contacts.append((k,min(.07,clearance-gap)*np.asarray(normal)))
        if contacts:
            selected = np.array([item[0] for item in contacts])
            correction = np.array([item[1] for item in contacts])
            sub = indices[selected]
            bw = bary[selected]
            w = bw*mobile[sub]
            scale_w = w/np.maximum((bw*w).sum(1,keepdims=True),.08)
            push = np.zeros_like(p); total = np.zeros(len(p))
            for k in range(3):
                np.add.at(push,sub[:,k],correction*(bw[:,k]*scale_w[:,k])[:,None])
                np.add.at(total,sub[:,k],bw[:,k])
            p += push/np.maximum(total[:,None],1)
        p[mobile==0] = base[mobile==0]
    # Final narrow phase. Push a connected part toward its authored exterior,
    # including the middle of long triangles missed by a vertex-only fit.
    radial=rest.mean(0)-np.array([0,rest[:,1].mean(),.01])
    radial=radial@waistrot;radial/=np.linalg.norm(radial)
    up=waistrot[1]
    lateral=np.cross(up,radial)
    pre_contact=p.copy()
    extension=.009+1.15*(rest[:,1].max()-rest[:,1])
    faces=panel['faces']
    best=p.copy()
    best_score=(float('inf'),float('inf'))
    for correction_axis in (radial, radial+up,radial+2*up,radial+lateral,radial-lateral,up):
      outward=correction_axis/np.linalg.norm(correction_axis)
      p=pre_contact.copy()
      for it in range(22):
        collisions=legtree.overlap(BVHTree.FromPolygons(p.tolist(),faces.tolist(),all_triangles=True))
        if not collisions:break
        affected=np.unique([f for _,f in collisions])
        verts=np.unique(faces[affected])
        move=np.zeros(len(p))
        probes=np.vstack([p[verts],p[faces[affected]].mean(1)])
        groups=[np.array([v]) for v in verts]+list(faces[affected])
        for point,group in zip(probes,groups):
            hit,_,face,d=legtree.ray_cast(point+.65*outward,-outward,1.)
            extent=.012 if hit is None else max(.012,.65-d+.010)
            np.maximum.at(move,group,min(.09,extent))
        # Blend the outward lift into the neighbouring triangles so the
        # intersected panel cannot form a single bent spike along a long edge.
        for _ in range(4):
            decay=panel['lengths']*.32
            np.maximum.at(move,a,move[b]-decay)
            np.maximum.at(move,b,move[a]-decay)
        move=np.minimum(move,np.maximum(0,extension-(p-base)@outward))
        if move.max()<.0001:break
        p+=move[:,None]*outward
      remaining=len(legtree.overlap(BVHTree.FromPolygons(p.tolist(),faces.tolist(),all_triangles=True)))
      score=(remaining,np.linalg.norm(p-pre_contact,axis=1).mean())
      if score<best_score:best_score,best=score,p.copy()
      if remaining==0:break
    return (best-base)[panel['seam']]


def evaluate(frame):
    posed = np.split(np.fromfile(root/f'f{frame}.bin','<f4').reshape(-1,3),cuts)
    tree = BVHTree.FromPolygons(posed[0].tolist(),body_faces,all_triangles=True)
    legs=BVHTree.FromPolygons(posed[0].tolist(),lower_faces,all_triangles=True)
    cintura=posed[0][waist]
    u,_,v=np.linalg.svd(rest_waist.T@(cintura-cintura.mean(0)))
    if np.linalg.det(u@v)<0:u[:,-1]*=-1
    rotation=u@v
    values = []
    pair_count = 0
    for panel in panels:
        skin = posed[panel['j']]
        delta = solve(panel,skin,tree,legs,rotation)
        cooked = skin[panel['nearest']]+delta[panel['nearest']]
        sheet = BVHTree.FromPolygons(cooked.tolist(),panel['faces'].tolist(),all_triangles=True)
        pair_count += sum(bool(leg_faces[i]) for i,_ in tree.overlap(sheet))
        values.append(delta)
    return np.vstack(values),pair_count


if __name__=='__main__':
    out.mkdir(parents=True,exist_ok=True)
    frames = list(map(int,os.environ['DW8_FRAMES'].split(','))) if 'DW8_FRAMES' in os.environ else range(1,meta['frames']+1)
    baked = np.zeros((meta['frames'],sum(len(p['seam']) for p in panels),3),dtype='<f4')
    contacts={}
    for frame in frames:
        value,pairs = evaluate(frame)
        baked[frame-1]=value;contacts[frame]=pairs
        if len(frames)<=20 or frame%100==0: print('Pose',frame,'leg pairs',pairs,flush=True)
    data_file=out/'skirt-offsets.f32.bin'
    data_file.write_bytes(baked.tobytes())
    (out/'quality.json').write_text(json.dumps(contacts))
    pieces = []
    for panel in panels:
        ids=panel['active'].tolist()
        inner_name=panel['name']+'in'
        inner=meshes[inner_name]['primitives'][0]
        inner_pos=accessor(inner['attributes']['POSITION']).astype(float)
        # Geometric reconstruction pairs the identical inner and outer sheet
        # corners even where their authored UVs and vertex orders differ.
        distance=np.linalg.norm(inner_pos[:,None]-panel['src'][panel['active']][None,:],axis=2)
        if distance.min(1).max()>.002: raise ValueError('Unmatched lining: '+inner_name)
        pieces.append(dict(mesh=panel['name'],active=ids,inner=inner_name,innerToActive=distance.argmin(1).tolist()))
    record=dict(frameCount=meta['frames'],frameTime=meta['frameTime'],file=data_file.name,
                sha256=hashlib.sha256(data_file.read_bytes()).hexdigest(),parts=pieces)
    (out/'skirt-contact.json').write_text(json.dumps(record,separators=(',',':'))+'\n')
