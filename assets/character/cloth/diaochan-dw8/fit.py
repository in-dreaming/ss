"""Fit the XNALara export of DW8 Diaochan's default costume to Aera's bind pose.
Run with Python, numpy, scipy and Pillow. Inputs are the source .mesh and the Aera GLB.
"""
import argparse
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def read_xna(path):
    buf = io.BytesIO(path.read_bytes())

    def number(fmt):
        return struct.unpack('<' + fmt, buf.read(struct.calcsize('<' + fmt)))[0]

    def string():
        n = number('B')
        if n & 128:
            n = (n & 127) + 128 * number('B')
        return buf.read(n).decode('utf-8')

    bones = []
    for _ in range(number('I')):
        bones.append((string(), number('h'), struct.unpack('<3f', buf.read(12))))
    meshes = []
    for _ in range(number('I')):
        name, layers = string(), number('I')
        textures = [(string(), number('I')) for _ in range(number('I'))]
        dtype = np.dtype([('p','<f4',3),('n','<f4',3),('color','u1',4),('uvt','<f4',(layers,6)),('j','<i2',4),('w','<f4',4)])
        nv = number('I')
        points = np.frombuffer(buf.read(nv*dtype.itemsize), dtype)
        nt = number('I')
        faces = np.frombuffer(buf.read(nt*12), '<u4').reshape(-1,3)
        meshes.append((name, points, faces, textures))
    assert buf.tell() == len(buf.getbuffer())
    return bones, meshes


def read_glb(path):
    b = path.read_bytes()
    n = struct.unpack_from('<I',b,12)[0]
    return json.loads(b[20:20+n]),b[28+n:]


def attribute(g,blob,accessor):
    a = g['accessors'][accessor]
    views = g['bufferViews'][a['bufferView']]
    offset = a.get('byteOffset',0) + views.get('byteOffset',0)
    dtype = {5126:'<f4',5123:'<u2',5121:'u1',5125:'<u4'}[a['componentType']]
    dim = {'MAT4':16,'VEC4':4,'VEC3':3,'VEC2':2,'SCALAR':1}[a['type']]
    return np.frombuffer(blob,dtype,a['count']*dim,offset).reshape(-1,dim)



class BodyFit:
    def __init__(self, g, blob, bones):
        skin = g['skins'][0]
        self.names = [g['nodes'][i]['name'] for i in skin['joints']]
        matrices = attribute(g,blob,skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
        self.centers = dict(zip(self.names,np.linalg.inv(matrices)[:,:3,3]))
        self.xna = {name:np.asarray(pos) for name,_,pos in bones}
        body=g['meshes'][0]['primitives'][0]
        collar=g['meshes'][1]['primitives'][0]
        # Aera's Face skin extends below the clavicles. EVE retains this
        # original shoulder collar; fitting against Body skin alone puts the
        # necklace inside the neck/shoulder seam on a raised-arm pose.
        part_data=[];indices=[]
        for prim,is_collar in ((body,False),(collar,True)):
            attrs=[attribute(g,blob,prim['attributes'][n]) for n in ('POSITION','NORMAL','JOINTS_0','WEIGHTS_0')]
            faces=attribute(g,blob,prim['indices']).reshape(-1,3)
            if is_collar:
                faces=faces[attrs[0][faces,1].max(axis=1)<1.535]
                used,new=np.unique(faces,return_inverse=True)
                attrs=[x[used] for x in attrs];faces=new.reshape(-1,3)
            indices.append(faces.astype(int)+sum(len(a[0]) for a in part_data))
            part_data.append(attrs)
        self.p,self.n,self.j,self.w=[np.concatenate([a[i] for a in part_data]) for i in range(4)]
        idx=np.concatenate(indices)
        if self.w.max()>1.01:self.w=self.w/np.iinfo(self.w.dtype).max
        self.tree = cKDTree(self.p)
        names = np.array(self.names)[self.j[np.arange(len(self.p)), self.w.argmax(1)]]
        arm = np.array([any(x in n for x in ('arm','hand','thumb','index','middle','pinky','ring','wrist','metacarpal')) for n in names])
        # An arm can be closer than the corresponding flank in Aera's A-pose.
        # Keep garment pieces on their anatomical region before interpolating
        # the actual target body's weights and projecting onto its surface.
        torso = ~arm
        self.regions = {}
        for kind, mask in [('arm_l',arm & (self.p[:,0]>0)),('arm_r',arm & (self.p[:,0]<0)),('torso',torso)]:
            indices=np.nonzero(mask)[0]
            faces=idx[mask[idx].all(1)]
            self.regions[kind]=(indices,cKDTree(self.p[indices]),self.p[faces],cKDTree(self.p[faces].mean(1)))
        self.surface = self.p[idx[~arm[idx].any(1)]]
        self.surfy = self.surface[:,:,1]
        self.ymin = self.surfy.min(1); self.ymax = self.surfy.max(1)
        self.slices = {}

    def torso_surface(self,y):
        key = int(np.round(y*500))
        if key in self.slices:return self.slices[key]
        h = key/500+.000001
        t = self.surface[(self.ymin<h)&(self.ymax>h)]
        lines = []
        if len(t):
            q = np.roll(t,-1,axis=1)
            hit = (t[:,:,1]<h)!=(q[:,:,1]<h)
            a,b = t[hit],q[hit]
            pts = a+(b-a)*((h-a[:,1])/(b[:,1]-a[:,1]))[:,None]
            lines = pts[:,[0,2]].reshape(-1,2,2)
        self.slices[key] = lines
        return lines

    def envelope(self,point,pad):
        y = point[1]
        # The torso centerline follows the spine in the glTF rest pose.
        center_z = np.interp(y,[.35,.65,.95,1.18,1.39,1.48],[.012,.018,.026,.035,.015,-.01])
        center = np.array([0.,center_z])
        p = point[[0,2]]-center
        radius = np.linalg.norm(p)
        if radius < .002:return
        direction = p/radius
        lines = self.torso_surface(y)
        if not len(lines):return
        start = lines[:,0]-center;span=lines[:,1]-lines[:,0]
        det = direction[0]*span[:,1]-direction[1]*span[:,0]
        valid = np.abs(det)>1e-9
        start=start[valid];span=span[valid];det=det[valid]
        t = (start[:,0]*span[:,1]-start[:,1]*span[:,0])/det
        u = (start[:,0]*direction[1]-start[:,1]*direction[0])/det
        hits=t[(u>=0)&(u<=1)&(t>0)]
        if len(hits) and radius < hits.max()+pad:
            point[[0,2]] = center+direction*(hits.max()+pad)

    def arm(self,p,sign):
        side='left' if sign>0 else 'right'
        suffix='l' if sign>0 else 'r'
        xnames=['arm '+side+' '+name for name in ('shoulder 2','elbow','wrist','finger 3b')]
        dnames=[name+'_'+suffix for name in ('upperarm','lowerarm','hand','middle_02')]
        src = np.array([self.xna[n] for n in xnames])
        dst = np.array([self.centers[n] for n in dnames])
        seg=min(2,max(0,np.searchsorted(src[:,0]*sign,p[0]*sign)-1))
        a,b=src[seg:seg+2];ta,tb=dst[seg:seg+2]
        d=b-a;td=tb-ta
        blend=np.dot(p-a,d)/np.dot(d,d)
        unit=d/np.linalg.norm(d);target=td/np.linalg.norm(td)
        cross=np.cross(unit,target)
        rot=Rotation.from_rotvec(cross/max(1e-9,np.linalg.norm(cross))*np.arccos(np.clip(np.dot(unit,target),-1,1)))
        return ta+blend*td+rot.apply(p-a-blend*d)*1.12

    def positions(self, points, name):
        result=[]
        for source in points:
            x,y,z=source
            is_arm=abs(x)>.208 and y>1.28
            if is_arm:
                p=self.arm(source,1 if x>=0 else -1)
                distances,idx=self.tree.query(p,k=4)
                n=self.n[idx].mean(0);n/=max(np.linalg.norm(n),1e-8)
                gap=np.dot(p-self.p[idx[0]],n)
                if gap<.008:p+=n*(.008-gap)
            else:
                h = np.interp(y,[0,.1,.49,.89,1.05,1.19,1.38,1.48],[0,.077,.485,.929,1.057,1.203,1.39,1.48])
                width = np.interp(y,[.2,.7,.98,1.1,1.35,1.47],[1.09,1.13,1.17,1.11,1.17,1.08])
                depth = np.interp(y,[.2,.93,1.2,1.42],[1.10,1.13,1.15,1.09])
                offset = np.interp(y,[.2,.98,1.24,1.45],[.010,.022,.025,-.005])
                p=np.array([x*width,h,z*depth+offset])
                # Preserve original decorative layering. Rings on the thigh are
                # local; they must not be wrapped around the entire pelvis.
                if h>1.36:
                    # A necklace lies on the top of the collar. At the shoulder,
                    # a horizontal line can hit the far sleeve instead of the
                    # neck. Let the true local surface choose its normal.
                    near_neck=np.clip((.19-abs(x))/.10,0,1)
                    p[1]+=.022*np.clip((h-1.36)/.075,0,1)*near_neck
                elif h>.81 or ('skirt' in name and h>.32):
                    gap=.009 if 'skirt' in name else .007
                    if name in ('sash','sashin','belt','metal','metal2','metal2in'):gap+=.006
                    self.envelope(p,gap)
            result.append(p)
        return np.asarray(result)

    def region(self,p):
        return ('arm_l' if p[0]>0 else 'arm_r') if abs(p[0])>.208 and p[1]>1.28 else 'torso'

    def clearance(self,points,source,pad):
        # Closest point on the actual triangulated target skin, including edge
        # and vertex regions. Re-evaluate after each move around curved seams.
        for kind,(_,_,tris,tree) in self.regions.items():
            ids=np.array([i for i,p in enumerate(source) if self.region(p)==kind],dtype=int)
            if not len(ids):continue
            query=points[ids].copy()
            for _ in range(3):
                _,ids_near=tree.query(query,k=28)
                t=tris[ids_near];a=t[:,:,0];ab=t[:,:,1]-a;ac=t[:,:,2]-a
                n=np.cross(ab,ac);n/=np.maximum(np.linalg.norm(n,axis=2)[:,:,None],1e-12)
                delta=query[:,None,:]-a
                plane=query[:,None,:]-(delta*n).sum(2)[:,:,None]*n
                options=[]
                for side in range(3):
                    st=t[:,:,side];edge=t[:,:,(side+1)%3]-st
                    u=np.clip(((query[:,None,:]-st)*edge).sum(2)/np.maximum((edge*edge).sum(2),1e-16),0,1)
                    options.append(st+u[:,:,None]*edge)
                options.append(plane)
                candidates=np.stack(options,2)
                ds=((candidates-query[:,None,None,:])**2).sum(3)
                for side in range(3):
                    st=t[:,:,side];edge=t[:,:,(side+1)%3]-st
                    outside=(np.cross(edge,plane-st)*n).sum(2)<-1e-11
                    ds[:,:,3][outside]=np.inf
                closest=ds.reshape(len(query),-1).argmin(1);face,feature=np.divmod(closest,4)
                row=np.arange(len(query));normal=n[row,face];cp=candidates[row,face,feature]
                signed=((query-cp)*normal).sum(1)
                correction=np.clip(pad-signed,0,.075)
                query+=normal*correction[:,None]
            points[ids]=query

    def weights(self,points,source,name):
        joints=np.zeros((len(points),4),dtype='<u2')
        weights=np.zeros((len(points),4),dtype='<f4')
        d=np.zeros((len(points),6));near=np.zeros((len(points),6),dtype=int)
        for kind,(group,tree,_,_) in self.regions.items():
            ids=np.array([i for i,p in enumerate(source) if self.region(p)==kind],dtype=int)
            if len(ids):
                d[ids],local=tree.query(points[ids],k=6)
                near[ids]=group[local]
        for i,(x,y,z) in enumerate(points):
            values={}
            if 'skirt' in name or (source[i,1]<1.035 and name in ('sash','sashin','belt','flowers','flowersin','xropes1ain','xropes1b','xropes2')):
                # Leave the belt on the pelvis. Each free side follows its own
                # hip as it lifts, while the shared center seam blends both.
                leg=np.clip((1.015-y)/.23,0,1)
                left=np.clip(.5+x/.105,0,1)
                values[self.names.index('pelvis')]=1-leg
                for side,factor in (('l',left),('r',1-left)):
                    calf=np.clip((.55-y)/.18,0,1)*.8
                    values[self.names.index('thigh_'+side)]=leg*factor*(1-calf)
                    values[self.names.index('calf_'+side)]=leg*factor*calf
            else:
                for n,falloff in zip(near[i],1/np.maximum(.001,d[i])**2):
                    for j,w in zip(self.j[n],self.w[n]):
                        if w:values[j]=values.get(j,0)+w*falloff
            best=sorted(values,key=values.get,reverse=True)[:4]
            total=sum(values[j] for j in best)
            joints[i,:len(best)]=best;weights[i,:len(best)]=[values[j]/total for j in best]
        return joints,weights


def subdivide_for_fit(pos,uv,faces,steps):
    # Thin ornaments and low-poly torso strips need sub-triangle support; shared
    # edges use the same midpoint, preserving seams, UV islands and outlines.
    for _ in range(steps):
        a,b,c=faces.T
        edges=np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
        unique,inverse=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True)
        ab,bc,ca=np.split(inverse+len(pos),3)
        pos=np.vstack((pos,pos[unique].mean(1)));uv=np.vstack((uv,uv[unique].mean(1)))
        faces=np.vstack((np.stack((a,ab,ca),1),np.stack((ab,b,bc),1),np.stack((ca,bc,c),1),np.stack((ab,bc,ca),1)))
    return pos,uv,faces


def normals(points, indices):
    v=points[indices]
    face=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
    out=np.zeros_like(points)
    for side in range(3):np.add.at(out,indices[:,side],face)
    return out/np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-12)


class Gltf:
    def __init__(self):
        self.d={'asset':{'version':'2.0','generator':'DW8 XNALara costume fit'},'scene':0,'scenes':[{'nodes':[]}],
                'nodes':[],'meshes':[],'materials':[],'images':[],'textures':[],'skins':[],'accessors':[],'bufferViews':[]}
        self.b=bytearray()

    def view(self,data):
        self.b.extend(bytes((-len(self.b))%4));off=len(self.b);self.b.extend(data)
        self.d['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':len(data)})
        return len(self.d['bufferViews'])-1

    def array(self,arr,typ,comp,bounds=False):
        a=np.ascontiguousarray(arr,dtype={5126:'<f4',5123:'<u2',5125:'<u4'}[comp])
        acc={'bufferView':self.view(a.tobytes()),'componentType':comp,'type':typ,'count':len(a)}
        if bounds:acc.update(min=a.min(0).tolist(),max=a.max(0).tolist())
        self.d['accessors'].append(acc)
        return len(self.d['accessors'])-1

    def image(self,image,name):
        f=io.BytesIO();image.save(f,format='PNG')
        self.d['images'].append({'name':name,'mimeType':'image/png','bufferView':self.view(f.getvalue())})
        self.d['textures'].append({'source':len(self.d['images'])-1})
        return len(self.d['textures'])-1

    def save(self,path):
        self.d['buffers']=[{'byteLength':len(self.b)}]
        self.b.extend(bytes((-len(self.b))%4));j=json.dumps(self.d,separators=(',',':')).encode()
        j+=b' '*((-len(j))%4)
        path.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(j)+len(self.b))+struct.pack('<I4s',len(j),b'JSON')+j+
                         struct.pack('<I4s',len(self.b),b'BIN\0')+self.b)


def run(source,body,out):
    bones,meshes=read_xna(source)
    actor,blob=read_glb(body);fit=BodyFit(actor,blob,bones);file=Gltf();g=file.d
    diffuse=Image.open(source.parent/'model_diffuse.tga')
    normal=np.asarray(Image.open(source.parent/'model_normal.tga')).copy()
    normal[:,:,1]=255-normal[:,:,1]  # DirectX tangent space to glTF.
    spec=Image.open(source.parent/'model_spec.tga').convert('RGB')
    base=file.image(diffuse,'DW8 original diffuse and opacity')
    normal_map=file.image(Image.fromarray(normal),'DW8 tangent-space normal')
    spec_map=file.image(spec,'DW8 original RGB specular color')
    rough=np.asarray(spec).mean(2)/255
    orm=np.stack((np.ones_like(rough),np.clip(.83-.5*np.sqrt(rough),.34,.83),np.zeros_like(rough)),axis=-1)
    packed=file.image(Image.fromarray(np.uint8(orm*255)),'DW8 specular to roughness')
    colors=np.asarray(diffuse)[:,:,:3].astype('f4')/255.
    # Warm reflective gold has red > green > blue in this atlas. Turquoise
    # stones, flesh and silk continue to use the dielectric branch.
    gold=np.clip((colors[:,:,0]-colors[:,:,2]-.026)*7,0,1)*np.clip((colors[:,:,1]-colors[:,:,2]+.015)*10,0,1)
    orm[:,:,2]=gold*(.38+.55*np.sqrt(rough))
    ornament=file.image(Image.fromarray(np.uint8(orm*255)),'DW8 selective gilding and roughness')
    g['extensionsUsed']=['KHR_materials_specular']
    mats={}
    for metal in (False,True):
        for cutout in (False,True):
            m={'name':'DW8 '+('gilded ornaments' if metal else 'silk brocade')+(' lace' if cutout else ''),
               'pbrMetallicRoughness':{'baseColorTexture':{'index':base},'roughnessFactor':.76 if metal else 1.,
                                      'metallicFactor':1. if metal else 0.,'metallicRoughnessTexture':{'index':ornament if metal else packed}},
               'extensions':{'KHR_materials_specular':{'specularColorTexture':{'index':spec_map},'specularFactor':.9 if metal else .5}},
               'normalTexture':{'index':normal_map,'scale':.62},'doubleSided':False}
            if cutout:m.update(alphaMode='MASK',alphaCutoff=.22)
            mats[(metal,cutout)]=len(g['materials']);g['materials'].append(m)
    # Preserve the Aera bind basis (the source GLB armature has a .01 root).
    # Meshes are in metres and use the source world-space inverse bind matrices.
    rawskin=actor['skins'][0]
    bind=attribute(actor,blob,rawskin['inverseBindMatrices'])
    keep=set(rawskin['joints'])|set(actor['scenes'][0]['nodes'])
    remap={k:i for i,k in enumerate(sorted(keep))}
    for k in sorted(keep):
        old=actor['nodes'][k];node={s:v for s,v in old.items() if s not in ('children','skin','mesh')}
        if 'children' in old:node['children']=[remap[c] for c in old['children'] if c in keep]
        g['nodes'].append(node)
    g['scenes'][0]['nodes']=[remap[i] for i in actor['scenes'][0]['nodes']]
    g['skins']=[{'name':'Aera garment bind','joints':[remap[i] for i in rawskin['joints']],
                 'inverseBindMatrices':file.array(bind,'MAT4',5126)}]
    info=[]
    for label,raw,faces,textures in meshes:
        part=label.split('_')[1]
        if not part.startswith(('skirt','sleeves','sash','belt','suit','metal','flowers','xropes')):continue
        # Keep body jewelry and embroidery. EVE retains her own head and shoes;
        # the mixed metal primitives contain the original crown, rings and heels.
        if part.startswith('metal'):
            p=raw['p'][faces];keep_faces=(p[:,:,1].max(1)<1.485)&(p[:,:,1].min(1)>.32)&(np.abs(p[:,:,0]).max(1)<.64)
            faces=faces[keep_faces]
        ix,faces=np.unique(faces.reshape(-1),return_inverse=True)
        faces=faces.reshape(-1,3);raw=raw[ix]
        old=raw['p'].astype('f8')
        w=np.cross(old[faces[:,1]]-old[faces[:,0]],old[faces[:,2]]-old[faces[:,0]])
        if np.median(np.einsum('ij,ij->i',w,raw['n'][faces].mean(1)))<0:faces=faces[:,[0,2,1]]
        uv=raw['uvt'][:,0,:2]
        if not part.startswith('skirt'):
            steps=2 if part in ('belt','suit','sash','sashin','metal','metal2','metal2in') else 1
            old,uv,faces=subdivide_for_fit(old,uv,faces,steps)
        pos=fit.positions(old,part)
        if not part.startswith('skirt'):
            gap=.008 if part.startswith(('metal','belt','sash','flowers','xropes')) else .005
            fit.clearance(pos,old,gap)
        joint,weight=fit.weights(pos,old,part)
        dynamic='skirt' if part.startswith('skirt') else 'sleeve' if part.startswith('sleeves') else 'sash' if part.startswith('sash') else 'bodice' if part=='suit' else 'ornament'
        name='DW8_'+part
        attrs={'POSITION':file.array(pos,'VEC3',5126,True),'NORMAL':file.array(normals(pos,faces),'VEC3',5126),
               'TEXCOORD_0':file.array(uv,'VEC2',5126),'JOINTS_0':file.array(joint,'VEC4',5123),
               'WEIGHTS_0':file.array(weight,'VEC4',5126)}
        primitive={'attributes':attrs,'indices':file.array(faces.flatten(),'SCALAR',5123),
                   'material':mats[(part.startswith('metal'),label.startswith('25_'))]}
        mesh_idx=len(g['meshes']);extras={'costumePart':dynamic,'sourcePart':part}
        g['meshes'].append({'name':name,'primitives':[primitive]})
        g['scenes'][0]['nodes'].append(len(g['nodes']));g['nodes'].append({'name':name,'mesh':mesh_idx,'skin':0,'extras':extras})
        info.append({'node':name,'costumePart':dynamic,'vertices':len(pos),'triangles':len(faces)})
    file.save(out)
    print(out,len(info),'meshes;',sum(x['triangles'] for x in info),'triangles')
    out.with_suffix('.json').write_text(json.dumps({'model':'DW8 default Diaochan','source':'Love2Raid / Sticklove XNALara port, Koei Tecmo / Omega Force','coords':'Aera actor world bind; metres, Y up, Z forward','garments':info},indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('aera',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    run(args.source,args.aera,args.output)
