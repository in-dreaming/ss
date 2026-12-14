"""Contact projection for the selected Hanfu panels against the actual posed Aera triangles.

Positions are in world metres. Only the residual is exported by the caller. The original
garment, original NeDO trajectory, skin and joint tracks are never modified in this module.
"""
import numpy as np
import open3d as o3
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

T=o3.core.Tensor
def norm(a):return np.sqrt(np.einsum('ij,ij->i',a,a))
def unit(a):return a/np.maximum(norm(a),1e-9)[:,None]

class Collider:
    def __init__(self, v,tri,threads):
        self.n=threads
        self.sc=o3.t.geometry.RaycastingScene(nthreads=threads)
        self.sc.add_triangles(T(np.ascontiguousarray(v,dtype=np.float32)),T(np.ascontiguousarray(tri,dtype=np.uint32)))

    def field(self,p):
        p=np.ascontiguousarray(p,np.float32)
        r=self.sc.compute_closest_points(T(p),nthreads=self.n)
        c=r['points'].numpy();n=r['primitive_normals'].numpy()
        delta=p-c;d=norm(delta)
        # The oriented closest-point test handles open skin seams. At an edge or crease use
        # the actual radial gradient, rather than a single arbitrarily chosen triangle normal.
        inward=np.einsum('ij,ij->i',delta,n)<0
        scale=np.where(inward,-1.,1.).astype('f')
        normal=delta/np.maximum(d[:,None],1e-10)*scale[:,None]
        deg=d<1e-7;normal[deg]=n[deg]
        return d*scale,normal

    def rays(self,p,d):
        if not len(p):return np.empty(0,np.float32)
        return self.sc.cast_rays(T(np.ascontiguousarray(np.column_stack((p,d)),np.float32)),nthreads=self.n)['t_hit'].numpy()

    def cross_edges(self,p,edges):
        a=p[edges[:,0]];u=p[edges[:,1]]-a;le=norm(u);dr=u/np.maximum(le[:,None],1e-9)
        hit=self.rays(a,dr)
        mask=(le>.00024)&(hit>.00008)&(hit<le-.00008)
        return edges[mask],np.clip(hit[mask]/le[mask],0,1)

class RepairTopology:
    def __init__(self, cloth_rest, cloth_triangles, region):
        rest=np.ascontiguousarray(cloth_rest,np.float32);tri=np.asarray(cloth_triangles,dtype=np.int32).reshape(-1,3)
        self.region=np.asarray(region,dtype=np.uint8)
        self.nv=len(rest)
        ed=np.sort(np.concatenate((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]])),1)
        ed=np.unique(ed[ed[:,0]!=ed[:,1]],axis=0)
        self.edges=ed[(self.region[ed[:,0]]>0)&(self.region[ed[:,0]]==self.region[ed[:,1]])].copy()
        self.tri=tri[(self.region[tri[:,0]]>0)&(self.region[tri[:,0]]==self.region[tri[:,1]])&(self.region[tri[:,2]]==self.region[tri[:,0]])]
        # Reconcile texture/mesh seams in the correction field, preserving their existing 3D positions.
        _,idx,first=np.unique(np.round(rest*1e5).astype('i'),axis=0,return_index=True,return_inverse=True)
        same=idx[first]!=np.arange(len(rest));seams=np.stack((np.where(same)[0],idx[first[same]]),1)
        le=norm(rest[ed[:,0]]-rest[ed[:,1]])
        w=np.clip(.006/np.maximum(le,.001),.2,4.).astype('f')
        er=np.concatenate([ed,seams]);w=np.r_[w,np.full(len(seams),4,np.float32)]
        js=np.r_[er[:,0],er[:,1]];ks=np.r_[er[:,1],er[:,0]];ww=np.repeat(w[None,:],2,axis=0).ravel()
        A=sparse.csr_matrix((ww,(js,ks)),shape=(self.nv,self.nv),dtype='f')
        scale=1/np.maximum(np.asarray(A.sum(axis=1)).ravel(),.0001)
        self.A=A.multiply(scale[:,None]).tocsr()
        self.test=np.where(self.region!=0)[0]
        mask=(self.region>0).astype(np.float32)
        for _ in range(4):mask=np.maximum(mask,self.A@mask)
        self.influence=mask[:,None]
        self.stats={}

    def _spread(self, update, hits, count=4):
        # Normalized convolution dilates a smoothly varying contact displacement into nearby
        # free cloth. Direct constrained vertices retain most of their correction. Topological
        # adjacency prevents a sleeve brushing a thigh from welding itself to an unrelated fold.
        w=hits.astype('f'); val=update*w[:,None];mask=w[:,None]
        acc=val.copy();mass=mask.copy()
        for k in range(count):
            val=self.A@val;mask=self.A@mask
            gain=.72**(k+1);acc+=gain*val;mass+=gain*mask
        avg=acc/np.maximum(mass,.0001)
        f=np.minimum(mass,1.)*self.influence
        ans=avg*f
        ans[hits]=.82*update[hits]+.18*avg[hits]
        return ans

    def _classify(self,sc,p):
        ids=self.test;g,n=sc.field(p[ids]);bad=np.flatnonzero(g<-.000015)
        if len(bad):
            occ=sc.sc.compute_occupancy(T(np.ascontiguousarray(p[ids[bad]])),nthreads=sc.n,nsamples=3).numpy()
            bad=bad[occ>.5]
        e,t=sc.cross_edges(p,self.edges)
        return ids[bad],-g[bad],n[bad],e,t

    def solve(self,body_vertices,body_triangles,cloth_vertices,*,frame=None,threads=4,margin=.0035,passes=14,return_stats=False):
        """Move small connected contact islands to the accessible exterior of the skin.

        Two independently projected edge endpoints can escape on opposite sides of a thin arm.
        Pick one escape direction per connected island instead. Reverse rays from outside
        see the *frontmost* skin (e.g. the arm in front of the trunk). Exact segment tests
        then check the complete selected edge set, including edges with both endpoints outside.
        """
        sc=Collider(body_vertices,body_triangles,threads);p=np.ascontiguousarray(cloth_vertices,np.float32).copy();p0=p.copy()
        region=self.region;A=self.A;regionids=(1,2,3);test=self.test
        # In addition to the closest skin-normal direction, probe a deterministic sphere.
        ns=38;h=1-2*(np.arange(ns)+.5)/ns;theta=np.arange(ns)*2.399963229728653
        sphere=np.asarray(np.stack((np.sqrt(1-h*h)*np.cos(theta),h,np.sqrt(1-h*h)*np.sin(theta)),axis=1),np.float32)
        stats={};trace=[];best=p.copy();bestkey=None;bestcounts=None
        for it in range(passes+1):
            bad,depth,nn,ee,t=self._classify(sc,p)
            edge_counts=[int((region[ee[:,0]]==k).sum()) for k in regionids]
            depths=[round(float(depth[region[bad]==k].max(initial=0)*1000),3) for k in regionids]
            if it==0:stats.update(beforeEdges=edge_counts,beforeMm=depths)
            trace.append((len(bad),len(ee)))
            key=(max(depths)>1.0, len(ee)+len(bad)*2, max(depths))
            if bestkey is None or key<bestkey:bestkey=key;best=p.copy();bestcounts=(edge_counts,depths)
            if not len(bad) and not len(ee) or it==passes:break
            touched=np.zeros(len(p),bool);touched[bad]=True;touched[ee.ravel()]=True
            # Connect adjacent constraints around a single contact patch; leave the far side
            # and other folds independent. The transition is expanded separately below.
            patch=touched.copy()
            for _ in range(2):patch|=A@patch.astype('f')>.0001
            idx=np.flatnonzero(patch);_,labels=connected_components(A[idx][:,idx],directed=False)
            tag=np.full(len(p),-1,'i');tag[idx]=labels
            xp=(p[ee[:,0]]*(1-t[:,None])+p[ee[:,1]]*t[:,None]).astype('f')
            step=np.zeros_like(p)
            for label in np.unique(tag[touched]):
                core=np.flatnonzero((tag==label)&touched)
                eb=(tag[ee[:,0]]==label);bb=tag[bad]==label
                # Each inspected crossing point is a witness on the actual skin. Include
                # edge midpoints for edges spanning opposite sides of an anatomical segment.
                use=ee[eb];observations=np.concatenate([p[core], xp[eb], (p[use[:,0]]+p[use[:,1]])*.5])
                if len(observations)>180:
                    samples=observations[np.linspace(0,len(observations)-1,180,dtype=int)]
                    if bb.any():samples=np.concatenate([samples,p[bad[bb][np.argsort(-depth[bb])[:12]]]])
                else:samples=observations
                directions=sphere
                normals=[]
                if bb.any():normals.extend([nn[bb].mean(0),nn[bb][np.argmax(depth[bb])]])
                if eb.any():
                    _,en=sc.field(xp[eb]);normals.append(en.mean(0))
                prev=p[core]-p0[core];normals.append(prev.mean(0))
                extra=np.asarray(normals,'f');extra=extra[norm(extra)>.0001]
                if len(extra):directions=np.concatenate([unit(extra),directions])
                # Reverse rays provide the displacement to the outer surface in a chosen
                # direction. Start beyond a limb diameter to avoid choosing the internal slit
                # between touching skin layers. Directions with a distant unrelated hit are
                # expensive and therefore rejected in favour of a local route.
                L=.42
                starts=samples[None,:,:]+directions[:,None,:]*L
                rays=np.broadcast_to(-directions[:,None,:],starts.shape)
                th=sc.rays(starts.reshape(-1,3),rays.reshape(-1,3)).reshape(len(directions),-1)
                score=np.clip(L-th+margin,0,L)
                # Use the whole island's range; a sparse toe, wrist, or collision at an
                # edge midpoint must not be discarded by a percentile.
                D=score.max(1);cost=.75*D+.25*score.mean(1)
                # For tangency exactly at a silhouette, prefer the outward-facing triangle
                # normal. A slight continuation bias avoids frame-local ping-pong.
                if len(extra):cost+=.0010*(1-directions@unit(extra)[0])
                if norm(prev.mean(0)[None,:])[0]>.002:cost+=.0015*(1-directions@unit(prev.mean(0)[None,:])[0])
                di=int(cost.argmin());direction=directions[di]
                # Confirm the chosen direction against *all* witnesses before moving it.
                full=sc.rays(observations+direction*L,np.broadcast_to(-direction,observations.shape))
                amount=min(float(np.clip(L-full+margin,0,L).max(initial=0))+.0005,.115)
                # An intersection tangent to the ray can miss the entry face; still move
                # far enough to clear the effective mesh thickness and quantisation margin.
                amount=max(amount,margin+.001)
                step[core]=direction*amount
            # A contact island moves coherently, with neighbouring cloth carrying the
            # translation over several edge rings. No secondary surface is written into.
            # Extend a constant core displacement harmonically into a finite feathered band.
            field=step.copy(); w=touched.astype('f')[:,None]; support=w.copy()
            for kk in range(9):
                a=A@field;m=A@w
                new=(support[:,0]==0)&(m[:,0]>.015)&(self.influence[:,0]>.005)
                if not new.any():break
                field[new]=a[new]/m[new]*max(.06,(1-(kk+1)/10)**1.25)
                w[new]=1;support[new]=1
            field=field*self.influence
            p+=field
        stats.update(afterEdges=bestcounts[0],afterMm=bestcounts[1],iterations=len(trace)-1,trace=trace,maxOffsetM=float(norm(best-p0).max(initial=0)))
        self.stats=stats
        return (best,stats) if return_stats else best

