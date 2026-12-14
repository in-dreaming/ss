from gather_fold import *
def reg(n):
 if 'thigh' in n:return 0
 if any(x in n for x in ('calf','ball','toe','foot')) and n.endswith('_r'):return 1
 if any(x in n for x in ('pelvis','spine')):return 2
 return 3
def groups():
 tags=np.array([reg(n) for n in qa.M['boneNames']])[qa.J];wi=np.zeros((len(tags),4))
 for k in range(4):wi[:,k]=((tags==k)*qa.W).sum(1)
 return wi[qa.bodyTri].sum(1).argmax(1)
def cat(t,labels,k):
 st=t.surf, t.ed;t.surf=qa.make_scene(t.body,qa.bodyTri[labels==k]);t.ed=qa.edges(qa.bodyTri[labels==k]);return st
if __name__=='__main__':
 data=np.load(T/'ss-slit-pleats-delta.npy');gg=groups()
 for f in [423,438,448,461]:
  t=Tester(f);z=Zm[f];q=z+data[f,:429].reshape(13,33,3)
  for k in [1,2]:
   st=cat(t,gg,k);a,ids=t.test(render(z),True);b,id2=t.test(render(q),True)
   print(f,['','calf','pelvis'][k],a,b,(ru[ids].min(),ru[ids].max(),cu[ids].min(),cu[ids].max()) if len(ids) else [],flush=True);t.surf,t.ed=st
