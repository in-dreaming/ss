from gather_fold import *
from scipy.ndimage import gaussian_filter
from stage import amount
def main():
 f0,f1=405,480;N=f1-f0+1;vals=np.zeros((N,13,33));ns=np.zeros((N,3));raw=np.zeros((N,13,33,3));entries=[];amp=[]
 for f in range(f0,f1+1):
  a=ease(f);tt=Support(f);entries.append(tt);threshold=3*a
  if a:
   for top in np.arange(3,13,.75)*a:
    q,e,h,n,tt=calc(top,2.6*a,70,f)
    if not e:threshold=top;break
   else:threshold=12*a
  amp.append(min(12*a,threshold+1.5*a))
 amp=np.maximum(amp,gaussian_filter1d(maximum_filter1d(amp,7),2.8))
 for j,f in enumerate(range(f0,f1+1)):
  a=ease(f);tt=entries[j];top=amp[j];x=remap(tt.x,top,2.6*a);out,e,h,n,tt=calc(top,2.6*a,70,f);print(f'unclear {f}: {e}') if e else None;vals[j]=np.einsum('ijk,k->ij',out-x,n);ns[j]=n;raw[j]=x
 ext=maximum_filter1d(vals,5,axis=0,mode='nearest'); vals=np.maximum(vals,gaussian_filter1d(ext,1.6,axis=0,mode='nearest'))*1.02
 dcache=np.zeros((745,588,3));fail=[]
 for j,f in enumerate(range(f0,f1+1)):
  x=raw[j]+vals[j,:,:,None]*ns[j];tt=entries[j];h,vi=tt.test(render(x),True)
  if h:fail.append((f,h))
  if f in [420,423,438,448,460]:print(f,'top',round(amp[j],2),'max',round(np.linalg.norm(x-tt.x,axis=2).max(),3),quality(tt.x,x))
  dcache[f,:429]=(x-Zm[f]).reshape(-1,3)
 Dst=T/'ss-freefit-slit-pleats';Dst.mkdir(exist_ok=True);cm=json.load(open(BASE/'physics/cache.json',encoding='utf8'));ori=np.fromfile(BASE/'physics'/cm['file'],dtype='<i2').astype('i4').reshape(745,588,3);sh=cm['sha256'];assert sh.startswith('08d55215');new=(ori+np.rint(dcache/cm['metresPerUnit']).astype('i4')).astype('<i2').tobytes();(Dst/cm['file']).write_bytes(new);cm['sha256']=hashlib.sha256(new).hexdigest();cm['beltGuide']=dict(file='../slit-repair/belt/waist.i16.bin',vertexCount=66,source=sh);cm['slitPanel']={'source':sh,'activeNativeFrames':[f0,f1],'maxDeltaMm':float(np.linalg.norm(dcache,axis=2).max()*1000),'method':'Right-front material below waist glides along fitted skirt; gather width recovers longitudinal folds, using independent skin-based support over raised thigh.'};(Dst/'cache.json').write_text(json.dumps(cm,ensure_ascii=False,indent=2),encoding='utf8')
 print('stage',Dst,'failing',fail,'maxDelta',cm['slitPanel']['maxDeltaMm'])
 np.save(T/'ss-slit-pleats-delta.npy',dcache)
if __name__=='__main__':main()
