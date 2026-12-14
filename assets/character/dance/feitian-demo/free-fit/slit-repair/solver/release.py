import fit as F
from fit import np
import open3d as o
from scipy.ndimage import gaussian_filter, maximum_filter
def unit(v):return v/max(np.linalg.norm(v),1e-12)
def frame(p,body):
 # Fitted, anatomically right-facing thigh frame. Use a repeatable sign for PCA even if the skeleton turns.
 vert=body[F.skinIds];cen=vert.mean(0);d=np.linalg.svd(vert-cen,full_matrices=False)[2][0]
 right=p[0,24]-p[0,8];fr=p[0,0]-p[0,16];d*=np.sign(d@right);x=unit(right*np.array([1.,0,1.]));z=unit(fr*np.array([1.,0,1.]));return cen,d,x,z,unit(np.cross(d,[0.,1.,0.]))
def smooth(t):t=np.clip(t,0,1);return t*t*(3-2*t)
def curve(p,u):
 lo=np.minimum(np.floor(u).astype(int),31);v=(u-lo)[...,None];i=np.arange(len(p))[:,None];return p[i,lo]*(1-v)+p[i,lo+1]*v
from pathlib import Path
from functools import lru_cache
import os,sys
def fixed():
 m=F.mp;d=(F.TEMP/'ss-freefit-transfer-slit-lip.bin').read_bytes();F.ix=np.frombuffer(d,'<u2',m['n']*3,m['ind']).reshape(-1,3);F.w=np.frombuffer(d,'<f4',m['n']*3,m['w']).reshape(-1,3);F.h=np.frombuffer(d,'<f4',m['n'],m['distance'])
