"""Context rows on the same points: published 2D reader maps (need the mesh) and yupengtang/vesuvius-3d-ink (3D volume, CC-BY-NC, read-only)."""
import glob,os,sys,time,urllib.request,urllib.error,numpy as np,tifffile,numcodecs
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import map_coordinates
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/src'); from prepare_pr2877_pherc0841 import OUT_DIR,SEGMENTS,read_tifxyz
W=os.environ.get("RECTOKNIFE_WORK",os.path.expanduser("~/vesuvius-work"))+'/'; NEW=W+'data/bench_clean_eval_v1/'; out={}
SETS={'off':NEW,'tiles':str(OUT_DIR)+'/'}
U='https://huggingface.co/datasets/yupengtang/vesuvius-3d-ink/resolve/main/PHerc0841.zarr/1/c/%d/%d/%d'; Z=numcodecs.Zstd()
def rng(u,h):
    for t in range(6):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={'Range':h}),timeout=40).read()
        except urllib.error.HTTPError as e:
            if e.code==404: return None
            time.sleep(2*(t+1))
        except Exception: time.sleep(2*(t+1))
    raise RuntimeError(u)
IDX={}
def index(s):
    b=rng(U%s,'bytes=-%d'%(2*8*8*16+4)); return s,None if b is None else np.frombuffer(b[:-4],'<u8').reshape(2,8,8,2)
def inner(c):
    s=(c[0]//2,c[1]//8,c[2]//8); ix=IDX[s]
    if ix is None: return c,None
    o,n=map(int,ix[c[0]%2,c[1]%8,c[2]%8])
    if n==0 or o==2**64-1: return c,None
    return c,np.frombuffer(Z.decode(rng(U%s,f'bytes={o}-{o+n-1}')),np.uint8).reshape(128,128,128)
P=[];K=[]
for k,d in SETS.items():
    for seg in SEGMENTS:
        z=np.load(d+f'points_{seg}.npz'); x,n=z['xyz9'][:,::-1].astype(float),z['normal9'][:,::-1].astype(float); K.append((k,seg,len(x)))
        P.append(np.stack([(x+o*n+.5)/2-.5 for o in range(-4,5)]))
        xyz9,s9=read_tifxyz(OUT_DIR/'meshes'/seg/'mesh_9.366um.tifxyz'); H,W_=z['grid_shape']; g=z['grid_yx']
        fy,fx=(g[:,0]+.5)*xyz9.shape[0]/H,(g[:,1]+.5)*xyz9.shape[1]/W_   # fractional position on the 9 um mesh, in nodes
        for f in glob.glob(NEW+f'ink_maps_2d/{SEGMENTS.index(seg)}__*.tif'):
            im=tifffile.imread(f).astype(np.float32); nm=next(t for t in ('ink9um','reader-v3','reader-v4','argus-v3') if t in f)
            out[f'{k}|{seg}|2D {nm}']=map_coordinates(im,[fy*im.shape[0]/xyz9.shape[0]-.5,fx*im.shape[1]/xyz9.shape[1]-.5],order=1,mode='nearest')
Q=np.concatenate([p.reshape(-1,3) for p in P]); i0=np.floor(Q).astype(int); f=Q-i0
need={tuple(c) for d in np.ndindex(2,2,2) for c in np.unique((i0+d)//128,axis=0)}; t=time.time(); print('inner chunks',len(need),'2D maps',len(out),flush=True)
with ThreadPoolExecutor(12) as ex:
    IDX.update(ex.map(index,sorted({(a//2,b//8,c//8) for a,b,c in need}))); C={}
    for i,(c,a) in enumerate(ex.map(inner,sorted(need)),1):
        C[c]=a
        if i%50==0: print(i,round(time.time()-t),'s',flush=True)
v=np.zeros(len(Q))
for d in np.ndindex(2,2,2):
    q=i0+d; w=np.prod(np.where(np.array(d)==1,f,1-f),1); k=q//128
    for c in need:
        m=(k==c).all(1)
        if m.any() and C[c] is not None: r=q[m]%128; v[m]+=w[m]*C[c][r[:,0],r[:,1],r[:,2]]
o=0
for (k,seg,n) in K: out[f'{k}|{seg}|3D yupeng']=v[o:o+9*n].reshape(9,n).astype(np.float32); o+=9*n
np.savez_compressed(W+'runs/phase5_clean_eval/context_preds.npz',**out); print('saved',len(out),round(time.time()-t),'s')
