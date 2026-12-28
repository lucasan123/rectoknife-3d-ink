"""Compact per-letter node table (xyz, normal, ink) from GreenTomato5/herculaneum-strips PHerc0841, complete letters only."""
import json,os,threading,time,numpy as np,tifffile
from concurrent.futures import ThreadPoolExecutor
d=os.environ.get("RECTOKNIFE_WORK",os.path.expanduser("~/vesuvius-work"))+'/data/ext_greentomato_0841/x/PHerc0841_z8500-15000/'; n='PHerc0841_z8500-15000'
t0=time.time()
class Win:
    'windowed reader for one-page tiled or stripped TIFF (decodes only the needed segments)'
    def __init__(s,f):
        s.t=tifffile.TiffFile(d+f); s.p=s.t.pages[0]; s.shape=s.p.shape[:2]; s.l=threading.Lock(); s.fh=open(d+f,'rb')
        s.th,s.tw=(s.p.tilelength,s.p.tilewidth) if s.p.is_tiled else (s.p.rowsperstrip,s.shape[1]); s.nc=-(-s.shape[1]//s.tw); s.chunks=(s.th,s.tw); s.c={}
    def seg(s,i):
        with s.l:
            if i in s.c: return s.c[i]
            s.fh.seek(s.p.dataoffsets[i]); b=s.fh.read(s.p.databytecounts[i])
        a=s.p.decode(b,i)[0] if b else None; a=None if a is None else np.asarray(a).reshape(-1,a.shape[-2] if a.shape[-1]==1 else a.shape[-1])
        with s.l:
            if len(s.c)>400: s.c.pop(next(iter(s.c)))
            s.c[i]=a
        return a
    def __getitem__(s,k):
        r0,r1,_=k[0].indices(s.shape[0]); c0,c1,_=k[1].indices(s.shape[1]); o=np.zeros((r1-r0,c1-c0),s.p.dtype)
        for a in range(r0//s.th,(r1-1)//s.th+1):
            for b in range(c0//s.tw,(c1-1)//s.tw+1):
                g=s.seg(a*s.nc+b)
                if g is None: continue
                y,x=a*s.th,b*s.tw; u0,u1,v0,v1=max(r0,y),min(r1,y+g.shape[0]),max(c0,x),min(c1,x+g.shape[1])
                o[u0-r0:u1-r0,v0-c0:v1-c0]=g[u0-y:u1-y,v0-x:v1-x]
        return o
op=Win
A=[op(c+'.tif') for c in 'xyz']; I=op(n+'_complete_inklabels.tif'); S=op(n+'_complete_supervision.tif'); print([ (a.shape,a.chunks) for a in A+[I]],flush=True)
B=[b for b in json.load(open(d+'boxes.json'))['boxes'] if b['cls']=='char']
def one(b):
    x0,y0,x1,y1=b['strip_box']; r0,r1,c0,c1=max(y0//4-2,0),y1//4+3,max(x0//4-2,0),x1//4+3
    p=np.stack([np.asarray(a[r0:r1,c0:c1]) for a in A],-1).astype(np.float64); p[(p<=0).any(-1)]=np.nan
    nn=np.cross(np.gradient(p,axis=1),np.gradient(p,axis=0)); nn/=np.linalg.norm(nn,axis=-1,keepdims=True)
    h,w=p.shape[:2]; m=lambda Z:np.asarray(Z[4*r0:4*(r0+h),4*c0:4*(c0+w)])[::4,::4]
    i,s=m(I)>0,m(S)>0; h2,w2=i.shape; p,nn=p[:h2,:w2],nn[:h2,:w2]; yy,xx=np.mgrid[r0:r0+h2,c0:c0+w2]
    k=s&np.isfinite(p).all(-1)&np.isfinite(nn).all(-1)&(yy*4>=y0)&(yy*4<y1)&(xx*4>=x0)&(xx*4<x1)
    return b,p[k],nn[k],i[k],np.stack([yy[k],xx[k]],-1)
with ThreadPoolExecutor(16) as ex: R=list(ex.map(one,B))
R=[r for r in R if len(r[1])>50]
np.savez_compressed(os.environ.get("RECTOKNIFE_WORK",os.path.expanduser("~/vesuvius-work"))+'/data/bench_clean_eval_v1/letters_raw.npz',xyz9=np.concatenate([r[1] for r in R]).astype(np.float32),normal9=np.concatenate([r[2] for r in R]).astype(np.float32),ink=np.concatenate([r[3] for r in R]).astype(np.uint8),grid_yx=np.concatenate([r[4] for r in R]).astype(np.int32),box=np.concatenate([np.full(len(r[1]),r[0]['id']) for r in R]))
print(len(R),'letters',sum(len(r[1]) for r in R),'nodes ink',np.concatenate([r[3] for r in R]).mean(),round(time.time()-t0,1),'s')
