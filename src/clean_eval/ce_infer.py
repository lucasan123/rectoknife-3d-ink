"""Sliding-window inference sampled only at given surface points (same crops, grid, blending and LN-STAD as
src/eval_pr2877_and_postproc.py; the sampling runs on the GPU and crops are prefetched, so it is faster).
usage: ce_infer.py --points a.npz b.npz --ckpt X.pt --gpu 0 --shard 0/2 --out out.npz [--max-seconds 50]"""
import argparse,json,os,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/src')
import eval_pr2877_and_postproc as E
from infer_3d import make_gaussian_weight_3d,normalize_ct_crop
ap=argparse.ArgumentParser()
ap.add_argument('--points',nargs='+',required=True); ap.add_argument('--ckpt',required=True); ap.add_argument('--gpu',type=int,default=0)
ap.add_argument('--shard',default='0/1'); ap.add_argument('--out',required=True); ap.add_argument('--max-seconds',type=float,default=0)
ap.add_argument('--chunks',default='',help='folder with cached chunks; default: stream the CT from S3, RAM only')
a=ap.parse_args(); dev=f'cuda:{a.gpu}'; torch.set_num_threads(4)
if a.chunks:
    B=Path(os.path.expanduser(a.chunks)); vol=E.SparseChunkVolume(B/'ct_chunks',json.loads((B/'sparse_chunks_meta.json').read_text())); vol._max_cache=700
else:
    sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/tools'); from make_ink_volume import CT,check_space
    class RamCT(CT):
        def read_crop(s,z,y,x,c): return s.slab(z,z+c,y,y+c,x,x+c)
    vol=RamCT('https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr',cache=os.environ.get("RECTOKNIFE_WORK",os.path.expanduser("~/vesuvius-work"))+'/data/ct_cache_PHerc0841',max_chunks=600)
OFF=np.array(E.ALL_OFFSETS); P=[];sizes=[]
for f in a.points:
    d=np.load(os.path.expanduser(f)); x=d['xyz9'].astype(np.float64); n=d['normal9'].astype(np.float64); sizes.append(len(x))
    P.append((x[None]+OFF[:,None,None]*n[None])[...,::-1].astype(np.float32))
P=np.concatenate(P,1); O,N=P.shape[:2]; Q=P.reshape(-1,3)
model,cs,cn=E.load_rectoknife_model(a.ckpt,dev); st=max(32,cs//2)
# crops: map every sample to the stride-aligned crops that contain it
lo=np.ceil((Q-(cs-1))/st).astype(np.int64); hi=np.floor(Q/st).astype(np.int64)
ks=[];ids=[]
for i in range(3):
    for j in range(3):
        for k in range(3):
            q=lo+np.array([i,j,k]); m=(q<=hi).all(1)&(q>=0).all(1); ks.append(q[m]); ids.append(np.flatnonzero(m))
ks=np.concatenate(ks); ids=np.concatenate(ids); code=(ks[:,0]<<40)|(ks[:,1]<<20)|ks[:,2]
o=np.argsort(code,kind='stable'); code=code[o]; ids=ids[o]; u,s=np.unique(code,return_index=True); e=np.r_[s[1:],len(code)]
i,n=map(int,a.shard.split('/')); sel=np.arange(len(u))[i::n]
g=torch.from_numpy(make_gaussian_weight_3d((cs,)*3)).to(dev)
num=torch.zeros((2,O*N),dtype=torch.float64,device=dev); den=torch.zeros(O*N,dtype=torch.float64,device=dev)
def org(c): return (int(c>>40)*st,int((c>>20)&0xFFFFF)*st,int(c&0xFFFFF)*st)
def prep(c):
    z=org(u[c]); cr=vol.read_crop(*z,cs); return c,z,(None if np.count_nonzero(cr)<256 else torch.from_numpy(normalize_ct_crop(cr,scheme=cn)))
print(f'crops total={len(u)} shard={len(sel)} points={N} load done',flush=True)
t0=time.time(); done=0
with ThreadPoolExecutor(6) as ex, torch.no_grad():
    futs=[];it=iter(sel)
    from collections import deque
    dq=deque(ex.submit(prep,c) for _,c in zip(range(24),it))
    while dq:
        c,z,x=dq.popleft().result(); nx=next(it,None)
        if nx is not None: dq.append(ex.submit(prep,nx))
        idx=torch.from_numpy(ids[s[c]:e[c]]).to(dev); q=torch.from_numpy(Q[ids[s[c]:e[c]]]-np.array(z,np.float32)).to(dev)
        grid=(q.flip(1)/(cs-1)*2-1)[None,None,None]
        samp=lambda v:F.grid_sample(v[None,None],grid,mode='bilinear',padding_mode='border',align_corners=True)[0,0,0,0].double()
        w=samp(g); den.index_add_(0,idx,w)
        if x is not None:
            with torch.amp.autocast('cuda',dtype=torch.bfloat16):
                out=model(x[None,None].to(dev)); p=torch.sigmoid(out['ink'].float())[0,0]; ps=E.ln_stad_crop_gpu(p,out['normal'].float()[0],steps=4)
            num[0].index_add_(0,idx,samp(p.float())*w); num[1].index_add_(0,idx,samp(ps.float())*w)
        done+=1
        if done%100==0 and not a.chunks: check_space(a.out,50)
        if done%100==0: print(f'{done}/{len(sel)} {(time.time()-t0)/done:.3f}s/crop',flush=True)
        if a.max_seconds and time.time()-t0>a.max_seconds: print('timed stop'); break
print(f'done {done}/{len(sel)} in {time.time()-t0:.0f}s peakGB={torch.cuda.max_memory_allocated(a.gpu)/2**30:.1f}',flush=True)
np.savez(a.out,num=num.cpu().numpy().reshape(2,O,N),den=den.cpu().numpy().reshape(O,N),sizes=np.array(sizes),done=done,shard=len(sel))
