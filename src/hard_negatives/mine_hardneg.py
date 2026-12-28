"""Find blank recto voxels where a released checkpoint predicts ink, on the TRAINING blocks only.
usage: mine_hardneg.py --ckpt X.pt --gpu 0 --out dir [--limit N]"""
import argparse,json,os,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
W=Path(os.environ.get("RECTOKNIFE_WORK",os.path.expanduser("~/vesuvius-work"))); sys.path.insert(0,str(W/'submission_package/src'))
import eval_pr2877_and_postproc as E
from infer_3d import normalize_ct_crop
from reserved_regions import verify_manifest_zero_leakage
ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',required=True); ap.add_argument('--gpu',type=int,default=0); ap.add_argument('--out',required=True); ap.add_argument('--limit',type=int,default=0)
a=ap.parse_args(); dev=f'cuda:{a.gpu}'; torch.set_num_threads(4); out=Path(a.out).expanduser(); out.mkdir(parents=True,exist_ok=True)
R=W/'data/blocks_train_25scrolls'; verify_manifest_zero_leakage(R/'training_manifest.jsonl',safety_margin=64)
rec=[json.loads(l) for l in open(R/'training_manifest.jsonl') if l.strip()]
if a.limit: rec=rec[::max(1,len(rec)//a.limit)][:a.limit]
model,cs,cn=E.load_rectoknife_model(a.ckpt,dev); model.eval(); st=256-cs
def prep(r):
    ct=np.load(R/r['block_id']/'ct.npy'); t=np.load(R/r['block_id']/'targets_mmap.npy',mmap_mode='r'); t=np.array(t[:2])
    cr=[(z,y,x,torch.from_numpy(normalize_ct_crop(ct[z:z+cs,y:y+cs,x:x+cs],scheme=cn).copy())) for z in (0,st) for y in (0,st) for x in (0,st)]
    return r,t,cr
stats=[];t0=time.time(); rng=np.random.default_rng(0)
with ThreadPoolExecutor(4) as ex,torch.no_grad():
    from collections import deque
    it=iter(rec); dq=deque(ex.submit(prep,r) for _,r in zip(range(5),it))
    while dq:
        r,t,cr=dq.popleft().result(); nx=next(it,None)
        if nx is not None: dq.append(ex.submit(prep,nx))
        P=torch.zeros((256,)*3,device=dev); N=torch.zeros((256,)*3,device=dev)
        for z,y,x,c in cr:
            with torch.amp.autocast('cuda',dtype=torch.bfloat16): p=torch.sigmoid(model(c[None,None].to(dev,torch.float32))['ink'].float())[0,0]
            P[z:z+cs,y:y+cs,x:x+cs]+=p; N[z:z+cs,y:y+cs,x:x+cs]+=1
        P/=N; ink=torch.from_numpy(t[0]).to(dev).float()/255; m=torch.from_numpy(t[1]).to(dev)>0
        near=(ink*m>=.33).float()[None,None]
        for k,pd in (((17,1,1),(8,0,0)),((1,17,1),(0,8,0)),((1,1,17),(0,0,8))): near=F.max_pool3d(near,k,1,pd)
        blank=m&(ink<.08)&(near[0,0]<.5); hot=m&(ink>=.33); idx=torch.nonzero(blank&(P>=.25)); w=P[idx[:,0],idx[:,1],idx[:,2]].cpu().numpy().astype(float); idx=idx.cpu().numpy()
        nh=len(idx)
        if nh>4096: idx=idx[rng.choice(nh,4096,replace=False,p=w/w.sum())]
        q=lambda s:float(P[s].mean()) if s.any() else None
        stats.append(dict(block_id=r['block_id'],scroll=r['scroll'],kind=r['kind'],blank=int(blank.sum()),hard=nh,over_half=int((blank&(P>=.5)).sum()),ink=int(hot.sum()),p_blank=q(blank),p_ink=q(hot)))
        np.save(out/f"{r['block_id']}.npy",idx.astype(np.int16))
print(f'{len(stats)} blocks in {time.time()-t0:.0f}s peakGB={torch.cuda.max_memory_allocated(a.gpu)/2**30:.1f}',flush=True)
json.dump(stats,open(out/'stats.json','w')); s={}
for x in stats: s.setdefault(x['kind'],[]).append(x)
for k,v in s.items():
    B=sum(x['blank'] for x in v); print(k,'blocks',len(v),'blank',B,'hard>=.25 %.3f over.5 %.3f'%(sum(x['hard'] for x in v)/B,sum(x['over_half'] for x in v)/B),'blocks with hard',sum(x['hard']>0 for x in v),'p_blank %.3f p_ink %.3f'%tuple(np.mean([x[c] for x in v if x[c] is not None]) for c in ('p_blank','p_ink')))
