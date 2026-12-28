"""A3 final comparison: TEST-A for every run against v4 and against its control, TEST-C for v4.1. No GPU."""
import json,os,sys
from pathlib import Path
import numpy as np
W=Path(os.environ.get('RECTOKNIFE_WORK',os.path.expanduser('~/vesuvius-work'))); sys.path.insert(0,str(W/'submission_package/src/clean_eval')); import clean_eval as C
A=W/'runs/phase5_a3_hardneg'; RUN={'hard s1201':'dino9um','control s1201':'control_s1201','hard s1202':'hard_s1202','control s1202':'control_s1202'}
pts={k:np.load(C.NEW/f'points_{C.SEG[k]}.npz') for k in ('w00','s2','s3')}; order=sorted(('s2','s3'),key=lambda k:C.SEG[k])
def split(z,ks): return {k:v for k,v in zip(ks,np.split((z['num']/z['den'])[1].astype(np.float32),np.cumsum(z['sizes'])[:-1],axis=1))}
B={'v4':split(np.load(W/'runs/phase5_clean_eval/bands_offtile/v4_dino9um_160.npz'),sorted(C.SEG,key=lambda k:C.SEG[k]))}
for n,d in RUN.items():
    f=A/d/'testA.npz'
    if f.exists(): z=np.load(f); assert z['done']==z['shard']; B[n]=split(z,order)
rng=np.random.default_rng(0); D={k:(pts[k]['ink'].astype(bool),C.clusters(pts[k]['grid_yx'])) for k in ('s2','s3')}; R={k:rng.multinomial(D[k][1].max()+1,np.full(D[k][1].max()+1,1/(D[k][1].max()+1)),size=4000).astype(float) for k in D}
bs,res={},{'TEST-A':{},'TEST-A_diff':{}}
for n,b in B.items():
    q=[];v=[]
    for k in D:
        assert b[k].shape[1]==len(D[k][0]); s=C.scores(b[k])['band_max']; v.append(C.auc(D[k][0],s)); U,p,nn=C.ustat(D[k][0],s,D[k][1]); q.append(np.einsum('bi,ij,bj->b',R[k],U,R[k])/np.maximum((R[k]@p)*(R[k]@nn),1))
    bs[n]=np.mean(q,0); sel=json.load(open(A/RUN[n]/'selection.json')) if n in RUN else None
    res['TEST-A'][n]={'roc_band_max':round(float(np.mean(v)),4),'s2':round(v[0],4),'s3':round(v[1],4),'ci95':[round(float(x),4) for x in np.percentile(bs[n],[2.5,97.5])],'selection':sel}
def df(a,b): d=bs[a]-bs[b]; return {'mean':round(float(d.mean()),4),'ci95':[round(float(x),4) for x in np.percentile(d,[2.5,97.5])]}
for n in B:
    if n!='v4': res['TEST-A_diff'][n+' - v4']=df(n,'v4')
for s in ('s1201','s1202'):
    if f'hard {s}' in B and f'control {s}' in B: res['TEST-A_diff'][f'hard - control {s}']=df(f'hard {s}',f'control {s}')
if (A/'dino9um/testC.npz').exists():
    d=np.load(C.NEW/'letters40.npz'); y,box=d['ink'].astype(bool),d['box']; per={}
    for n,f in (('v4',W/'runs/phase5_clean_eval/bands_letters/v4_dino9um_160.npz'),('v4.1',A/'dino9um/testC.npz')):
        z=np.load(f); assert z['done']==z['shard'] and (z['den']>0).all(); s=C.scores((z['num'][1]/z['den']).astype(np.float32))['band_max']
        ids=[b for b in np.unique(box) if 20<=y[box==b].sum()<=(box==b).sum()-20]; per[n]=np.array([C.auc(y[box==b],s[box==b]) for b in ids])
    dr=np.random.default_rng(0).integers(0,len(ids),(4000,len(ids))); ci=lambda a:[round(float(x),4) for x in np.percentile(a[dr].mean(1),[2.5,97.5])]
    res['TEST-C']={**{n:{'roc_per_letter':round(float(a.mean()),4),'ci95':ci(a)} for n,a in per.items()},'diff':{'mean':round(float((per['v4.1']-per['v4']).mean()),4),'ci95':ci(per['v4.1']-per['v4']),'letters_better':int((per['v4.1']>per['v4']).sum()),'letters':len(ids)}}
json.dump(res,open(A/'results_final.json','w'),indent=1)
for k,v in res.items():
    print('##',k)
    for a,b in v.items(): print('  ',a,json.dumps(b))
