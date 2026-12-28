"""A3 scoring with the same functions as clean_eval_v1. usage: select_and_score.py select NAME | final"""
import json,os,sys
from pathlib import Path
import numpy as np
W=Path(os.environ.get('RECTOKNIFE_WORK',os.path.expanduser('~/vesuvius-work'))); sys.path.insert(0,str(W/'submission_package/src/clean_eval')); import clean_eval as C
A=W/'runs/phase5_a3_hardneg'; BASE={'dino9um':'v4_dino9um_160','wsm3':'v4_wsm3_160'}
def band(f,segs,root):
    z=np.load(f); assert z['done']==z['shard'] and (z['den']>0).all(),f
    P={k:np.load(root/f'points_{C.SEG[k]}.npz') for k in segs}; a=(z['num']/z['den'])[1].astype(np.float32)   # 1 = LN-STAD
    order=sorted(segs,key=lambda k:C.SEG[k]); parts=np.split(a,np.cumsum(z['sizes'])[:-1],axis=1)
    for k,p in zip(order,parts): assert p.shape[1]==len(P[k]['ink'])
    return dict(zip(order,parts)),P
if sys.argv[1]=='select':
    n=sys.argv[2]; y=np.load(C.OLD/f"points_{C.SEG['w00']}.npz")['ink'].astype(bool)
    r={'v4 (step 0)':C.auc(y,C.scores(np.load(C.OLD/'band_preds'/f'{BASE.get(n,'v4_dino9um_160')}.npz')[f"stad_{C.SEG['w00']}"])['band_max'])}
    for s in (200,400): r[s]=C.auc(y,C.scores(band(A/n/f'w00_step{s:04d}.npz',['w00'],C.OLD)[0]['w00'])['band_max'])
    b=max((200,400),key=lambda s:r[s]); json.dump({'w00_roc_band_max':{str(k):round(v,4) for k,v in r.items()},'chosen':b},open(A/n/'selection.json','w')); print(f'{b:04d}'); print(n,r,file=sys.stderr)
else:
    out={}
    for n,m in BASE.items():
        if not (A/n/'testA.npz').exists(): continue
        new,P=band(A/n/'testA.npz',['s2','s3'],C.NEW); old=np.load(W/f'runs/phase5_clean_eval/bands_offtile/{m}.npz'); o=np.split((old['num']/old['den'])[1].astype(np.float32),np.cumsum(old['sizes'])[:-1],axis=1)
        o=dict(zip(sorted(C.SEG,key=lambda k:C.SEG[k]),o)); rng=np.random.default_rng(0); res={}; bs={}
        D={k:(P[k]['ink'].astype(bool),C.clusters(P[k]['grid_yx'])) for k in ('s2','s3')}; R={k:rng.multinomial(D[k][1].max()+1,np.full(D[k][1].max()+1,1/(D[k][1].max()+1)),size=4000).astype(float) for k in D}
        for t,b in (('v4',o),('v4.1',new)):
            res[t]={}
            for mt in ('band_max','mean3','at_point'):
                v=[C.auc(D[k][0],C.scores(b[k])[mt]) for k in D]; q=[]
                for k in D:
                    U,p,nn=C.ustat(D[k][0],C.scores(b[k])[mt],D[k][1]); q.append(np.einsum('bi,ij,bj->b',R[k],U,R[k])/np.maximum((R[k]@p)*(R[k]@nn),1))
                bs[t,mt]=np.mean(q,0); res[t][mt]={'macro':round(float(np.mean(v)),4),'s2':round(v[0],4),'s3':round(v[1],4),'ci95':[round(float(x),4) for x in np.percentile(bs[t,mt],[2.5,97.5])]}
            res[t]['pr_band_max']=round(float(np.mean([C.ap(D[k][0],C.scores(b[k])['band_max']) for k in D])),4)
        res['diff']={mt:{'mean':round(float((d:=bs['v4.1',mt]-bs['v4',mt]).mean()),4),'ci95':[round(float(x),4) for x in np.percentile(d,[2.5,97.5])],'ci97.5':[round(float(x),4) for x in np.percentile(d,[1.25,98.75])]} for mt in ('band_max','mean3','at_point')}
        res['selection']=json.load(open(A/n/'selection.json')); res['passes_TEST_A']=res['diff']['band_max']['ci97.5'][0]>0; out[n]=res; print(n,json.dumps(res,indent=1))
    json.dump(out,open(A/'results.json','w'),indent=1)
