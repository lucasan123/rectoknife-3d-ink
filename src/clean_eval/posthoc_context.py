"""Post-hoc (not in the protocol): paired cluster bootstrap of our clean ensemble / single model against published predictions on TEST-A."""
import json,numpy as np; from clean_eval import *
J=W/'submission_package/benchmarks/clean_eval_v1.json'; R=json.loads(J.read_text()); D=load('off'); z=np.load(W/'runs/phase5_clean_eval/context_preds.npz'); segs=['s2','s3']; rng=np.random.default_rng(1)
dr={k:rng.multinomial(D[k]['cl'].max()+1,np.full(D[k]['cl'].max()+1,1/(D[k]['cl'].max()+1)),size=2000).astype(float) for k in segs}
def bt(f):
    o=[];pt=[]
    for k in segs:
        s=f(k); U,p,q=ustat(D[k]['y'],s,D[k]['cl']); r=dr[k]; o.append(np.einsum('bi,ij,bj->b',r,U,r)/np.maximum((r@p)*(r@q),1)); pt.append(auc(D[k]['y'],s))
    return np.mean(o,0),np.mean(pt)
w=R['selection']['weights_band_max']; out={}
for c in ('band_max','mean3','at_point'):
    a,pa=bt(lambda k:scores(blend(D[k],w))[c])
    for n in ('2D ink9um','2D reader-v4','2D argus-v3','3D yupeng'):
        def g(k):
            v=z[f'off|{SEG[k]}|{n}']; return v if v.ndim==1 else scores(np.pad(v,((1,1),(0,0))))[c]
        b,pb=bt(g); d=a-b; out[f'ours {c} - {n}']={'ours':round(pa,4),'other':round(pb,4),'diff':round(pa-pb,4),'ci95':[round(float(x),4) for x in np.percentile(d,[2.5,97.5])]}
R['posthoc_TEST-A_vs_published']=out; J.write_text(json.dumps(R,indent=1)); [print(k,v) for k,v in out.items()]
print({k:int(D[k]['cl'].max()+1) for k in segs}); print({n:R['TEST-A_offtile_s2_s3']['models'][n]['macro']['roc_at_point'] for n in R['TEST-A_offtile_s2_s3']['models']})
