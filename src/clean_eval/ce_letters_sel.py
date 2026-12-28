"""TEST-C: keep complete letters far (>= 96 vx) from the selection points and from the 6 PHerc0841 blocks; thin nodes 1 of 4."""
import glob,json,os,numpy as np
from scipy.spatial import cKDTree
R=os.environ.get("RECTOKNIFE_WORK",os.path.expanduser("~/vesuvius-work"))+'/data/'; d=np.load(R+'bench_clean_eval_v1/letters_raw.npz'); X=d['xyz9'];b=d['box'];g=d['grid_yx']
q=lambda T,p,ub:np.isfinite(T.query(p,distance_upper_bound=ub,workers=6)[0])
sel=cKDTree(np.load(R+'bench_pr2877_pherc0841/points_20260220213127-w00.npz')['xyz9']); S=[]
for f in glob.glob(R+'blocks_val/PHerc0841*/val_sheet.npz'):
    v=np.load(f); m=json.load(open(os.path.dirname(f)+'/meta.json')); o=np.array([m['z0'],m['y0'],m['x0']]); s=v['sheet_zyx'][v['sheet_valid'].astype(bool)]; S.append(s[((s>=o)&(s<o+256)).all(1)][::5,::-1])
val=cKDTree(np.concatenate(S)); gold=cKDTree(np.concatenate([np.load(f)['xyz9'] for f in glob.glob(R+'bench_*/points_2026*.npz')]))
t=(g%2==0).all(1); Xt=X[t]; bt=b[t]; near=q(sel,Xt,96)|q(val,Xt,96); same=q(gold,Xt,8)
ids=np.unique(bt); bad={i for i in ids if near[bt==i].any()}; ov={i for i in ids if same[bt==i].any()}
keep=~np.isin(bt,list(bad)); print('letters',len(ids),'excluded near selection/blocks',len(bad),'kept',len(ids)-len(bad),'of which touching official labels',len(ov-bad),'nodes',keep.sum(),'ink',d['ink'][t][keep].mean())
n=np.linalg.norm(d['normal9'][t][keep],axis=1); assert abs(n-1).max()<1e-3
np.savez_compressed(R+'bench_clean_eval_v1/letters_testC.npz',xyz9=Xt[keep],normal9=d['normal9'][t][keep],ink=d['ink'][t][keep],grid_yx=g[t][keep],box=bt[keep],touches_official=np.isin(bt[keep],list(ov)))
p=Xt[keep][:,::-1]
for cs in (128,160,192):
    st=cs//2; lo=np.ceil((p-(cs-1))/st).astype(int); hi=np.floor(p/st).astype(int); c=set()
    for i in range(8):
        k=lo+np.array([i>>2&1,i>>1&1,i&1]); m=(k<=hi).all(1); c.update(map(tuple,np.unique(k[m],axis=0)))
    print(cs,'crops',len(c))
