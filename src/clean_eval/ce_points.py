"""Build the never-scored official-label points (outside PR #2877 default tiles) on PHerc0841."""
import os,sys,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/src')
from prepare_pr2877_pherc0841 import OUT_DIR,SEGMENTS,DEFAULT_TILES,TILE,read_tifxyz,bilinear,mesh_normals
from pathlib import Path
DST=Path(os.environ.get("RECTOKNIFE_WORK",os.path.expanduser("~/vesuvius-work"))+'/data/bench_clean_eval_v1')
def f(seg):
    xyz24,s24=read_tifxyz(OUT_DIR/'meshes'/seg/'mesh_2.403um.tifxyz'); xyz9,_=read_tifxyz(OUT_DIR/'meshes'/seg/'mesh_9.366um.tifxyz')
    ld=np.load(OUT_DIR/'labels'/f'{seg}.npz'); L={k:ld[k] for k in ('inklabels','supervision','validation')}
    Hc,Wc=L['inklabels'].shape; H,W=xyz24.shape[:2]; H9,W9=xyz9.shape[:2]
    iy,ix=np.meshgrid(np.arange(H),np.arange(W),indexing='ij')
    cy=np.clip(np.rint(iy/s24).astype(np.int64),0,Hc-1); cx=np.clip(np.rint(ix/s24).astype(np.int64),0,Wc-1)
    on=bilinear(xyz9,(iy+.5)*(H9/H)-.5,(ix+.5)*(W9/W)-.5)
    d=np.isfinite(xyz24).all(-1)&np.isfinite(on).all(-1)
    strict=L['supervision'][cy,cx]&L['validation'][cy,cx]&d; ink=L['inklabels'][cy,cx]; n9=mesh_normals(on)
    t=np.zeros((H,W),bool)
    for ty,tx in DEFAULT_TILES[seg]: t[ty:ty+TILE,tx:tx+TILE]=True
    ok=strict&np.isfinite(n9).all(-1)
    ref=np.load(OUT_DIR/f'points_{seg}.npz'); a=np.argwhere(ok&t)
    assert np.array_equal(a,ref['grid_yx']) and np.allclose(on[ok&t],ref['xyz9'],atol=1e-3) and np.array_equal(ink[ok&t].astype(np.uint8),ref['ink']),seg
    p=ok&~t
    np.savez_compressed(DST/f'points_{seg}.npz',xyz9=on[p].astype(np.float32),normal9=n9[p].astype(np.float32),ink=ink[p].astype(np.uint8),grid_yx=np.argwhere(p).astype(np.int32),grid_shape=np.array([H,W],np.int32))
    return seg,int(p.sum()),float(ink[p].mean())
if __name__=='__main__':
    DST.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(f,SEGMENTS): print('default tiles reproduced exactly;',*r,flush=True)
