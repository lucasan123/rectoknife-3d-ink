"""Short fine-tune of a released v4 checkpoint with mined hard negatives (blank recto where v4 predicts ink). See benchmarks/v5_a3_hardneg_protocol.md.
usage: train_v41_hardneg.py --init v4.pt --hard dir --gpu 0 --out dir [--steps 400] [--control]"""
import argparse,copy,json,math,os,random,sys,time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
W=Path(os.environ.get("RECTOKNIFE_WORK",os.path.expanduser("~/vesuvius-work"))); sys.path.insert(0,str(W/'submission_package/src'))
from torch.utils.data import DataLoader
from dinovol_unet_v3 import DinoVolUNet3Dv3
from losses import Ink3DMultiTaskLoss
from train_3d_ink_v3 import MultiScroll3DDatasetV3,apply_gpu_batch_augs,update_ema_cpu
ap=argparse.ArgumentParser(); ap.add_argument('--init',required=True); ap.add_argument('--hard',required=True); ap.add_argument('--gpu',type=int,default=0); ap.add_argument('--out',required=True)
ap.add_argument('--steps',type=int,default=400); ap.add_argument('--accum',type=int,default=4); ap.add_argument('--lr',type=float,default=1e-4); ap.add_argument('--backbone-lr',type=float,default=5e-6)
ap.add_argument('--hard-weight',type=float,default=1.0); ap.add_argument('--save-every',type=int,default=200); ap.add_argument('--seed',type=int,default=1201); ap.add_argument('--workers',type=int,default=2)
ap.add_argument('--control',action='store_true',help='same fine-tune without hard-negative sampling and without the extra loss'); ap.add_argument('--max-seconds',type=float,default=0)
a=ap.parse_args(); out=Path(a.out).expanduser(); out.mkdir(parents=True,exist_ok=True); json.dump(vars(a),open(out/'train_args.json','w'),indent=1)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev=f'cuda:{a.gpu}'; torch.cuda.set_device(a.gpu); torch.backends.cudnn.benchmark=False  # tuning blocks the first step for 40 s
ck=torch.load(a.init,map_location='cpu',weights_only=False); var,cn,cs=ck['backbone_variant'],ck['ct_norm'],int(ck['crop_size'])
model=DinoVolUNet3Dv3(backbone_variant=var,dinovol_repo_dir=str(W/'code/villa-main/dinovol'),grad_checkpointing=True,deep_supervision=True)
miss=model.load_state_dict(ck['ema_state_dict'],strict=True); ema=copy.deepcopy(model).cpu().eval()
for p in ema.parameters(): p.requires_grad=False
model.set_backbone_trainable(True); model=model.to(dev)
ds=MultiScroll3DDatasetV3(W/'data/blocks_train_25scrolls',crop_size=cs,epoch_samples=a.steps*a.accum+64,ink_anchor_prob=.40 if not a.control else .50,blank_anchor_prob=.40 if not a.control else .30,ct_norm=cn,seed=a.seed)
if not a.control:
    ds.blank_anchors=[np.load(Path(a.hard).expanduser()/f"{r['block_id']}.npy") for r in ds.records]
    print('hard anchors',sum(map(len,ds.blank_anchors)),'in',sum(len(x)>0 for x in ds.blank_anchors),'blocks of',len(ds.records),flush=True)
dl=iter(DataLoader(ds,batch_size=1,num_workers=a.workers,pin_memory=True,prefetch_factor=2))
L=Ink3DMultiTaskLoss(pos_weight=2.5,tversky_alpha=.55,tversky_beta=.45,off_recto_weight=2.5 if var=='dinovol_9um' else 2.4,surface_weight=.55)
opt=torch.optim.AdamW([{'params':list(model.decoder_parameters()),'lr':a.lr},{'params':[p for p in model.backbone_parameters() if p.requires_grad],'lr':a.backbone_lr}],weight_decay=1e-4)
sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:max(.05,(s+1)/40) if s<40 else .05+.95*.5*(1+math.cos(math.pi*min(1,(s-40)/max(1,a.steps-40)))))
def hard_loss(logit,b):
    ink,m=b['ink_target'],b['ink_mask']>0; near=(ink*m>=.33).float()
    for k,pd in (((17,1,1),(8,0,0)),((1,17,1),(0,8,0)),((1,1,17),(0,0,8))): near=F.max_pool3d(near,k,1,pd)
    s=m&(ink<.08)&(near<.5); lg=logit.float()[s]
    if lg.numel()<64: return logit.new_zeros(()),0.
    w=torch.sigmoid(lg.detach())**2; return (w*F.softplus(lg)).sum()/w.sum().clamp_min(1.),float(torch.sigmoid(lg.detach()).mean())
def save(step):
    torch.save({'arch':'dinovol_v3','backbone_variant':var,'ct_norm':cn,'step':step,'crop_size':cs,'init':Path(a.init).name,'control':a.control,'ema_state_dict':ema.state_dict()},out/f'step{step:04d}_ema.pt')
t0=time.time(); hist=[]; acc={}
for step in range(1,a.steps+1):
    model.train(); opt.zero_grad(set_to_none=True)
    for _ in range(a.accum):
        b=apply_gpu_batch_augs({k:v.to(dev,non_blocking=True) for k,v in next(dl).items()})
        with torch.amp.autocast('cuda',dtype=torch.bfloat16): o=model(b['ct']); loss,m=L(o,b)
        h,pb=hard_loss(o['ink'],b)
        if not a.control: loss=loss+a.hard_weight*h
        if not torch.isfinite(loss): raise SystemExit(f'non-finite loss at step {step}')
        (loss/a.accum).backward()
        for k,v in {**m,'hard':float(h.detach()),'p_blank':pb}.items(): acc[k]=acc.get(k,0)+v
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); sched.step(); update_ema_cpu(ema,model,min(.99,1-1/(step+10)))
    if step in (1,5) or step%20==0:
        n=a.accum*(step-(hist[-1]['step'] if hist else 0)); r={'step':step,'min':round((time.time()-t0)/60,2),**{k:round(v/n,4) for k,v in acc.items()}}; hist.append(r); acc={}
        json.dump(hist,open(out/'history.json','w')); print(r,'peakGB %.1f'%(torch.cuda.max_memory_allocated()/2**30),flush=True)
    if step%a.save_every==0: save(step)
    if a.max_seconds and time.time()-t0>a.max_seconds: print('timed stop at',step,'%.2f s/step'%((time.time()-t0)/step)); break
