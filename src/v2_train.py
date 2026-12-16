import argparse,time,csv,math
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from src.v2_models import make,Discriminator,predict
from src.v2_data import Patches
from src.v2_common import config,device,seed_all,save_atomic,peak,Monitor,sync

def grad_loss(a,b):
    return (a[:,:,:,1:]-a[:,:,:,:-1]-b[:,:,:,1:]+b[:,:,:,:-1]).abs().mean()+(a[:,:,1:,:]-a[:,:,:-1,:]-b[:,:,1:,:]+b[:,:,:-1,:]).abs().mean()

def train(name,c,cache,run,d=None,epochs=None):
    seed_all(c['seed']); d=device(c) if d is None else d; amp=d.type=='cuda'; run=Path(run); run.mkdir(parents=True,exist_ok=True)
    trainset=Patches(cache,'train',c,True); validset=Patches(cache,'valid',c,False)
    # Recreate workers each epoch so deterministic epoch-dependent patch sampling is visible.
    def loader(ds,shuffle,ep=0):
        return DataLoader(ds,batch_size=c['batch_size'],shuffle=shuffle,num_workers=c['workers'],pin_memory=amp,generator=torch.Generator().manual_seed(c['seed']+ep))
    m=make(name,c).to(d); opt=torch.optim.Adam(m.parameters(),lr=c['learning_rate'])
    n=epochs or c['epochs'][name]; sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=n,eta_min=c['learning_rate']*.1)
    scaler=torch.amp.GradScaler('cuda',enabled=amp); bce=nn.BCEWithLogitsLoss(); l1=nn.L1Loss()
    disc=Discriminator().to(d) if name=='gan' else None
    od=torch.optim.Adam(disc.parameters(),lr=c['learning_rate']) if disc is not None else None
    ds_scaler=torch.amp.GradScaler('cuda',enabled=amp)
    start_ep=0; best=-math.inf; bad=0; history=[]; bestpath=run/f'{name}_best.pt'; last=run/f'{name}_last.pt'
    if last.exists():
        ck=torch.load(last,map_location=d,weights_only=True)
        if ck['config']!=c or ck['planned_epochs']!=n: raise RuntimeError('Checkpoint incompatible avec cette configuration; utiliser un nouveau dossier de run.')
        m.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); scaler.load_state_dict(ck['scaler']); history=ck['history']; start_ep=ck['epoch']; best=ck['best']; bad=ck['bad']
        if disc is not None: disc.load_state_dict(ck['disc']); od.load_state_dict(ck['od']); ds_scaler.load_state_dict(ck['ds_scaler'])
        print('Reprise',name,'après époque',start_ep,flush=True)
    def write_history():
        if history:
            with (run/f'training_{name}.csv').open('w',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=list(history[0])); wr.writeheader(); wr.writerows(history)
    write_history()
    if start_ep>=n or (start_ep>=c['min_epochs'][name] and bad>=c['patience']): print(name,'déjà terminé',flush=True); return
    for ep in range(start_ep,n):
        seed_all(c['seed']+ep); trainset.epoch=ep; m.train(); total=0.; start=time.perf_counter(); adv=disc is not None and ep>=c['gan_warmup']; lr_used=opt.param_groups[0]['lr']
        if amp: torch.cuda.reset_peak_memory_stats(d)
        with Monitor(d) as mon:
            for step,(lr,hr) in enumerate(loader(trainset,True,ep),1):
                lr,hr=lr.to(d,non_blocking=True),hr.to(d,non_blocking=True); opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=d.type,enabled=amp,dtype=torch.float16 if amp else torch.bfloat16):
                    if name=='diffusion': loss=m.loss(lr,hr)
                    else:
                        sr=m(lr); loss=l1(sr.float(),hr)+.05*grad_loss(sr.float(),hr)
                if adv:
                    disc.requires_grad_(True); od.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=d.type,enabled=amp,dtype=torch.float16 if amp else torch.bfloat16):
                        real=disc(hr); fake=disc(sr.detach().clamp(0,1)); dl=(bce(real,torch.ones_like(real))+bce(fake,torch.zeros_like(fake)))/2
                    ds_scaler.scale(dl).backward(); ds_scaler.step(od); ds_scaler.update(); disc.requires_grad_(False)
                    with torch.autocast(device_type=d.type,enabled=amp,dtype=torch.float16 if amp else torch.bfloat16):
                        logits=disc(sr.clamp(0,1)); loss=loss+.003*bce(logits,torch.ones_like(logits))
                if not torch.isfinite(loss): raise RuntimeError(f'Loss non finie {name} epoch {ep+1}')
                scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); scaler.step(opt); scaler.update()
                total+=loss.detach().float().item()*len(hr)
                if step%100==0: print(f'{name} epoch {ep+1}/{n} batch {step}/{math.ceil(len(trainset)/c["batch_size"])}',flush=True)
            m.eval(); scores=[]
            with torch.inference_mode():
                for lr,hr in loader(validset,False):
                    lr,hr=lr.to(d),hr.to(d); sr=predict(name,m,lr,c); mse=(sr-hr).square().mean((1,2,3)); scores+=(-10*torch.log10(mse.clamp_min(1e-12))).tolist()
            sync(d); reserved=peak(d)
        val=sum(scores)/len(scores); row=dict(epoch=ep+1,train_loss=total/len(trainset),val_psnr_rgb=val,seconds=time.perf_counter()-start,peak_reserved_gb=reserved,driver_sampled_gb=mon.max_gb,learning_rate=lr_used,adversarial=int(adv))
        history.append(row); print(name,row,flush=True)
        if reserved>c['vram_budget_gb'] or mon.max_gb>c['vram_budget_gb']: raise RuntimeError('Budget VRAM dépassé')
        # After GAN warmup, compare only actual adversarial checkpoints.
        eligible=name!='gan' or adv
        if eligible and val>best:
            best=val; bad=0; save_atomic(m.state_dict(),bestpath)
        elif eligible: bad+=1
        sched.step()
        ck=dict(config=c,planned_epochs=n,epoch=ep+1,model=m.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),scaler=scaler.state_dict(),history=history,best=best,bad=bad)
        if disc is not None: ck.update(disc=disc.state_dict(),od=od.state_dict(),ds_scaler=ds_scaler.state_dict())
        save_atomic(ck,last); write_history()
        if ep+1>=c['min_epochs'][name] and bad>=c['patience']: print('Early stopping',name,flush=True); break
    if not bestpath.exists(): raise RuntimeError('Aucun checkpoint admissible')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('name',choices=['cnn','gan','diffusion']); p.add_argument('--cache',default='data/cache_v2'); p.add_argument('--run',required=True); a=p.parse_args(); train(a.name,config(),a.cache,a.run)
