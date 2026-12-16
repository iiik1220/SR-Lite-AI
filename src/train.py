import argparse,csv,time,math
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from src.common import config,seed_all,device_for,peak
from src.data import Patches
from src.models import model,Discriminator,predict

def train(name,c,root='data/raw',out='checkpoints',epochs=None):
    seed_all(c['seed']); d=device_for(c); out=Path(out); out.mkdir(exist_ok=True,parents=True)
    train=DataLoader(Patches(Path(root)/'train',c['patch'],c['patches_per_image']),batch_size=c['batch_size'],shuffle=True,num_workers=2, persistent_workers=True)
    valid=DataLoader(Patches(Path(root)/'valid',c['patch'],1,False),batch_size=c['batch_size'],num_workers=2, persistent_workers=True)
    m=model(name,c['diffusion_timesteps']).to(d); opt=torch.optim.Adam(m.parameters(),lr=c['learning_rate']); lossfn=nn.L1Loss(); bce=nn.BCEWithLogitsLoss()
    if name=='gan':
        disc=Discriminator().to(d); od=torch.optim.Adam(disc.parameters(),lr=c['learning_rate'])
    best=-float('inf'); Path('results').mkdir(exist_ok=True)
    with open(f'results/training_{name}.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['epoch','train_loss','val_psnr_rgb','seconds','peak_reserved_gb'])
        for ep in range(epochs or c['epochs'][name]):
            m.train(); start=time.perf_counter(); total=0
            if d.type=='cuda': torch.cuda.reset_peak_memory_stats(d)
            for lr,hr in train:
                lr,hr=lr.to(d),hr.to(d); opt.zero_grad(set_to_none=True)
                if name=='diffusion': loss=m.loss(lr,hr)
                else:
                    sr=m(lr); loss=lossfn(sr,hr)
                    if name=='gan' and ep>=2:
                        od.zero_grad(set_to_none=True); real=disc(hr); fake=disc(sr.detach().clamp(0,1)); dl=(bce(real,torch.ones_like(real))+bce(fake,torch.zeros_like(fake)))/2; dl.backward(); od.step()
                        disc.requires_grad_(False); logits=disc(sr.clamp(0,1)); loss=loss+.002*bce(logits,torch.ones_like(logits))
                loss.backward(); opt.step(); total+=loss.item()*len(hr)
                if name=='gan': disc.requires_grad_(True)
            m.eval(); scores=[]
            with torch.no_grad():
                for lr,hr in valid:
                    lr,hr=lr.to(d),hr.to(d); sr=predict(name,m,lr,c['sampling_steps'],c['seed']); mse=(sr-hr).square().mean((1,2,3)); scores+=(-10*torch.log10(mse.clamp_min(1e-12))).tolist()
            score=sum(scores)/len(scores); mem=peak(d); row=[ep+1,total/len(train.dataset),score,time.perf_counter()-start,mem]; w.writerow(row); f.flush(); print(name,row,flush=True)
            if mem is not None and mem>c['vram_budget_gb']: raise RuntimeError('VRAM budget exceeded')
            if score>best: best=score; torch.save(m.state_dict(),out/f'{name}.pt')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('name',choices=['srcnn','gan','diffusion']); p.add_argument('--config',default='configs/x4.yaml'); p.add_argument('--root',default='data/raw'); p.add_argument('--out',default='checkpoints'); p.add_argument('--epochs',type=int); a=p.parse_args(); train(a.name,config(a.config),a.root,a.out,a.epochs)
