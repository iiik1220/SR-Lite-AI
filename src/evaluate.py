import argparse,time,csv
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio,structural_similarity
from src.common import config,device_for,seed_all,load,sync,peak
from src.data import tensor,down,image
from src.models import predict

def metrics(sr,hr):
    # Common RGB protocol, four-pixel border removed; not MATLAB Y leaderboard.
    a=sr[0,:,4:-4,4:-4].cpu().permute(1,2,0).numpy(); b=hr[0,:,4:-4,4:-4].cpu().permute(1,2,0).numpy()
    return peak_signal_noise_ratio(b,a,data_range=1),structural_similarity(b,a,data_range=1,channel_axis=-1)
@torch.inference_mode()
def evaluate(c,methods,root='data/raw',out='results',weights='checkpoints',use_lpips=True):
    seed_all(c['seed']); d=device_for(c); out=Path(out); out.mkdir(exist_ok=True,parents=True); rows=[]
    if use_lpips:
        import lpips
        perceptual=lpips.LPIPS(net='alex').cpu().eval() # not counted in GPU inference
    for name in methods:
        m=load(name,c,d,weights); params=sum(p.numel() for p in m.parameters()) if m else 0
        # fixed warm-up, excluded from timing
        predict(name,m,torch.zeros(1,3,32,32,device=d),c['sampling_steps'],c['seed']); sync(d)
        for split,expected in [('Set5',5),('Set14',14)]:
            files=sorted((Path(root)/split).glob('*.png'))
            if len(files)!=expected: raise ValueError(f'{split}: expected {expected}, got {len(files)}')
            for p in files:
                with Image.open(p) as im: hr=tensor(im)[None]
                h,w=hr.shape[-2:]; hr=hr[:,:,:h-h%4,:w-w%4].to(d); lr=down(hr)
                if d.type=='cuda': torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(d)
                sync(d); start=time.perf_counter(); sr=predict(name,m,lr,c['sampling_steps'],c['seed']); sync(d); elapsed=(time.perf_counter()-start)*1000; mem=peak(d)
                if mem is not None and mem>c['vram_budget_gb']: raise RuntimeError('VRAM budget exceeded')
                ps,ss=metrics(sr,hr); lp=float(perceptual(sr.cpu()*2-1,hr.cpu()*2-1).item()) if use_lpips else None
                rows.append(dict(dataset=split,image=p.stem,method=name,psnr_rgb=ps,ssim_rgb=ss,lpips=lp,latency_ms=elapsed,peak_reserved_gb=mem,parameters=params,device=str(d),hr_width=hr.shape[-1],hr_height=hr.shape[-2]))
                dest=out/'images'/split/p.stem; dest.mkdir(parents=True,exist_ok=True)
                for n,t in [(name,sr),('HR',hr),('LR',lr)]: image(t[0]).save(dest/f'{n}.png')
                print(split,p.stem,name,round(ps,3),round(elapsed,1),flush=True)
        del m
        if d.type=='cuda': torch.cuda.empty_cache()
    import pandas as pd
    df=pd.DataFrame(rows); df.to_csv(out/'metrics.csv',index=False); summary=df.groupby(['dataset','method'])[['psnr_rgb','ssim_rgb','lpips','latency_ms','parameters']].mean(); summary['peak_reserved_gb']=df.groupby(['dataset','method']).peak_reserved_gb.max(); summary.to_csv(out/'summary.csv'); print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--methods',nargs='+',default=['bicubic','srcnn','gan','diffusion']); p.add_argument('--config',default='configs/x4.yaml'); p.add_argument('--root',default='data/raw'); p.add_argument('--out',default='results'); p.add_argument('--weights',default='checkpoints'); p.add_argument('--no-lpips',action='store_true'); a=p.parse_args(); evaluate(config(a.config),a.methods,a.root,a.out,a.weights,not a.no_lpips)
