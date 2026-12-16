import argparse,time,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio,structural_similarity
from src.v2_models import make,down,tiled
from src.v2_data import tensor,image
from src.v2_common import config,device,seed_all,peak,sync,Monitor
METHODS=['bicubic','cnn','gan','diffusion']

def load(name,c,d,run):
    if name=='bicubic': return None
    m=make(name,c).to(d); m.load_state_dict(torch.load(Path(run)/f'{name}_best.pt',map_location=d,weights_only=True)); return m.eval()

def quality(sr,hr,perceptual):
    a=sr[0,:,4:-4,4:-4].cpu().permute(1,2,0).numpy(); b=hr[0,:,4:-4,4:-4].cpu().permute(1,2,0).numpy()
    ps=peak_signal_noise_ratio(b,a,data_range=1); ss=structural_similarity(b,a,data_range=1,channel_axis=-1)
    lp=float(perceptual(sr.cpu()*2-1,hr.cpu()*2-1).item()) if perceptual is not None else float('nan')
    return float(ps),float(ss),lp

@torch.inference_mode()
def evaluate(c,root,run,out,methods=METHODS,d=None,use_lpips=True):
    seed_all(c['seed']); d=device(c) if d is None else d; out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if use_lpips:
        import lpips
        perceptual=lpips.LPIPS(net='alex').cpu().eval()
    else: perceptual=None
    rows=[]; driver={}
    for name in methods:
        m=load(name,c,d,run); params=sum(p.numel() for p in m.parameters()) if m is not None else 0
        tiled(name,m,torch.zeros(1,3,48,48,device=d),c); sync(d)
        with Monitor(d) as mon:
            for split,n in [('Set5',5),('Set14',14)]:
                paths=sorted((Path(root)/split).glob('*.png')); assert len(paths)==n,(split,len(paths))
                for p in paths:
                    with Image.open(p) as im: hr=tensor(im)[None]
                    h,w=hr.shape[-2:]; hr=hr[:,:,:h-h%4,:w-w%4].to(d); lr=down(hr)
                    if d.type=='cuda': torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(d)
                    # Three synchronized repetitions; median excludes metrics, disk and loading.
                    times=[]
                    for _ in range(3):
                        sync(d); start=time.perf_counter(); sr=tiled(name,m,lr,c); sync(d); times.append((time.perf_counter()-start)*1000)
                    mem=peak(d); ps,ss,lp=quality(sr,hr,perceptual)
                    if mem>c['vram_budget_gb']: raise RuntimeError('Budget VRAM dépassé')
                    rows.append(dict(dataset=split,image=p.stem,method=name,psnr_rgb=ps,ssim_rgb=ss,lpips=lp,latency_ms=float(np.median(times)),parameters=params,peak_reserved_gb=mem,hr_width=hr.shape[-1],hr_height=hr.shape[-2],device=str(d)))
                    dest=out/'images'/split/p.stem; dest.mkdir(parents=True,exist_ok=True)
                    for k,t in [('HR',hr),('LR',lr),(name,sr)]: image(t[0]).save(dest/f'{k}.png')
                    print(split,p.stem,name,round(ps,3),flush=True)
        driver[name]=mon.max_gb
        if mon.max_gb>c['vram_budget_gb']: raise RuntimeError('Budget VRAM dépassé (nvidia-smi)')
        del m
        if d.type=='cuda': torch.cuda.empty_cache()
    df=pd.DataFrame(rows); df.to_csv(out/'metrics.csv',index=False)
    summary=df.groupby(['dataset','method'],sort=False).agg(psnr_rgb=('psnr_rgb','mean'),ssim_rgb=('ssim_rgb','mean'),lpips=('lpips','mean'),latency_ms=('latency_ms','mean'),parameters=('parameters','first'),peak_reserved_gb=('peak_reserved_gb','max')).reset_index()
    summary['driver_sampled_gb']=summary.method.map(driver); summary.to_csv(out/'summary.csv',index=False); print(summary.to_string(index=False))
    assert len(df)==19*len(methods) and not df.duplicated(['dataset','image','method']).any()
    return summary
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True); p.add_argument('--root',default='data/raw'); p.add_argument('--out',default='results/v2'); a=p.parse_args(); evaluate(config(),a.root,a.run,a.out)
