import argparse,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from src.v2_evaluate import METHODS,load,quality
from src.v2_models import down,tiled
from src.v2_data import tensor,image
from src.v2_common import config,device,peak,sync
import torch

def grad(x):
    return np.abs(np.diff(x,axis=0,append=x[-1:])).mean(2)+np.abs(np.diff(x,axis=1,append=x[:,-1:])).mean(2)

def catalogue(out):
    out=Path(out); dest=out/'catalogue'; dest.mkdir(exist_ok=True); rows=[]
    for folder in sorted((out/'images').glob('*/*')):
        names=['HR']+METHODS
        if not all((folder/f'{n}.png').exists() for n in names): continue
        imgs={n:np.asarray(Image.open(folder/f'{n}.png').convert('RGB'),dtype=np.float32)/255 for n in names}
        ref=imgs['HR']; h,w=ref.shape[:2]; p=min(64,h,w); baseline=np.abs(grad(imgs['bicubic'])-grad(ref))
        for name in METHODS[1:]:
            err=np.abs(grad(imgs[name])-grad(ref))-baseline
            ys=sorted(set(range(0,h-p+1,max(1,p//2)))|{h-p}); xs=sorted(set(range(0,w-p+1,max(1,p//2)))|{w-p})
            score,x,y=max((float(err[y:y+p,x:x+p].mean()),x,y) for y in ys for x in xs)
            fig,axs=plt.subplots(1,5,figsize=(12,3))
            for ax,n in zip(axs,names): ax.imshow(imgs[n][y:y+p,x:x+p],interpolation='nearest'); ax.set_title(n); ax.axis('off')
            filename=f'{folder.parent.name}_{folder.name}_{name}.png'; fig.suptitle(f'{folder.parent.name} / {folder.name} / {name} — zone candidate'); fig.tight_layout(); fig.savefig(dest/filename,dpi=130); plt.close(fig)
            rows.append(dict(dataset=folder.parent.name,image=folder.name,method=name,x=x,y=y,size=p,gradient_error_excess=score,figure=filename,verdict='À vérifier',type='',commentaire=''))
    df=pd.DataFrame(rows).sort_values('gradient_error_excess',ascending=False); assert len(df)==57,len(df)
    prev=dest/'annotations.csv'
    if prev.exists():
        old=pd.read_csv(prev).fillna(''); keys=['dataset','image','method','x','y','size']; notes=['verdict','type','commentaire']
        df=df.drop(columns=notes).merge(old[keys+notes],on=keys,how='left'); df['verdict']=df.verdict.fillna('À vérifier'); df=df.fillna('')
    df.to_csv(prev,index=False); print('57 régions candidates; inspection humaine nécessaire.')

def plots(out,run):
    out=Path(out); dest=out/'figures'; dest.mkdir(exist_ok=True); summary=pd.read_csv(out/'summary.csv')
    for field,label in [('psnr_rgb','PSNR RGB (dB)'),('ssim_rgb','SSIM RGB'),('lpips','LPIPS ↓'),('latency_ms','Latence (ms)'),('peak_reserved_gb','VRAM réservée (Go)')]:
        ax=summary.pivot(index='method',columns='dataset',values=field).reindex(METHODS).plot.bar(figsize=(8,4),rot=0); ax.set_ylabel(label); ax.set_xlabel(''); ax.grid(axis='y',alpha=.2); ax.figure.tight_layout(); ax.figure.savefig(dest/f'{field}.png',dpi=160); plt.close(ax.figure)
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for name in METHODS[1:]:
        source=Path(run)/f'training_{name}.csv'; shutil.copy2(source,out/source.name); h=pd.read_csv(source); axs[0].plot(h.epoch,h.val_psnr_rgb,label=name); axs[1].plot(h.epoch,h.train_loss,label=name)
    axs[0].set_ylabel('PSNR validation (dB)'); axs[1].set_ylabel('Loss (objectifs différents)')
    for ax in axs: ax.set_xlabel('Époque'); ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(dest/'training.png',dpi=160); plt.close(fig)
    # Full-image comparison; original and all outputs, not just zooms.
    for folder in sorted((out/'images').glob('*/*')):
        if folder.name not in {'baby','bird','butterfly','woman','zebra','baboon','ppt3','barbara'}: continue
        names=['LR','HR']+METHODS; fig,axs=plt.subplots(2,3,figsize=(12,8))
        for ax,n in zip(axs.flat,names): ax.imshow(Image.open(folder/f'{n}.png')); ax.set_title(n); ax.axis('off')
        fig.tight_layout(); fig.savefig(dest/f'{folder.parent.name}_{folder.name}.png',dpi=140); plt.close(fig)

def photo_test(c,run,out):
    from skimage import data
    import lpips,time
    d=device(c); perceptual=lpips.LPIPS(net='alex').cpu().eval(); dest=Path(out)/'photo_test'; dest.mkdir(exist_ok=True)
    hr=tensor(Image.fromarray(data.camera()))[None].to(d); lr=down(hr); rows=[]
    image(hr[0]).save(dest/'HR.png'); image(lr[0]).save(dest/'LR.png')
    with torch.inference_mode():
        for name in METHODS:
            m=load(name,c,d,run); sr=tiled(name,m,lr,c); sync(d); start=time.perf_counter(); sr=tiled(name,m,lr,c); sync(d)
            ps,ss,lp=quality(sr,hr,perceptual); rows.append(dict(method=name,psnr_rgb=ps,ssim_rgb=ss,lpips=lp,latency_ms=(time.perf_counter()-start)*1000)); image(sr[0]).save(dest/f'{name}.png'); del m; torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False); print(pd.DataFrame(rows).to_string(index=False))
    fig,axs=plt.subplots(2,3,figsize=(12,8))
    for ax,n in zip(axs.flat,['LR','HR']+METHODS): ax.imshow(Image.open(dest/f'{n}.png')); ax.set_title(n); ax.axis('off')
    fig.suptitle('Test photo contrôlé : cameraman — référence connue'); fig.tight_layout(); fig.savefig(dest/'comparison.png',dpi=160); plt.close(fig)
    # A fixed crop and absolute RGB error maps quantify what is reconstructed vs invented.
    names=['HR']+METHODS; fig,axs=plt.subplots(2,5,figsize=(14,6)); ref=np.asarray(Image.open(dest/'HR.png'),dtype=float)/255; crop=(slice(70,230),slice(155,315))
    for i,n in enumerate(names):
        a=np.asarray(Image.open(dest/f'{n}.png'),dtype=float)/255; axs[0,i].imshow(a[crop]); axs[0,i].set_title(n); axs[1,i].imshow(np.abs(a-ref).mean(2)[crop],cmap='magma',vmin=0,vmax=.3); axs[1,i].set_title('Erreur absolue'); axs[0,i].axis('off'); axs[1,i].axis('off')
    fig.tight_layout(); fig.savefig(dest/'detail_error.png',dpi=160); plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True); p.add_argument('--out',default='results/v2'); a=p.parse_args(); catalogue(a.out); plots(a.out,a.run); photo_test(config(),a.run,a.out)
