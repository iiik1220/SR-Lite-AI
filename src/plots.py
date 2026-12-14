from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def run(root='results'):
    root=Path(root); out=root/'figures'; out.mkdir(exist_ok=True,parents=True)
    df=pd.read_csv(root/'summary.csv')
    for field,label in [('psnr_rgb','PSNR RGB (dB)'),('ssim_rgb','SSIM RGB'),('lpips','LPIPS (plus bas = mieux)'),('latency_ms','Latence moyenne (ms)'),('peak_reserved_gb','VRAM réservée max (Go)')]:
        if df[field].isna().all(): continue
        ax=df.pivot(index='method',columns='dataset',values=field).plot.bar(rot=0,figsize=(7,4)); ax.set_ylabel(label); ax.set_xlabel('Méthode'); ax.grid(axis='y',alpha=.2); ax.figure.tight_layout(); ax.figure.savefig(out/f'{field}.png',dpi=160); plt.close(ax.figure)
    for p in sorted(root.glob('training_*.csv')):
        t=pd.read_csv(p); ax=t.plot(x='epoch',y='val_psnr_rgb',legend=False,figsize=(7,4)); ax.set_ylabel('PSNR validation RGB (dB)'); ax.figure.tight_layout(); ax.figure.savefig(out/f'{p.stem}.png',dpi=160); plt.close(ax.figure)
if __name__=='__main__': run()
