"""Propose candidate regions, then require human inspection before labeling hallucinations."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def run(root='results'):
    root=Path(root); dest=root/'catalogue'; dest.mkdir(parents=True,exist_ok=True); rows=[]
    for folder in sorted((root/'images').glob('*/*')):
        if not all((folder/f'{m}.png').exists() for m in ['HR','bicubic','srcnn','gan','diffusion']): continue
        names=['HR','bicubic','srcnn','gan','diffusion']; imgs={m:np.asarray(Image.open(folder/f'{m}.png').convert('RGB'),dtype=np.float32)/255 for m in names}; hr=imgs['HR']; h,w=hr.shape[:2]; p=min(64,h,w)
        # Extra local gradient error vs bicubic identifies candidates, not proof.
        def grad(x):
            return np.abs(np.diff(x,axis=0,append=x[-1:])).mean(2)+np.abs(np.diff(x,axis=1,append=x[:,-1:])).mean(2)
        base=np.abs(grad(imgs['bicubic'])-grad(hr))
        for m in ['srcnn','gan','diffusion']:
            error=np.abs(grad(imgs[m])-grad(hr))-base
            score,x,y=max((float(error[y:y+p,x:x+p].mean()),x,y) for y in range(0,h-p+1,max(1,p//2)) for x in range(0,w-p+1,max(1,p//2)))
            fig,axs=plt.subplots(1,5,figsize=(11,2.7))
            for ax,n in zip(axs,names): ax.imshow(imgs[n][y:y+p,x:x+p],interpolation='nearest'); ax.set_title(n); ax.axis('off')
            file=f'{folder.parent.name}_{folder.name}_{m}.png'; fig.tight_layout(); fig.savefig(dest/file,dpi=130); plt.close(fig)
            rows.append([folder.parent.name,folder.name,m,x,y,p,score,file,'à vérifier','',''])
    with (dest/'annotations.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f); wr.writerow(['dataset','image','method','x','y','size','gradient_error_excess','figure','verdict','type','commentaire']); wr.writerows(rows)
    print(len(rows),'candidats; examiner HR et annoter manuellement.')
if __name__=='__main__': run()
