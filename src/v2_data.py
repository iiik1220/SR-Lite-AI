from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from src.v2_models import down

def tensor(im): return torch.from_numpy(np.array(im.convert('RGB'),dtype=np.float32)/255).permute(2,0,1)
def image(t): return Image.fromarray((t.detach().cpu().clamp(0,1).permute(1,2,0).numpy()*255).round().astype('uint8'))

class Patches(Dataset):
    def __init__(self,cache,split,c,train=True):
        self.paths=sorted((Path(cache)/split).glob('*.npy')); self.c=c; self.train=train; self.epoch=0
        expected=c['train_count'] if train else c['valid_count']
        self.paths=[p for p in self.paths if (1<=int(p.stem)<=expected if train else 801<=int(p.stem)<801+expected)]
        if len(self.paths)!=expected: raise ValueError((split,len(self.paths),expected))
        self.repeats=c['patches_per_image'] if train else 1
    def __len__(self): return len(self.paths)*self.repeats
    def __getitem__(self,i):
        # mmap reads only the crop; no full 2K image loaded into RAM per patch.
        arr=np.load(self.paths[i//self.repeats],mmap_mode='r'); h,w=arr.shape[:2]; p=self.c['patch']
        if min(h,w)<p: raise ValueError('Image too small')
        rng=np.random.default_rng(self.c['seed']+self.epoch*1000003+i)
        x,y=(int(rng.integers(w-p+1)),int(rng.integers(h-p+1))) if self.train else ((w-p)//2,(h-p)//2)
        crop=arr[y:y+p,x:x+p]
        if self.train:
            crop=np.rot90(crop,int(rng.integers(4)))
            if rng.random()<.5: crop=crop[:,::-1]
        hr=torch.from_numpy(np.array(crop,copy=True)).permute(2,0,1).float()/255
        return down(hr[None])[0],hr
