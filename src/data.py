from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F

def tensor(im):
    return torch.from_numpy(np.array(im.convert('RGB'),dtype=np.float32)/255).permute(2,0,1)
def image(t):
    return Image.fromarray((t.detach().cpu().clamp(0,1).permute(1,2,0).numpy()*255).round().astype('uint8'))
def down(hr,scale=4):
    return F.interpolate(hr,scale_factor=1/scale,mode='bicubic',align_corners=False,antialias=True).clamp(0,1)
def up(lr,scale=4):
    return F.interpolate(lr,scale_factor=scale,mode='bicubic',align_corners=False).clamp(0,1)
class Patches(Dataset):
    def __init__(self,folder,patch=128,repeats=8,train=True):
        self.paths=sorted(Path(folder).glob('*.png')); self.patch=patch; self.repeats=repeats; self.train=train
        if not self.paths: raise FileNotFoundError(folder)
    def __len__(self): return len(self.paths)*self.repeats
    def __getitem__(self,i):
        with Image.open(self.paths[i//self.repeats]) as im:
            im=im.convert('RGB'); w,h=im.size; p=self.patch
            if min(w,h)<p: raise ValueError('Image too small')
            x,y=(random.randint(0,w-p),random.randint(0,h-p)) if self.train else ((w-p)//2,(h-p)//2)
            hr=tensor(im.crop((x,y,x+p,y+p)))
        if self.train and random.random()<.5: hr=hr.flip(-1)
        if self.train and random.random()<.5: hr=hr.flip(-2)
        return down(hr[None])[0],hr
