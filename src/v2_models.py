import math
import torch
from torch import nn
import torch.nn.functional as F

SCALE = 4

def down(x):
    return F.interpolate(x, scale_factor=.25, mode='bicubic', align_corners=False, antialias=True).clamp(0,1)

def up(x):
    return F.interpolate(x, scale_factor=4, mode='bicubic', align_corners=False).clamp(0,1)

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(c,c,3,padding=1))
    def forward(self,x): return x + .2*self.net(x)

class CNN(nn.Module):
    """Compact residual CNN; most computation on the LR grid."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,48,3,padding=1),nn.ReLU(),nn.Conv2d(48,48,3,padding=1),nn.ReLU(),nn.Conv2d(48,48,3,padding=1),nn.ReLU(),nn.Conv2d(48,48,3,padding=1),nn.ReLU(),nn.Conv2d(48,48,3,padding=1),nn.PixelShuffle(4))
        nn.init.normal_(self.net[-2].weight,0,.001); nn.init.zeros_(self.net[-2].bias)
    def forward(self,x): return up(x)+self.net(x)

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Conv2d(3,64,3,padding=1)
        self.body=nn.Sequential(*[Block(64) for _ in range(8)],nn.Conv2d(64,64,3,padding=1))
        self.tail=nn.Sequential(nn.Conv2d(64,256,3,padding=1),nn.PixelShuffle(2),nn.LeakyReLU(.1),nn.Conv2d(64,256,3,padding=1),nn.PixelShuffle(2),nn.LeakyReLU(.1),nn.Conv2d(64,3,3,padding=1))
        nn.init.normal_(self.tail[-1].weight,0,.001); nn.init.zeros_(self.tail[-1].bias)
    def forward(self,x):
        h=self.head(x); return up(x)+self.tail(h+self.body(h))

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(32,64,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(64,96,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(96,1,3,padding=1))
    def forward(self,x): return self.net(x)

class Diffusion(nn.Module):
    """Conditional residual x0 prediction; pixel-unshuffle makes U-Net lightweight."""
    def __init__(self,T=200):
        super().__init__(); self.T=T
        self.register_buffer('abar',torch.cumprod(1-torch.linspace(.0001,.06,T),0))
        self.enc=nn.Sequential(nn.Conv2d(48+3+4,48,3,padding=1),nn.SiLU(),Block(48),Block(48))
        self.mid=nn.Sequential(nn.Conv2d(48,80,3,stride=2,padding=1),nn.SiLU(),Block(80),Block(80))
        self.dec=nn.Sequential(nn.Conv2d(128,48,3,padding=1),nn.SiLU(),Block(48),Block(48),nn.Conv2d(48,48,3,padding=1))
        nn.init.normal_(self.dec[-1].weight,0,.001); nn.init.zeros_(self.dec[-1].bias)
    def forward(self,x,lr,t):
        f=t.float()/max(1,self.T-1)
        emb=torch.stack([f,torch.sin(math.pi*f),torch.cos(math.pi*f),torch.sin(2*math.pi*f)],1)
        emb=emb[:,:,None,None].expand(-1,-1,*lr.shape[-2:]).to(x.dtype)
        h=self.enc(torch.cat([x,lr*2-1,emb],1)); z=self.mid(h)
        z=F.interpolate(z,size=h.shape[-2:],mode='nearest')
        return self.dec(torch.cat([h,z],1))
    def loss(self,lr,hr):
        target=F.pixel_unshuffle((hr-up(lr))*4,4)
        t=torch.randint(self.T,(len(lr),),device=lr.device)
        a=self.abar[t,None,None,None]; noisy=a.sqrt()*target+(1-a).sqrt()*torch.randn_like(target)
        return F.l1_loss(self(noisy,lr,t).float(),target)
    @torch.no_grad()
    def sample(self,lr,steps=20,seed=42):
        g=torch.Generator(device=lr.device).manual_seed(seed)
        x=torch.randn((len(lr),48,*lr.shape[-2:]),generator=g,device=lr.device)
        ts=torch.linspace(self.T-1,0,min(self.T,max(2,steps))).round().long().tolist()
        for i,t in enumerate(ts):
            a=self.abar[t]; tt=torch.full((len(lr),),t,device=lr.device,dtype=torch.long)
            x0=self(x,lr,tt).float().clamp(-4,4)
            if i==len(ts)-1: x=x0; break
            eps=(x-a.sqrt()*x0)/(1-a).sqrt().clamp_min(1e-6)
            prev=self.abar[ts[i+1]]; x=prev.sqrt()*x0+(1-prev).sqrt()*eps
        return (up(lr)+F.pixel_shuffle(x,4)/4).clamp(0,1)

def make(name,c):
    return {'cnn':CNN,'gan':Generator,'diffusion':lambda:Diffusion(c['diffusion_timesteps'])}[name]()

def predict(name,m,lr,c):
    if name=='bicubic': return up(lr)
    if name=='diffusion': return m.sample(lr,c['sampling_steps'],c['seed'])
    return m(lr).clamp(0,1)

@torch.inference_mode()
def tiled(name,m,lr,c,core=128,halo=24):
    # One image at a time. Large inputs use overlapping context and stitch only interiors.
    h,w=lr.shape[-2:]
    if max(h,w)<=192 or name=='bicubic': return predict(name,m,lr,c)
    out=lr.new_empty((1,3,h*4,w*4))
    for y in range(0,h,core):
        for x in range(0,w,core):
            y1,x1=min(h,y+core),min(w,x+core); a,b=max(0,y-halo),max(0,x-halo); d,e=min(h,y1+halo),min(w,x1+halo)
            r=predict(name,m,lr[:,:,a:d,b:e],c)
            out[:,:,y*4:y1*4,x*4:x1*4]=r[:,:,(y-a)*4:(y1-a)*4,(x-b)*4:(x1-b)*4]
    return out
