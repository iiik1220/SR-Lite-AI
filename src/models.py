import torch
from torch import nn
import torch.nn.functional as F
from src.data import up
class SRCNN(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(3,32,9,padding=4),nn.ReLU(),nn.Conv2d(32,16,1),nn.ReLU(),nn.Conv2d(16,3,5,padding=2))
    def forward(self,x):
        b=up(x); return b+self.net(b)
class ResBlock(nn.Module):
    def __init__(self,c):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.PReLU(),nn.Conv2d(c,c,3,padding=1))
    def forward(self,x): return x+self.net(x)*.2
class Generator(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(3,48,3,padding=1),*[ResBlock(48) for _ in range(4)],nn.Conv2d(48,192,3,padding=1),nn.PixelShuffle(2),nn.PReLU(),nn.Conv2d(48,192,3,padding=1),nn.PixelShuffle(2),nn.PReLU(),nn.Conv2d(48,3,3,padding=1))
    def forward(self,x): return up(x)+self.net(x)
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(32,64,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(64,96,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(96,1,3,padding=1))
    def forward(self,x): return self.net(x)
class Diffusion(nn.Module):
    """Compact conditional U-Net predicts noise; DDIM sampling, eta=0."""
    def __init__(self,T=200):
        super().__init__(); self.T=T; self.register_buffer('abar',torch.cumprod(1-torch.linspace(.0001,.06,T),0))
        self.enc=nn.Sequential(nn.Conv2d(7,32,3,padding=1),nn.SiLU(),ResBlock(32))
        self.mid=nn.Sequential(nn.Conv2d(32,48,3,stride=2,padding=1),nn.SiLU(),ResBlock(48),ResBlock(48))
        self.dec=nn.Sequential(nn.Conv2d(80,32,3,padding=1),nn.SiLU(),ResBlock(32),nn.Conv2d(32,3,3,padding=1))
    def forward(self,x,cond,t):
        time=(t.float()/self.T)[:,None,None,None].expand(-1,1,*x.shape[-2:]); h=self.enc(torch.cat([x,cond,time],1)); z=self.mid(h); z=F.interpolate(z,size=h.shape[-2:],mode='nearest'); return self.dec(torch.cat([h,z],1))
    def loss(self,lr,hr):
        clean=hr*2-1; cond=up(lr)*2-1; t=torch.randint(self.T,(len(hr),),device=hr.device); a=self.abar[t,None,None,None]; e=torch.randn_like(clean); return F.mse_loss(self(a.sqrt()*clean+(1-a).sqrt()*e,cond,t),e)
    @torch.no_grad()
    def sample(self,lr,steps=20,seed=42):
        cond=up(lr)*2-1; g=torch.Generator(device=lr.device).manual_seed(seed); x=torch.randn(cond.shape,generator=g,device=lr.device)
        ts=torch.linspace(self.T-1,0,steps).round().long().tolist()
        for i,t in enumerate(ts):
            a=self.abar[t]; e=self(x,cond,torch.full((len(x),),t,device=x.device,dtype=torch.long)); x0=((x-(1-a).sqrt()*e)/a.sqrt()).clamp(-1,1)
            if i==len(ts)-1: x=x0
            else:
                prev=self.abar[ts[i+1]]; x=prev.sqrt()*x0+(1-prev).sqrt()*e
        return (x+1)/2

def model(name,T=200): return {'srcnn':SRCNN,'gan':Generator,'diffusion':lambda:Diffusion(T)}[name]()
def predict(name,m,lr,steps=20,seed=42):
    return (up(lr) if name=='bicubic' else m.sample(lr,steps,seed) if name=='diffusion' else m(lr)).clamp(0,1)
