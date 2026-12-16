from pathlib import Path
import os,random,subprocess,threading,time
import numpy as np
import torch,yaml

def config(): return yaml.safe_load(Path('configs/x4_v2.yaml').read_text())
def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
def device(c):
    if not torch.cuda.is_available(): raise RuntimeError('Activer le GPU Colab avant de lancer tout le notebook.')
    d=torch.device('cuda:0'); total=torch.cuda.get_device_properties(d).total_memory
    torch.cuda.set_per_process_memory_fraction(min(.95,c['allocator_budget_gb']*1e9/total),0)
    print('GPU:',torch.cuda.get_device_name(d),'VRAM physique:',round(total/1e9,2),'Go',flush=True)
    return d
def save_atomic(obj,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)
def sync(d):
    if d.type=='cuda': torch.cuda.synchronize(d)
def peak(d): return torch.cuda.max_memory_reserved(d)/1e9 if d.type=='cuda' else 0.0
class Monitor:
    """Periodic nvidia-smi device-wide sample; not a continuous exact peak."""
    def __init__(self,d): self.d=d; self.max_gb=0.; self.event=threading.Event(); self.thread=None
    def read(self):
        if self.d.type!='cuda': return
        try:
            s=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=5)
            self.max_gb=max(self.max_gb,float(s.splitlines()[0])*1048576/1e9)
        except (OSError,ValueError,subprocess.SubprocessError): pass
    def loop(self):
        while not self.event.is_set(): self.read(); self.event.wait(2)
    def __enter__(self):
        self.read(); self.thread=threading.Thread(target=self.loop,daemon=True); self.thread.start(); return self
    def __exit__(self,*args): self.event.set(); self.thread.join(); self.read()
