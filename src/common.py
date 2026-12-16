import random
from pathlib import Path
import numpy as np
import torch,yaml
from src.models import model

def config(path='configs/x4.yaml'):
    with open(path,encoding='utf-8') as f: return yaml.safe_load(f)
def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
def device_for(c):
    d=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if d.type=='cuda':
        total=torch.cuda.get_device_properties(d).total_memory
        torch.cuda.set_per_process_memory_fraction(min(.95,.90*c['vram_budget_gb']*1e9/total),torch.cuda.current_device())
        print('GPU:',torch.cuda.get_device_name(d),'total GB:',total/1e9)
    else: print('CPU: VRAM not applicable')
    return d
def sync(d):
    if d.type=='cuda': torch.cuda.synchronize(d)
def peak(d):
    return torch.cuda.max_memory_reserved(d)/1e9 if d.type=='cuda' else None
def load(name,c,d,folder='checkpoints'):
    if name=='bicubic': return None
    m=model(name,c['diffusion_timesteps']).to(d)
    m.load_state_dict(torch.load(Path(folder)/f'{name}.pt',map_location=d,weights_only=True)); return m.eval()
