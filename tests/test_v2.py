import torch
import pytest
import numpy as np
from src.v2_models import CNN,Generator,Discriminator,Diffusion,down,up,predict,tiled
from src.v2_data import Patches
from src.v2_evaluate import quality

def test_pairs(tmp_path):
    (tmp_path/'train').mkdir(); np.save(tmp_path/'train/0001.npy',np.random.default_rng(42).integers(0,256,(224,224,3),dtype=np.uint8)); c=dict(train_count=1,valid_count=1,patches_per_image=2,patch=192,seed=42); ds=Patches(tmp_path,'train',c); lr,hr=ds[0]; assert len(ds)==2 and lr.shape==(3,48,48) and hr.shape==(3,192,192); assert torch.equal(lr,ds[0][0]); ds.epoch=1; assert not torch.equal(hr,ds[0][1])
@pytest.mark.parametrize('name,model',[('cnn',CNN),('gan',Generator)])
def test_neural(name,model):
    m=model(); lr=torch.rand(1,3,9,11); sr=m(lr); assert sr.shape==(1,3,36,44); sr.mean().backward(); assert any(p.grad is not None for p in m.parameters()); assert torch.isfinite(sr).all()
def test_diffusion():
    m=Diffusion(12); lr=torch.rand(1,3,9,11); hr=torch.rand(1,3,36,44); loss=m.loss(lr,hr); loss.backward(); assert torch.isfinite(loss); sr=m.sample(lr,3); assert sr.shape==hr.shape and sr.min()>=0 and sr.max()<=1; assert torch.equal(sr,m.sample(lr,3))
def test_discriminator():
    assert Discriminator()(torch.rand(1,3,32,32)).shape[1]==1
def test_metrics():
    a=torch.rand(1,3,32,32); b=(a+.01).clamp(0,1); ps,ss,_=quality(a,b,None); assert ps>30 and ss>.9
