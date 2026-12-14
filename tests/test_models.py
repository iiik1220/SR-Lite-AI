import torch
import pytest
from src.data import down,up
from src.models import model,predict,Discriminator
from src.evaluate import metrics

torch.set_num_threads(1)
@pytest.mark.parametrize('name',['bicubic','srcnn','gan','diffusion'])
def test_output(name):
    lr=torch.rand(1,3,8,8); m=None if name=='bicubic' else model(name)
    with torch.no_grad(): sr=predict(name,m,lr,steps=3)
    assert sr.shape==(1,3,32,32) and torch.isfinite(sr).all() and 0<=sr.min()<=sr.max()<=1

def test_pair():
    hr=torch.rand(1,3,128,128); assert down(hr).shape==(1,3,32,32); assert up(down(hr)).shape==hr.shape

def test_diffusion_backward():
    hr=torch.rand(2,3,32,32); m=model('diffusion'); loss=m.loss(down(hr),hr); loss.backward(); assert torch.isfinite(loss)

def test_gan_backward():
    hr=torch.rand(1,3,32,32); m=model('gan'); d=Discriminator(); sr=m(down(hr)); loss=d(sr).mean()+torch.nn.functional.l1_loss(sr,hr); loss.backward(); assert torch.isfinite(loss)

def test_metrics():
    hr=torch.rand(1,3,32,32); ps,ss=metrics(hr,hr); assert ps==float('inf') and abs(ss-1)<1e-6
