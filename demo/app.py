import argparse
import gradio as gr
import torch
from PIL import Image
from src.common import config,device_for,load
from src.models import predict
from src.data import tensor,image,up

def build():
    c=config(); d=device_for(c)
    @torch.inference_mode()
    def run(im,method,zoom):
        if im is None: raise gr.Error('Chargez une image LR.')
        if max(im.size)>192: raise gr.Error('Image LR limitée à 192 pixels sur le plus grand côté.')
        lr=tensor(im)[None].to(d)
        try: m=load(method,c,d)
        except FileNotFoundError: raise gr.Error('Modèle non entraîné : checkpoint manquant.')
        sr=image(predict(method,m,lr,c['sampling_steps'],c['seed'])[0]); base=image(up(lr)[0]); w,h=sr.size; p=max(1,min(w,h)//zoom); x,y=(w-p)//2,(h-p)//2
        def crop(i): return i.crop((x,y,x+p,y+p)).resize((256,256),Image.Resampling.NEAREST)
        return base,sr,crop(base),crop(sr),f'LR {im.width}×{im.height} → HR {w}×{h}. Détails générés non garantis.'
    with gr.Blocks() as app:
        gr.Markdown('# SR-Lite AI — super-résolution ×4\nBenyahya Alae & Islam Berhil · Démonstration expérimentale')
        with gr.Row():
            inp=gr.Image(type='pil',label='Image basse résolution'); method=gr.Dropdown(['bicubic','srcnn','gan','diffusion'],value='bicubic',label='Méthode'); zoom=gr.Slider(1,8,value=3,step=1,label='Zoom central')
        button=gr.Button('Agrandir et comparer'); info=gr.Textbox(label='Information')
        with gr.Row(): b=gr.Image(label='Bicubique'); s=gr.Image(label='Méthode choisie')
        with gr.Row(): bz=gr.Image(label='Zoom bicubique'); sz=gr.Image(label='Zoom méthode')
        button.click(run,[inp,method,zoom],[b,s,bz,sz,info])
    return app
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--share',action='store_true'); a=p.parse_args(); build().launch(share=a.share)
