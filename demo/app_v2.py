import argparse,tempfile,time,zipfile
from pathlib import Path
import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image
from src.v2_common import config,device,peak,sync
from src.v2_models import down,tiled
from src.v2_data import tensor,image
from src.v2_evaluate import METHODS,load,quality

LABELS={'bicubic':'Bicubique','cnn':'CNN','gan':'GAN','diffusion':'Diffusion résiduelle'}

def build(run,out):
    c=config(); d=device(c); out=Path(out)
    import lpips
    perceptual=lpips.LPIPS(net='alex').cpu().eval()
    @torch.inference_mode()
    def compare(im,mode,zoom):
        if im is None: raise gr.Error('Importer une image.')
        im=im.convert('RGB'); original=im.size; hr=None
        if mode=='Simulation avec référence HR':
            if min(im.size)<32: raise gr.Error('Référence HR trop petite.')
            if max(im.size)>1024: im.thumbnail((1024,1024),Image.Resampling.LANCZOS)
            w,h=im.size; im=im.crop((0,0,w-w%4,h-h%4)); hr=tensor(im)[None].to(d); lr=down(hr)
        else:
            if min(im.size)<8: raise gr.Error('Image LR trop petite.')
            if max(im.size)>256: im.thumbnail((256,256),Image.Resampling.LANCZOS)
            lr=tensor(im)[None].to(d)
        folder=Path(tempfile.mkdtemp(prefix='sr_v2_')); gallery=[]; zooms=[]; rows=[]
        lr_pil=image(lr[0]); lr_pil.save(folder/'LR.png')
        if hr is not None: image(hr[0]).save(folder/'HR_reference.png')
        for name in METHODS:
            m=load(name,c,d,run)
            tiled(name,m,lr,c); sync(d); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(d)
            start=time.perf_counter(); sr=tiled(name,m,lr,c); sync(d); elapsed=(time.perf_counter()-start)*1000; mem=peak(d)
            if mem>c['vram_budget_gb']: raise gr.Error('Budget VRAM dépassé.')
            pil=image(sr[0]); pil.save(folder/f'{name}.png'); gallery.append((pil,LABELS[name])); w,h=pil.size; p=max(1,min(w,h)//int(zoom)); x,y=(w-p)//2,(h-p)//2; zooms.append((pil.crop((x,y,x+p,y+p)).resize((320,320),Image.Resampling.NEAREST),LABELS[name]))
            ps,ss,lp=quality(sr,hr,perceptual) if hr is not None else (None,None,None)
            rows.append([LABELS[name],round(elapsed,2),round(mem,4),round(ps,4) if ps is not None else None,round(ss,4) if ss is not None else None,round(lp,4) if lp is not None else None]); del m,sr; torch.cuda.empty_cache()
        if hr is not None:
            ref=image(hr[0]); gallery.insert(0,(ref,'Original HR (référence)')); w,h=ref.size; p=max(1,min(w,h)//int(zoom)); x,y=(w-p)//2,(h-p)//2; zooms.insert(0,(ref.crop((x,y,x+p,y+p)).resize((320,320),Image.Resampling.NEAREST),'Référence HR'))
        table=pd.DataFrame(rows,columns=['Méthode','Latence ms','VRAM réservée Go','PSNR dB','SSIM','LPIPS']); table.to_csv(folder/'metrics.csv',index=False)
        archive=folder/'reconstructions.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in folder.iterdir():
                if p!=archive: z.write(p,p.name)
        info=f'Entrée initiale {original[0]}×{original[1]} ; LR traitée {lr_pil.width}×{lr_pil.height} ; sortie {lr_pil.width*4}×{lr_pil.height*4}. '
        if mode=='Image LR réelle' and original!=lr_pil.size: info+='Entrée réduite pour limiter le coût de démonstration. '
        if hr is None: info+='Sans référence HR, PSNR/SSIM/LPIPS ne sont pas calculables. '
        info+='Détails reconstruits non garantis ; taches et déchirures non traitées spécifiquement.'
        return lr_pil,gallery,zooms,table,str(archive),info
    ann_path=out/'catalogue/annotations.csv'; ann=pd.read_csv(ann_path).fillna('')
    def show_candidate(index):
        r=pd.read_csv(ann_path).fillna('').iloc[int(index)]; return str(ann_path.parent/r.figure),f'{r.dataset} / {r.image} / {r.method} — excès erreur gradient {r.gradient_error_excess:.6f}',r.verdict,r.type,r.commentaire
    def annotate(index,verdict,kind,comment):
        df=pd.read_csv(ann_path).fillna(''); i=int(index); df.loc[i,['verdict','type','commentaire']]=[verdict,kind,comment]; df.to_csv(ann_path,index=False); return 'Annotation enregistrée. Télécharger le CSV avant de fermer Colab.',str(ann_path)
    with gr.Blocks() as app:
        gr.Markdown('# SR-Lite AI V2 — Super-résolution ×4\nBenyahya Alae & Islam Berhil · Trois modèles entraînés à partir de zéro + référence bicubique')
        with gr.Tab('Comparaison et restauration'):
            with gr.Row():
                inp=gr.Image(type='pil',label='Photo à traiter'); mode=gr.Radio(['Image LR réelle','Simulation avec référence HR'],value='Image LR réelle',label='Mode'); zoom=gr.Slider(1,8,value=3,step=1,label='Zoom central')
            ex=out/'photo_test/HR.png'
            if ex.exists(): gr.Examples([[str(ex),'Simulation avec référence HR',3]],inputs=[inp,mode,zoom])
            button=gr.Button('Exécuter les quatre méthodes',variant='primary'); info=gr.Textbox(label='Informations'); lrout=gr.Image(label='LR effectivement traitée'); gallery=gr.Gallery(label='Reconstructions et référence éventuelle',columns=3,object_fit='contain'); zooms=gr.Gallery(label='Détail comparatif',columns=3,object_fit='contain'); table=gr.Dataframe(label='Mesures réelles',interactive=False); dl=gr.File(label='Télécharger les images et mesures')
            button.click(compare,[inp,mode,zoom],[lrout,gallery,zooms,table,dl,info],concurrency_limit=1)
        with gr.Tab('Catalogue des faux détails'):
            gr.Markdown('Zones candidates uniquement : inspecter la référence HR, puis confirmer ou rejeter la présence de structures inventées.')
            choice=gr.Dropdown(choices=[(f'{i+1}. {r.dataset} / {r.image} / {r.method}',str(i)) for i,r in ann.iterrows()],value='0',label='Cas'); fig=gr.Image(label='Comparaison HR et méthodes',interactive=False); desc=gr.Textbox(label='Description'); verdict=gr.Dropdown(['À vérifier','Hallucination probable','Hallucination confirmée visuellement','Perte de détails','Artefact sans structure inventée','Aucune hallucination observée'],value='À vérifier',label='Verdict'); kind=gr.Textbox(label='Type'); comment=gr.Textbox(label='Commentaire'); btn=gr.Button('Enregistrer l’annotation'); msg=gr.Textbox(label='Statut'); csvfile=gr.File(label='Annotations CSV')
            choice.change(show_candidate,choice,[fig,desc,verdict,kind,comment]); app.load(show_candidate,choice,[fig,desc,verdict,kind,comment]); btn.click(annotate,[choice,verdict,kind,comment],[msg,csvfile])
    return app
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True); p.add_argument('--out',default='results/v2'); p.add_argument('--share',action='store_true'); a=p.parse_args(); build(a.run,a.out).queue(default_concurrency_limit=1).launch(share=a.share,show_error=True,allowed_paths=[str(Path(a.out).resolve())])
