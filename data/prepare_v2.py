"""Select 400/50 DIV2K images and create a disk-backed RGB cache."""
import argparse,csv,hashlib,shutil,zipfile,tarfile
from pathlib import Path
import requests
import numpy as np
from PIL import Image
BASE='https://data.vision.ee.ethz.ch/cvl/DIV2K/'

def fetch(url,path):
    if path.exists(): return
    tmp=path.with_suffix(path.suffix+'.part')
    with requests.get(url,stream=True,timeout=(30,180)) as r:
        r.raise_for_status()
        with tmp.open('wb') as f:
            for chunk in r.iter_content(2**20): f.write(chunk)
    tmp.replace(path)

def prepare(root,cache):
    root.mkdir(parents=True,exist_ok=True); cache.mkdir(parents=True,exist_ok=True)
    rows=[]; hashes=set()
    for split,ids in [('train',range(1,401)),('valid',range(801,851)),('Set5',None),('Set14',None)]:
        dst=root/split; dst.mkdir(exist_ok=True)
        if ids is not None:
            wanted={f'{i:04d}.png' for i in ids}; url=BASE+f'DIV2K_{split}_HR.zip'; missing=wanted-{p.name for p in dst.glob('*.png')}
            if missing:
                arc=root/f'{split}.zip'; print('Téléchargement',split,len(missing),'images manquantes',flush=True); fetch(url,arc)
                with zipfile.ZipFile(arc) as z:
                    for member in z.namelist():
                        n=Path(member).name
                        if n in missing:
                            tmp=dst/(n+'.part')
                            with z.open(member) as a,tmp.open('wb') as b: shutil.copyfileobj(a,b)
                            tmp.replace(dst/n)
                arc.unlink()
            paths=sorted(dst/n for n in wanted); assert all(p.exists() for p in paths)
        else:
            count=5 if split=='Set5' else 14; url=f'https://huggingface.co/datasets/eugenesiow/{split}/resolve/main/data/{split}_HR.tar.gz'
            if len(list(dst.glob('*.png')))!=count:
                arc=root/f'{split}.tar.gz'; fetch(url,arc)
                with tarfile.open(arc) as t:
                    for m in t:
                        n=Path(m.name).name
                        if m.isfile() and n.lower().endswith('.png') and not n.startswith('.'):
                            with t.extractfile(m) as a,(dst/n).open('wb') as b: shutil.copyfileobj(a,b)
                arc.unlink()
            paths=sorted(dst.glob('*.png')); assert len(paths)==count,(split,len(paths))
        for i,p in enumerate(paths,1):
            with Image.open(p) as im:
                w,h=im.size; im.verify()
            sha=hashlib.sha256(p.read_bytes()).hexdigest()
            if sha in hashes: raise ValueError(f'Doublon exact: {p}')
            hashes.add(sha); rows.append([split,p.name,w,h,sha,url])
            if ids is not None:
                c=cache/split/f'{p.stem}.npy'; c.parent.mkdir(exist_ok=True)
                if not c.exists():
                    with Image.open(p) as im: arr=np.asarray(im.convert('RGB'),dtype=np.uint8)
                    tmp=c.with_suffix('.tmp.npy'); np.save(tmp,arr); tmp.replace(c)
            if i%50==0 or i==len(paths): print(split,i,'/',len(paths),flush=True)
    with (root/'manifest_v2.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f); wr.writerow(['split','image','width','height','sha256','source']); wr.writerows(rows)
    print('Dataset vérifié:',len(rows),'images; cache sur disque, pas en RAM',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('data/raw')); p.add_argument('--cache',type=Path,default=Path('data/cache_v2')); a=p.parse_args(); prepare(a.root,a.cache)
