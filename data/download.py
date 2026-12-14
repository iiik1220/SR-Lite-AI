"""Télécharge uniquement les archives HR; conserve 300/50 images DIV2K."""
import argparse, hashlib, csv, shutil, tarfile, zipfile
from pathlib import Path
import requests
from PIL import Image
ROOT = Path(__file__).resolve().parent
BASE = 'https://data.vision.ee.ethz.ch/cvl/DIV2K/'

def fetch(url, path):
    if path.exists(): return
    tmp = path.with_suffix(path.suffix+'.part')
    with requests.get(url, stream=True, timeout=(20,180)) as r:
        r.raise_for_status()
        with tmp.open('wb') as f:
            for chunk in r.iter_content(1024*1024): f.write(chunk)
    tmp.replace(path)

def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for name, ids in [('train',range(1,301)),('valid',range(801,851))]:
        out = root/name; out.mkdir(exist_ok=True)
        wanted = {f'{i:04d}.png' for i in ids}
        url = BASE+f'DIV2K_{name}_HR.zip'
        if not all((out/n).exists() for n in wanted):
            archive = root/f'{name}.zip'; fetch(url,archive)
            with zipfile.ZipFile(archive) as z:
                for member in z.namelist():
                    n = Path(member).name
                    if n in wanted:
                        with z.open(member) as a, (out/n).open('wb') as b: shutil.copyfileobj(a,b)
            archive.unlink()
        assert set(p.name for p in out.glob('*.png')) == wanted, f'Unexpected split {name}'
        records.extend((name,p,url) for p in sorted(out.glob('*.png')))
    for name,count in [('Set5',5),('Set14',14)]:
        out=root/name; out.mkdir(exist_ok=True)
        url=f'https://huggingface.co/datasets/eugenesiow/{name}/resolve/main/data/{name}_HR.tar.gz'
        if len(list(out.glob('*.png'))) != count:
            archive=root/f'{name}.tar.gz'; fetch(url,archive)
            with tarfile.open(archive) as tar:
                for m in tar:
                    if m.isfile() and Path(m.name).suffix.lower()=='.png' and not Path(m.name).name.startswith('.'):
                        with tar.extractfile(m) as a, (out/Path(m.name).name).open('wb') as b: shutil.copyfileobj(a,b)
            archive.unlink()
        assert len(list(out.glob('*.png')))==count, name
        records.extend((name,p,url) for p in sorted(out.glob('*.png')))
    hashes=set()
    with (root/'manifest.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['split','image','width','height','sha256','source'])
        for split,p,url in records:
            with Image.open(p) as im: size=im.size; im.verify()
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            if h in hashes: raise ValueError(f'Duplicate exact: {p}')
            hashes.add(h); w.writerow([split,p.name,*size,h,url])
    print('Dataset verified: 300 train, 50 valid, 5 Set5, 14 Set14')
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,default=ROOT/'raw'); prepare(parser.parse_args().root)
