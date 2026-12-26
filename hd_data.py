"""原图采集、去重和固定划分。第三阶段验证图只用作旧样本复测。"""
import io,random,hashlib,json,threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests,numpy as np
from PIL import Image,ImageOps
from photo_data import BASE as PREV
BASE=PREV.parent/'hd'
local=threading.local()

def fingerprint(im):
    a=np.asarray(im.convert('L').resize((17,16)))
    return int.from_bytes(np.packbits(a[:,1:]>a[:,:-1]).tobytes(),'big')

def fetch(entry):
    key,url=entry
    dest=BASE/'cache'/(key+'.jpg')
    try:
        if not dest.exists():
            if not hasattr(local,'session'):local.session=requests.Session()
            res=local.session.get(url,timeout=(8,22))
            res.raise_for_status()
            if len(res.content)>18_000_000:return
            data=res.content
        else:data=dest.read_bytes()
        with Image.open(io.BytesIO(data)) as src:
            if src.width*src.height>32_000_000 or min(src.size)<400:return
            im=ImageOps.exif_transpose(src).convert('RGB')
        if not dest.exists():dest.write_bytes(data)
        kind=key.split('_')[0]
        small=ImageOps.fit(im,(320,320),method=Image.Resampling.LANCZOS,centering=(.5,.21 if kind=='face' else .5))
        return dict(id=key,kind=kind,url=url,size=im.size,sha256=hashlib.sha256(data).hexdigest(),fingerprint=hex(fingerprint(small)))
    except Exception:return None

def download():
    (BASE/'cache').mkdir(parents=True,exist_ok=True)
    path=BASE/'index.json'
    if path.exists():
        rows=json.loads(path.read_text())
        todo=[r for r in rows if r['src']=='original']
        cached=[r for r in rows if r['src']=='stage3']
        from photo_data import get as fetch_small
        (PREV/'cache').mkdir(parents=True,exist_ok=True)
        with ThreadPoolExecutor(8) as pool:
            for r,z in zip(cached,pool.map(fetch_small,[(r['id'],r['url']) for r in cached])):
                if not z or z['sha256']!=r['sha256']:raise ValueError(r['id'])
            for r,z in zip(todo,pool.map(fetch,[(r['id'],r['url']) for r in todo])):
                if not z or z['sha256']!=r['sha256']:raise ValueError(r['id'])
        print('Verified',len(todo)+len(cached))
        return
    old=json.loads((PREV/'index.json').read_text())
    oldids={r['id'] for r in old}
    links=dict(json.loads((PREV/'urls.json').read_text()))
    extra=[(k,v) for k,v in links.items() if k.startswith('face') and k not in oldids]
    extra+=[(f'fur_{i:04d}',f'https://huggingface.co/datasets/debugdll/DataCat1k/resolve/main/cat_{i:04d}.jpg') for i in range(1000) if f'fur_{i:04d}' not in links]
    random.Random(4321).shuffle(extra)
    first=[(r['id'],r['url']) for r in old if r['split']=='val']
    refresh=[(r['id'],r['url']) for r in old if r['split']=='train']
    random.Random(218).shuffle(refresh)
    todo=first+extra[:540]+refresh[:240]
    todo=[(k,v.replace('450x550','original')) for k,v in todo]
    with ThreadPoolExecutor(12) as pool, (BASE/'candidates.jsonl').open('w') as stream:
        for i,r in enumerate(pool.map(fetch,todo)):
            if r:print(json.dumps(r),file=stream,flush=True)
            if i%50==0:print(i,len(todo),flush=True)
    print('Finished',flush=True)

def original(r):
    if r['src']=='original':
        return BASE/'cache'/(r['id']+'.jpg')
    return PREV/'cache'/(r['id']+'.png')

def image(r):
    with Image.open(original(r)) as im:
        im=ImageOps.exif_transpose(im).convert('RGB')
        return ImageOps.fit(im,(1024,1024),method=Image.Resampling.LANCZOS,centering=(.5,.21 if r['kind']=='face' else .5))
if __name__=='__main__':download()
