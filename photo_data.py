"""仅下载公开数据。固定来源列表，按原图划分，训练裁块在划分之后产生。"""
import io,re,json,hashlib,threading,random,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import requests

BASE=Path(__file__).resolve().parent/'data'/'photo'
thread=threading.local()

def catalog():
    s=requests.get('https://raw.githubusercontent.com/unitedstates/congress-legislators/main/legislators-current.yaml',timeout=30)
    s.raise_for_status()
    ids=sorted(set(re.findall(r'bioguide: ([A-Z]\d{6})',s.text)))
    random.Random(913).shuffle(ids)
    urls=[('face_'+v,'https://raw.githubusercontent.com/unitedstates/images/gh-pages/congress/450x550/'+v+'.jpg') for v in ids]
    nums=list(range(1000))
    random.Random(124).shuffle(nums)
    urls.extend((f'fur_{i:04d}',f'https://huggingface.co/datasets/debugdll/DataCat1k/resolve/main/cat_{i:04d}.jpg') for i in nums[:320])
    return urls

def get(entry):
    key,url=entry
    dst=BASE/'cache'/(key+'.png')
    if not hasattr(thread,'s'):thread.s=requests.Session()
    try:
        if not dst.exists():
            r=thread.s.get(url,timeout=(8,20))
            r.raise_for_status()
            img=ImageOps.exif_transpose(Image.open(io.BytesIO(r.content))).convert('RGB')
            if min(img.size)<220 or max(img.size)/min(img.size)>2.4:return
            center=(.5,.21) if key.startswith('face') else (.5,.5)
            img=ImageOps.fit(img,(320,320),method=Image.Resampling.LANCZOS,centering=center)
            img.save(dst,compress_level=1)
        im=Image.open(dst).convert('L').resize((17,16))
        a=np.asarray(im)
        if a.std()<12:return
        h=int.from_bytes(np.packbits(a[:,1:]>a[:,:-1]).tobytes(),'big')
        return dict(id=key,url=url,sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),fingerprint=hex(h))
    except Exception as e:
        if '404' not in str(e):print(key,str(e)[:88],flush=True)
        return None

def run():
    (BASE/'cache').mkdir(exist_ok=True,parents=True)
    index=BASE/'index.json'
    if index.exists():
        rows=json.loads(index.read_text('utf8'))
        with ThreadPoolExecutor(8) as ex:
            for r,new in zip(rows,ex.map(get,[(r['id'],r['url']) for r in rows])):
                if not new or new['sha256']!=r['sha256']:raise RuntimeError(r['id'])
        print('Verified',len(rows));return
    source=BASE/'urls.json'
    if not source.exists():source.write_text(json.dumps(catalog()))
    urls=json.loads(source.read_text())
    print('Candidates',len(urls),flush=True)
    random.Random(9898).shuffle(urls)
    rows=[];hashes=[]
    with ThreadPoolExecutor(10) as ex:
        for i,r in enumerate(ex.map(get,urls)):
            if i%50==0:print(i,len(rows),flush=True)
            if not r:continue
            h=int(r['fingerprint'],16)
            if any((h^k).bit_count()<32 for k in hashes):continue
            hashes.append(h);rows.append(r)
    selected=[]
    for group,cap in [('face',432),('fur',240)]:
        pool=[r for r in rows if r['id'].startswith(group)]
        print(group,len(pool))
        for i,r in enumerate(pool[:cap+12]):
            r.update(split='val' if i<8 else 'dev' if i<12 else 'train',kind=group)
            selected.append(r)
    if len(selected)>300:index.write_text(json.dumps(selected,indent=1),'utf8')
if __name__=='__main__':run()
