"""同图、同笔数、同画布和同渲染器。重算三、四阶段的 1024 适配基线。"""
import argparse,hashlib,json,time,io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np
import torch
from hd_infer import HDPainter,prepare_hd,compose_hd
from hd_cases import OUT as PREV,cases,render
from eval_hd import metrics
from board import ROOT,dump
from photo_model import PhotoJEPA
from train_photo import avg

OUT=ROOT/'results/plan'
BUDGETS=(5200,21000)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

class Adapted:
    def __init__(self):
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.net=PhotoJEPA()
        self.net.load_state_dict(torch.load(ROOT/'models/photo/photo.pt',map_location='cpu',weights_only=True)['weights'])
        self.net.to(self.device,memory_format=torch.channels_last).eval()

    @torch.inference_mode()
    def fields(self,rgb):
        y=self.net(torch.from_numpy(1-rgb.astype('float32')/255).permute(2,0,1)[None].to(self.device))
        assert y.shape==(1,12,1024,1024)
        structure=avg((y[:,1:3]*2-1)*y[:,:1],7)/(.02+avg(y[:,:1],7))
        coherence=torch.linalg.vector_norm(structure,dim=1,keepdim=True).clamp(0,1)
        soft=(1-avg(y[:,11:12],5)).square()*(1-.7*coherence)
        return torch.cat([y,(structure+1)/2,coherence,soft],1)[0].cpu().numpy()

def evaluate_doc(tag,key,src,n,doc):
    directory=OUT/tag/str(n)
    directory.mkdir(exist_ok=True,parents=True)
    path=directory/(key+'.json')
    dump(path,doc)
    del doc
    saved=json.loads(path.read_text('utf8'))
    assert saved['size']==1024 and len(saved['strokes'])==n
    assert saved['strokes'][0]['tool']=='fill'
    assert all(s['tool']=='air' and len(s['points'])==2 for s in saved['strokes'][1:])
    png=render(saved)
    path.with_suffix('.png').write_bytes(png)
    im=Image.open(io.BytesIO(png)).convert('RGB')
    ref=Image.open(src).convert('RGB')
    row=dict(id=key,input=sha(src),ops=n,bytes=path.stat().st_size,output=sha(path),**metrics(ref,im))
    print(tag,key,n,row['ssim'],row['psnr'],flush=True)
    return row

def run(tag):
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    weights=json.loads((PREV/'metrics.json').read_text())['hashes']
    for path,digest in weights.items():assert sha(ROOT/path)==digest
    if tag=='third':net=Adapted()
    elif tag=='fourth':net=HDPainter()
    else:
        from plan_infer import PlanPainter
        if tag=='rule':
            net=PlanPainter(None)
        else:
            net=PlanPainter()
            assert net.step==4000
            weights['models/plan/plan.pt']=sha(ROOT/'models/plan/plan.pt')
    start=time.time()
    jobs=[]
    with ThreadPoolExecutor(2) as pool:
        for r in cases():
            key=r['id']
            src=PREV/'inputs'/(key+'.png')
            rgb=prepare_hd(src)
            if tag in ['third','fourth']:fields=net.fields(rgb)
            for n in BUDGETS:
                if len(jobs)>=3:jobs[-3].result()
                if tag in ['third','fourth']:doc=compose_hd(rgb,fields,n)
                else:doc=net.compose(rgb,n,ablation=tag=='rule')
                jobs.append(pool.submit(evaluate_doc,tag,key,src,n,doc))
        rows=[job.result() for job in jobs]
    summary={str(n):{k:round(float(np.mean([r[k] for r in rows if r['ops']==n])),6)
                      for k in ('ssim','psnr','mae','slanted','smooth','grid','bytes')} for n in BUDGETS}
    (OUT/(tag+'.json')).write_text(json.dumps(dict(mean=summary,rows=rows,hashes=weights),indent=2),'utf8')
    print(tag,summary,'seconds',time.time()-start,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',choices=['third','fourth','fifth','rule'])
    run(p.parse_args().tag)
