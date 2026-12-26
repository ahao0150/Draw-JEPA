"""以同一输入、同一笔数和同一渲染器对比阶段六和七。"""
from concurrent.futures import ThreadPoolExecutor
import json,time,io
import numpy as np
from PIL import Image
from board import ROOT,dump
from hd_cases import cases,OUT as HD,render
from hd_infer import prepare_hd
from eval_hd import metrics
from joint_infer import JointPainter
from joint_model import sha,PARENTS

OUT=ROOT/'results/joint'
BASE=ROOT/'results/world'
BUDGETS=(5200,21000)
def means(rows,method,n):
    return {k:round(float(np.mean([r[method][k] for r in rows if r['ops']==n])),6)
            for k in ('ssim','psnr','mae','slanted','smooth','grid')}

def run():
    records=json.loads((BASE/'sixth.json').read_text())
    old={(r['id'],r['ops']):r for r in records['rows']}
    source=json.loads((ROOT/'results/plan/fifth.json').read_text())
    hashes={(r['id'],r['ops']):r['input'] for r in source['rows']}
    ck=ROOT/'models/joint/joint.pt'
    train=json.loads((ck.parent/'training.json').read_text())
    assert train['log'][-1]['step']==1600 and train['config']['parents']=={k:sha(ROOT/p) for k,p in PARENTS.items()}
    assert records['weights']==sha(ROOT/PARENTS['world']) and records['prior']==sha(ROOT/PARENTS['policy'])
    start=time.time()
    m=JointPainter(ck)
    def score(key,n,elapsed,trace):
        before=BASE/'sixth'/str(n)/key
        after=OUT/str(n)/key
        ref=Image.open(HD/'inputs'/(key+'.png')).convert('RGB')
        row=dict(id=key,ops=n,input=hashes[key,n],seconds=elapsed,trace=trace)
        for name,path in [('sixth',before),('seventh',after)]:
            js=path.with_suffix('.json')
            doc=json.loads(js.read_text('utf8'))
            assert len(doc['strokes'])==n and doc['size']==1024
            assert doc['strokes'][0]['tool']=='fill'
            assert all(s['tool']=='air' and len(s['points'])==2 for s in doc['strokes'][1:])
            raw=render(doc)
            if name=='sixth':
                assert sha(js)==old[key,n]['sha']
                assert raw==path.with_suffix('.png').read_bytes()
            else:path.with_suffix('.png').write_bytes(raw)
            row[name]=dict(sha=sha(js),**metrics(ref,Image.open(io.BytesIO(raw)).convert('RGB')))
        print(key,n,row['sixth']['ssim'],row['seventh']['ssim'],round(time.time()-start,1),flush=True)
        after.with_suffix('.metrics.json').write_text(json.dumps(row,indent=2))
        return row
    jobs=[]
    with ThreadPoolExecutor(2) as pool:
        for r in cases():
            key=r['id']
            src=HD/'inputs'/(key+'.png')
            rgb=prepare_hd(src)
            for n in BUDGETS:
                assert sha(src)==hashes[key,n]
                if len(jobs)>=2:jobs[-2].result()
                folder=OUT/str(n)
                folder.mkdir(parents=True,exist_ok=True)
                t=time.time()
                doc=m.compose(rgb,n)
                elapsed=round(time.time()-t,2)
                dump(folder/(key+'.json'),doc)
                print('planned',key,n,elapsed,flush=True)
                jobs.append(pool.submit(score,key,n,elapsed,m.trace))
        rows=[j.result() for j in jobs]
    summary={str(n):{k:means(rows,k,n) for k in ['sixth','seventh']} for n in BUDGETS}
    result=dict(weights=sha(ck),parents=train['config']['parents'],mean=summary,rows=rows)
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2))
    print(summary,flush=True)

if __name__=='__main__':run()
