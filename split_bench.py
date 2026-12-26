"""固定分辨率、真实绘制笔数、输入文件、搜索配置和评价标准。"""
from concurrent.futures import ThreadPoolExecutor
import argparse,csv,json,time
import numpy as np
from board import ROOT,dump
from hd_cases import cases,OUT as HD
from hd_infer import prepare_hd
from split_infer import SplitPainter
from split_model import sha,PARENTS
from split_baseline import OUT,STAGES,BUDGETS,replay

def aggregate():
    rows=json.loads((OUT/'baseline.json').read_text())
    assert {(r['id'],r['ops']) for r in rows}=={(r['id'],n) for r in cases() for n in BUDGETS}
    assert len(rows)==16
    keys=['ssim','psnr','mae','slanted','smooth','grid']
    for r in rows:
        p=OUT/str(r['ops'])/r['id']
        new=json.loads(p.with_suffix('.metrics.json').read_text())
        assert new['input']==r['input'] and new['ops']==r['ops'] and new['weights']==sha(ROOT/'models/split/split.pt')
        assert new['eighth']['sha']==sha(p.with_suffix('.json'))
        r.update(new)
    with (OUT/'pairs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','ops']+[f'{k}_{s}' for k in keys for s in ['VI','VII','VIII','VIII_minus_VI','VIII_minus_VII']])
        for r in rows:
            fields=[]
            for k in keys:
                a,b,c=[r[s][k] for s in STAGES]
                fields.extend([a,b,c,round(c-a,6),round(c-b,6)])
            w.writerow([r['id'],r['ops'],*fields])
    means={};wins={}
    for n in BUDGETS:
        sub=[r for r in rows if r['ops']==n]
        means[n]={s:{k:round(float(np.mean([r[s][k] for r in sub])),6) for k in keys} for s in STAGES}
        wins[n]={s:sum(r['eighth']['ssim']>r[s]['ssim'] for r in sub) for s in STAGES[:2]}
    report=dict(weights=sha(ROOT/'models/split/split.pt'),mean=means,ssim_wins=wins,rows=rows)
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2))
    print(means,wins,flush=True)

def run():
    ck=ROOT/'models/split/split.pt'
    train=json.loads((ck.parent/'training.json').read_text())
    assert train['log'][-1]['step']==1600 and train['config']['parents']=={k:sha(ROOT/p) for k,p in PARENTS.items()}
    digest=sha(ck)
    hashes={(r['id'],r['ops']):r['input'] for r in json.loads((ROOT/'results/joint/metrics.json').read_text())['rows']}
    start=time.time()
    m=SplitPainter(ck)
    def score(key,n,elapsed,trace):
        path=OUT/str(n)/(key+'.json')
        result=replay(path,key,n,True)
        row=dict(id=key,ops=n,input=hashes[key,n],weights=digest,seconds=elapsed,trace=trace,eighth=result)
        path.with_suffix('.metrics.json').write_text(json.dumps(row,indent=2))
        print('rendered',key,n,result['ssim'],round(time.time()-start,2),flush=True)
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
                folder.mkdir(exist_ok=True,parents=True)
                t=time.time()
                doc=m.compose(rgb,n)
                elapsed=round(time.time()-t,2)
                dump(folder/(key+'.json'),doc)
                print('planned',key,n,elapsed,flush=True)
                jobs.append(pool.submit(score,key,n,elapsed,m.trace))
        for j in jobs:j.result()
    aggregate()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--aggregate',action='store_true')
    if p.parse_args().aggregate:aggregate()
    else:run()
