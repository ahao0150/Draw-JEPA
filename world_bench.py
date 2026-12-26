"""复核第五阶段实际操作文件与输入哈希，固定 1024 和同笔数，比较世界模型和贪心选择。"""
from concurrent.futures import ThreadPoolExecutor
import hashlib,io,time,json
import numpy as np
from PIL import Image
from board import ROOT,dump
from hd_cases import cases,OUT as HD,render
from hd_infer import prepare_hd
from world_infer import WorldPainter
from plan_bench import sha,OUT as PLAN
from eval_hd import metrics

OUT=ROOT/'results/world'
def run():
    parent=json.loads((PLAN/'fifth.json').read_text())
    assert sha(ROOT/'models/plan/plan.pt')==parent['hashes']['models/plan/plan.pt']
    old={(r['id'],r['ops']):r for r in parent['rows']}
    digest=sha(ROOT/'models/world/world.pt')
    start=time.time()
    m=WorldPainter()
    def score(sub,key,budget,trace):
        path=sub/(key+'.json')
        d=json.loads(path.read_text('utf8'))
        assert d['size']==1024 and len(d['strokes'])==budget
        assert d['strokes'][0]['tool']=='fill'
        assert all(s['tool']=='air' and len(s['points'])==2 for s in d['strokes'][1:])
        data=render(d)
        path.with_suffix('.png').write_bytes(data)
        pred=Image.open(io.BytesIO(data)).convert('RGB')
        ref=Image.open(HD/'inputs'/(key+'.png')).convert('RGB')
        row=dict(id=key,ops=budget,sha=sha(path),trace=trace,**metrics(ref,pred))
        (sub/(key+'.metrics.json')).write_text(json.dumps(row,indent=2))
        print(sub.parent.name,key,budget,row['ssim'],old[key,budget]['ssim'],round(time.time()-start,1),flush=True)
        return row
    for tag,beam,budgets in [('sixth',4,[5200,21000]),('greedy',1,[5200])]:
        m.beam=beam
        jobs=[]
        with ThreadPoolExecutor(2) as pool:
            for r in cases():
                key=r['id']
                src=HD/'inputs'/(key+'.png')
                rgb=prepare_hd(src)
                for n in budgets:
                    baseline=old[key,n]
                    assert sha(src)==baseline['input']
                    assert sha(PLAN/'fifth'/str(n)/(key+'.json'))==baseline['output']
                    if len(jobs)>=2:jobs[-2].result()
                    sub=OUT/tag/str(n)
                    sub.mkdir(exist_ok=True,parents=True)
                    doc=m.compose(rgb,n)
                    dump(sub/(key+'.json'),doc)
                    jobs.append(pool.submit(score,sub,key,n,m.trace))
            rows=[job.result() for job in jobs]
        means={str(n):{k:round(float(np.mean([r[k] for r in rows if r['ops']==n])),6)
                      for k in ('ssim','psnr','mae','slanted','smooth','grid')} for n in budgets}
        result=dict(mean=means,weights=digest,prior=parent['hashes']['models/plan/plan.pt'],beam=beam,rows=rows)
        (OUT/(tag+'.json')).write_text(json.dumps(result,indent=2))
        print(means,flush=True)
if __name__=='__main__':run()
