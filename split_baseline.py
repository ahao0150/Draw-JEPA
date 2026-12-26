"""从六、七阶段保存的独立笔序重新渲染并复算全部基准。"""
from concurrent.futures import ThreadPoolExecutor
import io,json
from PIL import Image
from board import ROOT
from joint_model import sha
from hd_cases import render,OUT as HD
from eval_hd import metrics
OUT=ROOT/'results/split'
V6=ROOT/'results/world'
V7=ROOT/'results/joint'
STAGES=('sixth','seventh','eighth')
BUDGETS=(5200,21000)

def replay(path,key,n,save=False):
    doc=json.loads(path.read_text('utf8'))
    assert len(doc['strokes'])==n and doc['size']==1024
    assert doc['strokes'][0]['tool']=='fill'
    assert all(s['tool']=='air' and len(s['points'])==2 for s in doc['strokes'][1:])
    raw=render(doc)
    if save:path.with_suffix('.png').write_bytes(raw)
    else:assert raw==path.with_suffix('.png').read_bytes()
    ref=Image.open(HD/'inputs'/(key+'.png')).convert('RGB')
    return dict(sha=sha(path),**metrics(ref,Image.open(io.BytesIO(raw)).convert('RGB')))

def baseline():
    OUT.mkdir(exist_ok=True,parents=True)
    prev=json.loads((V7/'metrics.json').read_text())
    assert prev['weights']==sha(ROOT/'models/joint/joint.pt')
    assert prev['parents']['policy']==sha(ROOT/'models/plan/plan.pt')
    assert prev['parents']['world']==sha(ROOT/'models/world/world.pt')
    def verify(row):
        key,n=row['id'],row['ops']
        assert row['input']==sha(HD/'inputs'/(key+'.png'))
        result=dict(id=key,ops=n,input=row['input'])
        for engine,folder in [('sixth',V6/'sixth'),('seventh',V7)]:
            d=replay(folder/str(n)/(key+'.json'),key,n)
            assert d['sha']==row[engine]['sha']
            assert all(abs(d[k]-row[engine][k])<.00001 for k in d if k!='sha')
            result[engine]=d
        print(key,n,result['sixth']['ssim'],result['seventh']['ssim'],flush=True)
        return result
    with ThreadPoolExecutor(2) as pool:
        rows=list(pool.map(verify,prev['rows']))
    (OUT/'baseline.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':baseline()
