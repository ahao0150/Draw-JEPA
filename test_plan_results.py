"""重新检查落盘的三代模型和规则组，核对所有输入与操作，重算 64 个结果的图像指标。"""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from eval_hd import metrics

ROOT=Path(__file__).resolve().parent
PLAN=ROOT/'results/plan'
HD=ROOT/'results/hd'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    setup=json.loads((ROOT/'models/plan/training.json').read_text())
    assert setup['log'][-1]['step']==4000
    assert sha(ROOT/'data/hd/index.json')==setup['config']['index']
    items=json.loads((ROOT/'data/hd/index.json').read_text())
    val={r['id'] for r in items if r['split']=='val'}
    assert len(val)==8 and not val.intersection({r['id'] for r in items if r['split']=='train'})
    stats={}
    for k in ['third','fourth','rule','fifth']:
        data=json.loads((PLAN/(k+'.json')).read_text())
        for p,digest in data['hashes'].items():assert sha(ROOT/p)==digest
        assert len(data['rows'])==16
        assert {(r['id'],r['ops']) for r in data['rows']}=={(x,n) for x in val for n in [5200,21000]}
        for r in data['rows']:
            stem=PLAN/k/str(r['ops'])/r['id']
            src=HD/'inputs'/(r['id']+'.png')
            assert sha(src)==r['input'] and sha(stem.with_suffix('.json'))==r['output']
            doc=json.loads(stem.with_suffix('.json').read_text())
            assert doc['size']==1024 and len(doc['strokes'])==r['ops']
            assert doc['strokes'][0]['tool']=='fill'
            assert all(op['tool']=='air' and len(op['points'])==2 for op in doc['strokes'][1:])
            im=Image.open(stem.with_suffix('.png')).convert('RGB')
            check=metrics(Image.open(src).convert('RGB'),im)
            assert all(abs(r[key]-value)<.00001 for key,value in check.items()),(stem,check,r)
        for n in ['5200','21000']:
            for field,avg in data['mean'][n].items():
                assert abs(np.mean([a[field] for a in data['rows'] if a['ops']==int(n)])-avg)<.0000011
        stats[k]={(i['id'],i['ops']):i['ssim'] for i in data['rows']}
        print('verified',k,16,flush=True)
    reference=json.loads((HD/'metrics.json').read_text())
    better=sum(stats['fifth'][r['id'],21000]>r['stage4']['ssim'] for r in reference['images'])
    print('fifth 21000 vs fourth 42000 SSIM wins:',better,'/ 8')
    for k in ('third','fourth','rule'):
        print('matched SSIM wins vs',k,sum(stats['fifth'][i]>v for i,v in stats[k].items()),'/ 16')
if __name__=='__main__':verify()
