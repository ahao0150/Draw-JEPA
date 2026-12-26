"""核查各档母图哈希、实际笔数、模型文件、评分与第六阶段基准一致性。"""
import json
from PIL import Image
import numpy as np
from joint_bench import OUT,BASE,HD,BUDGETS
from joint_model import ROOT,sha
from eval_hd import metrics

def run():
    report=json.loads((OUT/'metrics.json').read_text())
    assert report['weights']==sha(ROOT/'models/joint/joint.pt')
    record=json.loads((BASE/'sixth.json').read_text())
    baseline={(r['id'],r['ops']):r for r in record['rows']}
    assert len(report['rows'])==len(baseline)==16
    assert set(baseline)=={(r['id'],r['ops']) for r in report['rows']}
    for row in report['rows']:
        key,n=row['id'],row['ops']
        src=HD/'inputs'/(key+'.png')
        assert sha(src)==row['input']
        assert len(row['trace'])==9
        assert all(layer['horizon']==4 and layer['beam']==4 for layer in row['trace'])
        for name,folder in [('sixth',BASE/'sixth'),('seventh',OUT)]:
            p=folder/str(n)/key
            assert sha(p.with_suffix('.json'))==row[name]['sha']
            doc=json.loads(p.with_suffix('.json').read_text())
            assert doc['size']==1024 and len(doc['strokes'])==n
            assert doc['strokes'][0]['tool']=='fill'
            assert all(s['tool']=='air' for s in doc['strokes'][1:])
            assert doc['engine']==('world' if name=='sixth' else 'joint')
            img=Image.open(p.with_suffix('.png')).convert('RGB')
            values=metrics(Image.open(src).convert('RGB'),img)
            for k,v in values.items():
                assert abs(row[name][k]-v)<1e-5
                if name=='sixth':assert abs(baseline[key,n][k]-v)<1e-5
    for n in BUDGETS:
        sub=[r for r in report['rows'] if r['ops']==n]
        assert len(sub)==8
        for name in ['sixth','seventh']:
            for field,v in report['mean'][str(n)][name].items():
                assert abs(v-np.mean([r[name][field] for r in sub]))<.0000011
        diff=np.array([r['seventh']['ssim']-r['sixth']['ssim'] for r in sub])
        print(n,'paired SSIM change',diff.mean(),'range',diff.min(),diff.max(),'wins',int((diff>0).sum()),'out of 8')
    print('OK: 32 replays; matching files, draw counts, actions, resolution, hashes and metrics')
if __name__=='__main__':run()
