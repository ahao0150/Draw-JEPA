"""重新检查所有 48 组画板数据、比较表、输入哈希和逐图量化结果。"""
import json,csv
import numpy as np
from PIL import Image
from split_baseline import OUT,V6,V7,HD,STAGES,BUDGETS,ROOT
from split_model import sha
from eval_hd import metrics

def run():
    report=json.loads((OUT/'metrics.json').read_text())
    assert sha(ROOT/'models/split/split.pt')==report['weights']==json.loads((OUT/'audit.json').read_text())['sha']
    parents=json.loads((V7/'metrics.json').read_text())
    frozen={(r['id'],r['ops']):r for r in parents['rows']}
    keys={(r['id'],r['ops']) for r in report['rows']}
    assert len(keys)==16 and keys==set(frozen)
    pairs=list(csv.DictReader((OUT/'pairs.csv').read_text('utf-8-sig').splitlines()))
    assert len(pairs)==16
    folders=dict(sixth=V6/'sixth',seventh=V7,eighth=OUT)
    engines=dict(sixth='world',seventh='joint',eighth='split')
    for r,table in zip(report['rows'],pairs):
        key,n=r['id'],r['ops']
        assert table['id']==key and int(table['ops'])==n
        assert len(r['trace'])==9 and all(t['horizon']==t['beam']==4 for t in r['trace'])
        prior=frozen[key,n]
        src=HD/'inputs'/(key+'.png')
        assert sha(src)==r['input']==prior['input']
        ref=Image.open(src).convert('RGB')
        for tag,v in zip(STAGES,['VI','VII','VIII']):
            path=folders[tag]/str(n)/key
            js=path.with_suffix('.json')
            assert sha(js)==r[tag]['sha']
            if tag!='eighth':assert sha(js)==prior[tag]['sha']
            doc=json.loads(js.read_text())
            assert doc['engine']==engines[tag] and doc['size']==1024
            assert len(doc['strokes'])==n and doc['strokes'][0]['tool']=='fill'
            assert all(s['tool']=='air' and len(s['points'])==2 for s in doc['strokes'][1:])
            rendered=Image.open(path.with_suffix('.png')).convert('RGB')
            for k,val in metrics(ref,rendered).items():
                assert abs(val-r[tag][k])<1e-5 and float(table[k+'_'+v])==r[tag][k]
    for n in BUDGETS:
        sub=[r for r in report['rows'] if r['ops']==n]
        assert len(sub)==8
        for tag in STAGES:
            for k,avg in report['mean'][str(n)][tag].items():
                assert abs(avg-np.mean([r[tag][k] for r in sub]))<1e-6
        for tag in STAGES[:2]:
            delta=np.array([r['eighth']['ssim']-r[tag]['ssim'] for r in sub])
            assert int((delta>0).sum())==report['ssim_wins'][str(n)][tag]
            print(n,tag,'delta mean/min/max',delta.mean(),delta.min(),delta.max(),'wins',int((delta>0).sum()))
    print('OK: 48 replays; all sizes, actions, SHA-256, metrics, means and paired CSV verified')
if __name__=='__main__':run()
