"""校验模型与验证文件，核实动作干预、隐空间递推和束搜索的解析评分。"""
import hashlib,json,unittest
from pathlib import Path
from PIL import Image
import torch,numpy as np
from board import ROOT
from world_model import load_world
from world_search import objective
from eval_hd import metrics
from hd_cases import OUT as HD

OUT=ROOT/'results/world'
PLAN=ROOT/'results/plan'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

class WorldChecks(unittest.TestCase):
    def test_intervention(self):
        model=load_world()
        torch.manual_seed(44)
        xy=torch.rand(2,128,2)*10
        z=model.encoder(torch.rand(2,128,3))
        act=torch.tensor([5.,5.,6.,-1.,3.,.25,.85,.4,.1]).expand(2,16,9).clone()
        act[1,3,6:]=.02
        z[1]=z[0];xy[1]=xy[0]
        # 预测过程中不允许重新编码画布，也不允许调用颜色读出头。
        def forbidden(*_):raise AssertionError('future encoded or decoded')
        model.probe.forward=forbidden
        model.encoder.forward=forbidden
        y=model.rollout(z,xy,act)
        self.assertTrue(torch.allclose(y[0,:3],y[1,:3]))
        self.assertGreater(float((y[0,3]-y[1,3]).abs().mean()),.01)
        self.assertGreater(float((y[0,5]-y[1,5]).abs().mean()),1e-4)
        act[:,:,:2]+=1000
        self.assertTrue(torch.allclose(model.rollout(z,xy,act),z[:,None]))

    def test_objective(self):
        m=load_world()
        torch.manual_seed(620)
        z=m.encoder(torch.rand(7,4,41,3))
        goal=m.encoder(torch.rand(7,41,3))
        gate=torch.rand(7,20,41)
        weight=torch.rand(7,41)
        gain,colors=objective(m,z,goal,gate,weight,torch.linalg.pinv(m.ink.weight))
        future=m.step(z[:,:,None],gate[:,None,:,:,None],colors)
        delta=(goal[:,None,None]-z[:,:,None]).square()-(goal[:,None,None]-future).square()
        direct=(delta*weight[:,None,None,:,None]).sum((-1,-2))
        self.assertTrue(torch.allclose(direct,gain,atol=4e-5,rtol=3e-5))

    def test_results(self):
        fifth=json.loads((PLAN/'fifth.json').read_text())
        old={(r['id'],r['ops']):r for r in fifth['rows']}
        cfg=json.loads((ROOT/'models/world/training.json').read_text())
        self.assertEqual(cfg['log'][-1]['step'],4800)
        self.assertEqual(sha(ROOT/'data/hd/index.json'),cfg['config']['index'])
        summary={}
        for tag in ['sixth','greedy']:
            record=json.loads((OUT/(tag+'.json')).read_text())
            self.assertEqual(sha(ROOT/'models/world/world.pt'),record['weights'])
            self.assertEqual(sha(ROOT/'models/plan/plan.pt'),record['prior'])
            check_rows={}
            for row in record['rows']:
                key,n=row['id'],row['ops']
                base=old[key,n]
                src=HD/'inputs'/(key+'.png')
                self.assertEqual(sha(src),base['input'])
                stats=check_rows.setdefault(n,[])
                for root,name,digest in [(PLAN,'fifth',base['output']),(OUT,tag,row['sha'])]:
                    p=root/name/str(n)/key
                    self.assertEqual(sha(p.with_suffix('.json')),digest)
                    doc=json.loads(p.with_suffix('.json').read_text())
                    self.assertEqual(doc['size'],1024)
                    self.assertEqual(len(doc['strokes']),n)
                    self.assertEqual(doc['strokes'][0]['tool'],'fill')
                    self.assertTrue(all(s['tool']=='air' and len(s['points'])==2 for s in doc['strokes'][1:]))
                    if tag=='greedy' and name=='fifth':continue
                    result=metrics(Image.open(src).convert('RGB'),Image.open(p.with_suffix('.png')).convert('RGB'))
                    for k,v in result.items():
                        self.assertAlmostEqual(v,(row if name==tag else base)[k],places=5)
                stats.append(row)
            for n,rows in check_rows.items():
                self.assertEqual(len({r['id'] for r in rows}),8)
                for field,v in record['mean'][str(n)].items():
                    self.assertLess(abs(v-np.mean([r[field] for r in rows])),1e-6)
                counts={k:sum(t[k] for r in rows for t in r['trace']) for k in ['groups','changed_first','strokes','moved','reshaped']}
                counts['ssim_wins_against_fifth']=sum(r['ssim']>old[r['id'],n]['ssim'] for r in rows)
                summary[f'{tag}-{n}']=counts
                print(tag,n,counts,flush=True)
        (OUT/'decisions.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':unittest.main(verbosity=2)
