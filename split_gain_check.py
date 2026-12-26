"""在与第五阶段完全相同的 384 个窗口中比较候选排序。仅检查局部决策分支。"""
import json
import torch
import numpy as np
from PIL import Image
from plan_model import kernels,GainJEPA,label_gain,features
from hd_cases import cases,OUT as HD
from board import ROOT
from split_model import load_split
from split_baseline import OUT

@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    torch.manual_seed(706)
    # 复用原检验的随机数顺序，包括初始公式检验与网络实例化。
    torch.rand(1,3,15,15);torch.rand(1,3,15,15)
    old=GainJEPA().eval()
    old.load_state_dict(torch.load(ROOT/'models/plan/plan.pt',map_location='cpu',weights_only=True)['weights'])
    windows=[torch.randint(977,(48,2)).tolist() for _ in cases()]
    net=load_split()
    w=kernels('cpu')
    which={'sixth':[],'eighth':[],'eighth_without_adapter':[]}
    for r,xy in zip(cases(),windows):
        def load(directory):
            rgb=torch.from_numpy(np.array(Image.open(directory/(r['id']+'.png')).convert('RGB'),dtype='float32')/255).permute(2,0,1)
            return torch.stack([rgb[:,y:y+48,x:x+48] for x,y in xy])
        ref,canvas=load(HD/'inputs'),load(ROOT/'results/plan/fourth/5200')
        y=label_gain(ref,canvas,w).flatten(1).expm1()
        target,state=net.encode(torch.cat([ref,canvas]))[0].chunk(2)
        x=features(ref,canvas)
        pred={'sixth':old(x),'eighth':net.decide(ref,canvas,target,state),'eighth_without_adapter':net.policy(x)}
        for k,scores in pred.items():
            choice=scores[:,:,7:-7,7:-7].flatten(1).argmax(1,keepdim=True)
            which[k].extend((y.gather(1,choice).flatten()/y.amax(1)).tolist())
    res={k:float(np.mean(v)) for k,v in which.items()}
    original=json.loads((ROOT/'results/plan/gain.json').read_text())
    assert abs(res['sixth']-original['selected_fraction'])<1e-5
    res['seventh']=json.loads((ROOT/'results/joint/gain.json').read_text())['mean']['seventh']
    print(res)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'gain.json').write_text(json.dumps(dict(windows=len(which['sixth']),mean=res),indent=2))
if __name__=='__main__':run()
