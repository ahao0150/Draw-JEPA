"""验证继承、三路梯度、在线参数实际更新与推理表征共享。"""
import json
import torch
from board import ROOT
from joint_model import JointJEPA,load_joint,sha,PARENTS
from hd_data import BASE

def audit():
    torch.set_num_threads(5)
    ck=ROOT/'models/joint/joint.pt'
    state=torch.load(ck,map_location='cpu',weights_only=True)
    train=json.loads((ck.parent/'training.json').read_text())
    assert state['step']==train['log'][-1]['step']==1600
    assert state['config']['index']==sha(BASE/'index.json')
    parents=JointJEPA(True)
    model=load_joint().requires_grad_(True)
    delta={}
    for name,path in PARENTS.items():
        assert sha(ROOT/path)==state['config']['parents'][name]
        source=torch.load(ROOT/path,map_location='cpu',weights_only=True)['weights']
        for k,x in getattr(parents,name).state_dict().items():
            assert torch.equal(x,source[k]),(name,k)
        before=dict(getattr(parents,name).named_parameters())
        after=dict(getattr(model,name).named_parameters())
        norm=sum(p.square().sum().item() for p in before.values())
        diff=sum((p-after[k]).square().sum().item() for k,p in before.items())
        delta[name]=dict(relative_l2=(diff/norm)**.5,
                         updated_tensors=sum(not torch.equal(p,after[k]) for k,p in before.items()),
                         total_tensors=len(before))
        assert diff>0
    for row in train['gradient_audit']:
        for loss in ['visual','policy','world']:
            assert min(row['norms'][loss][key] for key in ['stage4_first','stage4_deep','shared'])>0
        assert row['norms']['policy']['stage5']>0 and row['norms']['world']['stage6']>0
    # 独立 CPU 批次，检查两个任务对同一个 z 的依赖。
    torch.manual_seed(77)
    rgb=torch.rand(2,3,48,48)
    canvas=.8*rgb+.1
    z=model.encode(torch.cat([rgb,canvas]))
    target,initial=z.chunk(2)
    decision=model.decide(rgb,canvas,target,initial)
    xy=torch.tensor([[[1.5,1.5],[2.5,2.5]]]).expand(2,-1,-1)
    act=torch.tensor([2.,2.,4.,0.,2.,.2,.3,.8,.15]).expand(2,4,-1)
    sample=initial.permute(0,2,3,1)[:,[1,2],[1,2]]
    future=model.world.rollout(sample,xy,act)
    dz1=torch.autograd.grad(decision.square().mean(),z,retain_graph=True)[0]
    dz2=torch.autograd.grad(future.square().mean(),z)[0]
    assert dz1[:2].norm()>0 and dz1[2:].norm()>0 and dz2[2:].norm()>0 and dz2[:2].norm()==0
    report=dict(weights=sha(ck),delta=delta,decision_dz=dz1.norm().item(),world_dz=dz2.norm().item())
    path=ROOT/'results/joint'
    path.mkdir(parents=True,exist_ok=True)
    (path/'audit.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':audit()
