"""直接验证私有参数隔离、共享梯度、颜色防串扰及部署检查点更新。"""
import json,torch
from split_model import SplitJEPA,load_split,PARENTS,sha,ROOT
from train_split import orthogonalize
from split_baseline import OUT
from hd_data import BASE
from world_search import objective

def run():
    torch.set_num_threads(4)
    torch.manual_seed(916)
    path=ROOT/'models/split/split.pt'
    cfg=json.loads((path.parent/'training.json').read_text())
    assert cfg['config']['index']==sha(BASE/'index.json')
    assert cfg['config']['parents']=={k:sha(ROOT/p) for k,p in PARENTS.items()}
    assert cfg['log'][-1]['step']==1600
    init=SplitJEPA(True)
    net=load_split(path).requires_grad_(True)
    changes={}
    for k in ['visual','policy','world','project','policy_color','policy_adapter','world_project']:
        a=getattr(init,k)
        b=getattr(net,k)
        if k=='world':
            # 只比较从第六阶段继承的参数，排除新维度初始化。
            pairs=[(p,q) for name in ['encoder','kernel','probe','state.color']
                   for p,q in zip(a.get_submodule(name).parameters(),b.get_submodule(name).parameters())]
            pairs+=[(a.ink.weight[:8],b.ink.weight[:8]),(a.ink.bias[:8],b.ink.bias[:8])]
        else:pairs=list(zip(a.parameters(),b.parameters()))
        changes[k]=sum(not torch.equal(p,q) for p,q in pairs)
        assert changes[k]>0
    assert net.project[0].weight.data_ptr()!=net.world_project[0].weight.data_ptr()
    rgb=torch.rand(2,3,48,48)
    h=net.visual.predict(1-rgb)
    p=net.policy_state(h,rgb)
    z=net.world_state(h,rgb)
    assert p.shape==(2,8,48,48) and z.shape==(2,12,48,48)
    choice=net.decide(*rgb.chunk(2),*p.chunk(2))
    xy=torch.rand(2,100,2)*48
    px=xy.long()
    start=z.permute(0,2,3,1)[torch.arange(2)[:,None],px[...,1],px[...,0]]
    act=torch.tensor([22.,22.,20.,-5.,11.,.3,.3,.2,.7]).expand(2,16,9)
    future=net.world.rollout(start,xy,act)
    leaves=[h,net.project[0].weight,net.policy_color.skip.weight,net.world_project[0].weight,net.world.encoder.skip.weight]
    norms={}
    for name,y,expected in [('policy',choice,[1,1,1,0,0]),('world',future,[1,0,0,1,1])]:
        g=torch.autograd.grad(y.square().mean(),leaves,allow_unused=True,retain_graph=True)
        norms[name]=[float(v.norm()) if v is not None else 0. for v in g]
        assert [int(v>0) for v in norms[name]]==expected
    # 只改动上下文，连续推演后颜色应完全不变，但搜索代价应改变。
    perturbed=start.clone()
    perturbed[...,8:]+=torch.randn_like(perturbed[...,8:])*.15
    alternative=net.world.rollout(perturbed,xy,act)
    delta=float((net.world.probe(future)-net.world.probe(alternative)).abs().max().detach())
    assert delta==0
    with torch.no_grad():
        model=net.world
        assert (model.state.context.weight-.6*torch.eye(4)).norm()<=.18001
        # 压力测试，每一步都覆盖同一区域。对比初始上下文扰动是否被放大。
        initial_norm=(start[...,8:]-perturbed[...,8:]).norm(dim=-1).clamp_min(1.e-6)
        propagated=(future[...,8:]-alternative[...,8:]).norm(dim=-1)
        ratio=propagated/initial_norm[:,None]
        assert float(ratio.max())<1.05 and float(future[...,8:].abs().max())<1.
        # 搜索实际采用的实心比例覆盖区间。
        t=torch.linspace(0,.999,200)
        pts=torch.stack([t,torch.zeros_like(t)],-1)[None]
        actions=torch.zeros(80,9)
        actions[:,2]=actions[:,4]=1
        actions[:,5]=torch.linspace(.02,.84,80)
        gates=model.effect(pts,actions)
        jac=torch.eye(4)+gates.unsqueeze(-1)*model.state.context.weight
        amplification=float(torch.linalg.matrix_norm(jac,ord=2).max())
        assert amplification<1.05
        goal=z.flip(0).permute(0,2,3,1)[torch.arange(2)[:,None],px[...,1],px[...,0]]
        gate=model.effect(xy[:,None],act).squeeze(-1)
        weights=torch.ones((2,100))
        args=goal,gate,weights,torch.linalg.pinv(model.ink.weight)
        gain,color=objective(model,start[:,None],*args)
        alt,_=objective(model,perturbed[:,None],*args)
        assert (gain-alt).abs().max()>0
        result=model.step(start[:,None,None],gate[:,None,:,:,None],color)
        direct=((goal-start).square().sum((-1,-2))[:,None,None]-(goal[:,None,None]-result).square().sum((-1,-2)))
        assert torch.allclose(gain,direct,atol=4e-5,rtol=3e-5)
        a=torch.randn(256)
        b=-.7*a+torch.randn(256)
        u,v,cos,new_cos=orthogonalize(a,b)
        assert cos<0 and new_cos>=0
    report=dict(sha=sha(path),updated_tensors=changes,grad_norms=norms,color_leakage=delta,
                max_context_ratio_16=float(ratio.max()),max_local_amplification=amplification,
                min_gate=float(gates.min()),max_gate=float(gates.max()),
                search_sensitivity=float((gain-alt).abs().max()),score_error=float((gain-direct).abs().max()))
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'audit.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':run()
