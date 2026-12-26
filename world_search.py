"""在局部画布的隐空间搜索动作序列，不调用真实渲染器。"""
import numpy as np
import torch
from torch.nn import functional as F
VARIANTS=5

def cluster(shapes,h):
    # Morton 空间分组，让相邻笔触一起推演。每个簇决定 h 笔的顺序和选型。
    px=shapes[:,:2].astype('int64')
    def split(a):
        return sum(((a>>i)&1)<<(2*i) for i in range(10))
    return np.argsort(split(px[:,0])+2*split(px[:,1]),kind='stable')

def alternatives(base):
    """每处候选提供三种长宽组合和两种沿法线移动的替代落点。"""
    long=base.clone()
    long[...,2:4]*=1.24
    long[...,4]=(long[...,4]*.67).clamp_min(.80)
    long[...,5]=.32
    wide=base.clone()
    wide[...,2:4]*=.79
    wide[...,4]=torch.minimum(wide[...,4]*1.32,wide[...,2:4].norm(dim=-1))
    wide[...,5]=.07
    normal=torch.stack([-base[...,3],base[...,2]],-1)
    offset=normal*(.38*base[...,4:5]/normal.norm(dim=-1,keepdim=True))
    left,right=base.clone(),base.clone()
    left[...,:2]=(base[...,:2]+offset).clamp(.25,1023.75)
    right[...,:2]=(base[...,:2]-offset).clamp(.25,1023.75)
    return torch.stack([base,long,wide,left,right],dim=2).flatten(1,2)

def sample_points(cand):
    # 在各自椭圆的主轴坐标内采样并对采样密度作修正。
    axis=torch.linspace(-.84,.84,5,device=cand.device)
    u,v=torch.meshgrid(axis,axis,indexing='ij')
    valid=u*u+v*v<1
    u,v=u[valid],v[valid]
    vec=cand[...,2:4]
    normal=torch.stack([-vec[...,1],vec[...,0]],-1)*cand[...,4:5]/vec.norm(dim=-1,keepdim=True)
    xy=cand[:,:,:2,None]+vec.unsqueeze(-1)*u+normal.unsqueeze(-1)*v
    return xy.transpose(-1,-2).flatten(1,2).floor().clamp(0,1023)+.5

def objective(model,z,goal,gate,weight,inverse):
    """一次性计算每个分支所有可选墨色。预测器对墨色为仿射，可最小化下一态的潜在距离。"""
    # z: [组, 束, 点, 隐通道]，gate: [组, 动作, 点]
    r=goal[:,None]-z
    v=model.state(z)
    w=gate*weight[:,None,:]
    w2=w*gate
    mass=w2.sum(-1)[:,None,:].clamp_min(1e-7)
    # 每个位置用预测的状态变化与目标差来评分，不对解码 RGB 打分。
    def mat(a,b):
        return torch.matmul(a[:,None],b)
    rhs=mat(w,r)-mat(w2,v)
    colors=F.linear(rhs/mass[...,None]-model.ink.bias,inverse).clamp(-.5,.5)+.5
    ink=model.ink(colors-.5)
    constant=2*mat(w,(r*v).sum(-1,keepdim=True))-mat(w2,v.square().sum(-1,keepdim=True))
    gain=constant[...,0]+(2*ink*rhs-mass[...,None]*ink.square()).sum(-1)
    return gain,colors

def search(model,xy,z0,goal,choices,h,beam,inverse):
    """每条分支携带自己的隐状态、已选动作及笔色。搜索期间不注入未来真值。"""
    device=z0.device
    B,A,_=choices.shape
    gate=model.effect(xy[:,None],choices).squeeze(-1)
    # 避免重叠区被采样多次。适度降低极高反差区权重，保护浅色纹理。
    area=choices[:,:,2:4].norm(dim=-1)*choices[:,:,4]
    density=((gate>0).float()/area[...,None]).sum(1).clamp_min(.0001)
    local=(z0-goal).square().mean(-1)
    weight=1/(density*(.00065+local).pow(.25))
    weight=weight/weight.mean(1,keepdim=True)
    row=torch.arange(B,device=device)[:,None]
    z=z0[:,None]
    path=torch.empty(B,1,0,9,device=device)
    used=torch.zeros(B,1,A,device=device,dtype=torch.bool)
    score=torch.zeros(B,1,device=device)
    parent0=None
    for t in range(h):
        gain,color=objective(model,z,goal,gate,weight,inverse)
        values=(score[...,None]+gain).masked_fill(used,-torch.inf)
        score,ids=values.flatten(1).topk(beam,dim=1)
        parent=ids//A
        action=ids%A
        if t==0:parent0=action[:,0]
        brush=choices[row,action]
        ink=color[row,parent,action]
        full=torch.cat([brush,ink],-1)
        z=model.step(z[row,parent],gate[row,action].unsqueeze(-1),ink)
        path=torch.cat([path[row,parent],full.unsqueeze(2)],dim=2)
        # 同一轮只选一次同一中心，保留不同顺序造成的遮挡差异。
        used=used[row,parent]|(torch.arange(A,device=device)//VARIANTS==action[...,None]//VARIANTS)
    best=path[:,0]
    diff=(best[:,0,:6]!=choices[torch.arange(B,device=device),parent0]).any(-1)
    return best,diff

@torch.inference_mode()
def decide(model,ref,canvas,shapes,horizon=4,beam=4,shared=None):
    device=next(model.parameters()).device
    inverse=torch.linalg.pinv(model.ink.weight)
    if shared is None:
        ref=torch.as_tensor(ref,device=device)/255
        canvas=torch.as_tensor(canvas,device=device)/255
    else:
        target,initial=shared
        assert target.shape==initial.shape==(1024,1024,model.ink.out_features)
    idx=cluster(shapes,horizon)
    base=torch.tensor(shapes[idx],device=device)
    paths=[];changes=[]
    def chunk(group,h):
        cand=alternatives(group)
        xy=sample_points(cand)
        px=xy.long()
        if shared is None:
            z=model.encoder(canvas[px[...,1],px[...,0]])
            goal=model.encoder(ref[px[...,1],px[...,0]])
        else:
            z=initial[px[...,1],px[...,0]]
            goal=target[px[...,1],px[...,0]]
        out,changed=search(model,xy,z,goal,cand,h,min(beam,VARIANTS*h),inverse)
        paths.append(out.reshape(-1,9))
        changes.append(changed)
    m=len(base)//horizon*horizon
    if m:
        for group in base[:m].reshape(-1,horizon,6).split(96):
            chunk(group,horizon)
    if m<len(base):chunk(base[None,m:],len(base)-m)
    result=torch.cat(paths).cpu().numpy()
    delta=torch.cat(changes).cpu().numpy()
    from scipy.spatial import cKDTree
    moved=int((cKDTree(shapes[:,:2]).query(result[:,:2])[0]>.01).sum())
    return result[:,:6].round(2).copy(),result[:,6:].copy()*255,dict(
        groups=len(delta),changed_first=int(delta.sum()),horizon=horizon,beam=beam,
        moved=moved,reshaped=int(np.sum(np.isclose(result[:,5],.32)|np.isclose(result[:,5],.07))))
