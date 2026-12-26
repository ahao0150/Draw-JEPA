"""局部动作条件 JEPA。动力学只读取当前隐状态与本笔参数，不接收画布目标图和未来图像。"""
import torch
from torch import nn
import torch.nn.functional as F
from board import ROOT

D=8
class CanvasEncoder(nn.Module):
    # 羽化笔局部作用。共享的逐点编码器保留精确的空间坐标。
    def __init__(self):
        super().__init__()
        self.skip=nn.Linear(3,D)
        self.mlp=nn.Sequential(nn.Linear(3,32),nn.SiLU(),nn.Linear(32,D))
    def forward(self,image):
        x=image-.5
        return self.skip(x)+self.mlp(x)

def distance(xy,action):
    # (..., P, 2) 的采样点、(..., 9) 的动作。单位与画板一致。
    pos=xy-action[...,None,:2]
    vec=action[...,2:4]
    rr=vec.square().sum(-1,keepdim=True).clamp_min(1.e-7)
    u=(pos*vec.unsqueeze(-2)).sum(-1)/rr
    v=(pos[...,0]*vec[...,1:2]-pos[...,1]*vec[...,0:1])/(rr.sqrt()*action[...,4:5])
    return (u.square()+v.square()).sqrt()

class StrokeWorld(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=CanvasEncoder()
        # 网络学习羽化曲线及状态/墨色如何共同改变潜在表征。
        self.kernel=nn.Sequential(nn.Linear(4,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))
        self.state=nn.Linear(D,D,bias=False)
        self.ink=nn.Linear(3,D)
        self.probe=nn.Linear(D,3)

    def effect(self,xy,action):
        d=distance(xy,action).clamp(max=1)
        c=action[...,5:6].expand_as(d)
        x=torch.stack((d,c,d*d,d*c),-1)
        g=self.kernel(x).squeeze(-1)
        return torch.where(d<1,g,0.).unsqueeze(-1)

    def step(self,z,g,color):
        # 真实合成器只用于生成监督。状态矩阵和动作矩阵由梯度更新。
        return z+g*(self.state(z)+self.ink(color-.5).unsqueeze(-2))

    def rollout(self,z,xy,actions):
        # 初态只编码一次，所有后继状态均为预测值。
        gates=self.effect(xy.unsqueeze(1),actions)
        history=[]
        for gate,act in zip(gates.unbind(1),actions.unbind(1)):
            z=self.step(z,gate,act[...,6:9])
            history.append(z)
        return torch.stack(history,1)

def load_world(path=ROOT/'models/world/world.pt',device='cpu'):
    state=torch.load(path,map_location='cpu',weights_only=True)
    model=StrokeWorld()
    model.load_state_dict(state['weights'])
    model.to(device).eval().requires_grad_(False)
    return model

def true_rollout(canvas,xy,actions):
    """监督/验证用的逐笔解析渲染器，与 hd_brush 的中心采样约定一致。"""
    d=distance(xy.unsqueeze(1),actions)
    a=((1-d)/(1-actions[...,5:6])).clamp(0,1)
    history=[]
    for mask,act in zip(a.unbind(1),actions.unbind(1)):
        canvas=canvas+mask.unsqueeze(-1)*(act[:,None,6:9]-canvas)
        history.append(canvas)
    return torch.stack(history,1)
