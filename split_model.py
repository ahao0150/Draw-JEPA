"""阶段八：共享高清骨干，分离选笔、世界上下文、颜色状态。"""
import copy
import torch
from torch import nn
from board import ROOT
from joint_model import JointJEPA,sha
from world_model import StrokeWorld,load_world

PARENTS={'joint':'models/joint/joint.pt','world':'models/world/world.pt'}

class BlockState(nn.Module):
    """颜色递推与上下文递推之间没有交叉项。"""
    def __init__(self,physical):
        super().__init__()
        self.color=physical
        self.context=nn.Linear(4,4,bias=False)
        with torch.no_grad():
            # 六阶段学到的门控为负。用正对角状态矩阵使重复落笔收敛。
            self.context.weight.copy_(.6*torch.eye(4))

    def forward(self,z):
        return torch.cat([self.color(z[...,:8]),self.context(z[...,8:])],-1)

class ColorReadout(nn.Module):
    def __init__(self,readout):
        super().__init__()
        self.color=readout

    def forward(self,z):
        return self.color(z[...,:8])

class SplitWorld(StrokeWorld):
    def __init__(self,base):
        super().__init__()
        self.encoder=base.encoder
        self.kernel=base.kernel
        self.state=BlockState(base.state)
        self.probe=ColorReadout(base.probe)
        self.ink=nn.Linear(3,12)
        with torch.no_grad():
            self.ink.weight.zero_()
            self.ink.bias.zero_()
            self.ink.weight[:8].copy_(base.ink.weight)
            self.ink.bias[:8].copy_(base.ink.bias)

class SplitJEPA(JointJEPA):
    def __init__(self,pretrained=False):
        super().__init__()
        if pretrained:
            ck=torch.load(ROOT/PARENTS['joint'],map_location='cpu',weights_only=True)
            self.load_state_dict(ck['weights'],strict=True)
        # 将旧的色彩编码器留给决策侧，动力学使用另一个实例。
        self.policy_color=copy.deepcopy(self.world.encoder)
        self.world=SplitWorld(load_world().requires_grad_(True) if pretrained else StrokeWorld())
        self.world_project=nn.Sequential(nn.Conv2d(64,16,1),nn.PixelShuffle(2),nn.Tanh())
        self.world_readout=nn.Conv2d(4,4,1)

    def policy_state(self,h,rgb):
        detail=self.project(h).float()
        rgb_z=self.policy_color(rgb.permute(0,2,3,1)).permute(0,3,1,2).float()
        return rgb_z+.06*detail

    def world_state(self,h,rgb):
        ctx=self.world_project(h).float()
        # 对精确颜色通道使用 FP32；只读的 RGB 探针不会接触上下文。
        with torch.autocast(device_type=rgb.device.type,enabled=False):
            color=self.world.encoder(rgb.float().permute(0,2,3,1)).permute(0,3,1,2)
        return torch.cat([color,.08*ctx],1)

    def encode(self,rgb):
        h=self.visual.predict(1-rgb)
        return self.policy_state(h,rgb),self.world_state(h,rgb)

def load_split(path=ROOT/'models/split/split.pt',device='cpu'):
    state=torch.load(path,map_location='cpu',weights_only=True)
    net=SplitJEPA()
    net.load_state_dict(state['weights'],strict=True)
    return net.to(device,memory_format=torch.channels_last).eval().requires_grad_(False)
