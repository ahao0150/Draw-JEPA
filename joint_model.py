"""第四阶段空间编码器、第五阶段决策网络与第六阶段局部世界模型的联合表示。"""
import hashlib
import torch
from torch import nn
from board import ROOT
from hd_model import HDJEPA
from plan_model import GainJEPA,features
from world_model import StrokeWorld

PARENTS={'visual':'models/hd/hd.pt','policy':'models/plan/plan.pt','world':'models/world/world.pt'}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

class JointJEPA(nn.Module):
    def __init__(self,pretrained=False):
        super().__init__()
        self.visual=HDJEPA()
        self.policy=GainJEPA()
        self.world=StrokeWorld()
        if pretrained:
            for name,path in PARENTS.items():
                ck=torch.load(ROOT/path,map_location='cpu',weights_only=True)
                getattr(self,name).load_state_dict(ck['weights'],strict=True)
        # 半分辨率特征投影至每个画布点，与世界模型的色彩编码融合。
        self.project=nn.Sequential(nn.Conv2d(64,32,1),nn.PixelShuffle(2),nn.Tanh())
        self.policy_adapter=nn.Sequential(nn.Conv2d(24,48,1),nn.SiLU(),nn.Conv2d(48,48,3,padding=1))
        self.readout=nn.Conv2d(8,16,1)

    def encode(self,rgb,aux=False):
        h=self.visual.predict(1-rgb)
        detail=self.project(h).float()
        color=self.world.encoder(rgb.permute(0,2,3,1)).permute(0,3,1,2).float()
        z=color+.06*detail
        if aux:
            return z,self.visual.decoder(h),self.readout(detail).sigmoid()
        return z

    def decide(self,ref,canvas,target,state):
        # 相同的 z 既是推演初态，又提供决策上下文。保留局部像素捷径。
        skip=self.policy.context(features(ref,canvas))
        cond=torch.cat([target,state,torch.asinh((target-state)*16)],1)
        fused=skip+.2*self.policy_adapter(cond)
        return self.policy.head(self.policy.predictor(fused))

def load_joint(path=ROOT/'models/joint/joint.pt',device='cpu'):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    net=JointJEPA()
    net.load_state_dict(ck['weights'],strict=True)
    return net.to(device,memory_format=torch.channels_last).eval().requires_grad_(False)
