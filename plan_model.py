"""当前画布 + 目标图 → 各位置、各形状的单笔预期收益。"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from model import block,Residual
from board import ROOT

BRUSHES=[(r,r,.07,0.) for r in (2.1,4.1,6.6)]
for a,b,core,n in [(6.7,3.,.16,8),(7.,1.45,.18,12),(3.9,1.2,.15,8)]:
    BRUSHES.extend((a,b,core,math.pi*k/n) for k in range(n))
K=len(BRUSHES)
def kernels(device):
    y,x=torch.meshgrid(*[torch.arange(-7,8,device=device,dtype=torch.float32)]*2,indexing='ij')
    bank=[]
    for a,b,core,t in BRUSHES:
        c,s=math.cos(t),math.sin(t)
        dist=(((x*c+y*s)/a)**2+((y*c-x*s)/b)**2).sqrt()
        bank.append(((1-dist)/(1-core)).clamp(0,1))
    return torch.stack(bank)[:,None]

def features(ref,canvas):
    # 线性与压缩后的残差同时保留，兼顾强轮廓和细小明暗变化。
    delta=ref-canvas
    return torch.cat([ref-.5,canvas-.5,torch.asinh(24*delta),.3*torch.asinh(32*(canvas-F.avg_pool2d(canvas,5,1,2,count_include_pad=False)))],1)

@torch.no_grad()
def label_gain(ref,canvas,w):
    """精确求有色域限制的最优笔色和平方误差下降，返回有效窗口的对数收益。"""
    b,_,h,l=ref.shape
    c=canvas-.5
    e=ref-canvas
    mask=torch.cat([w,w.square()])
    # 每一通道单独卷积，中心颜色约束为 [-.5, .5]。
    def reduce(z,k):
        return F.conv2d(z.reshape(-1,1,h,l),k).reshape(b,-1,K,h-14,l-14)
    mass=w.square().sum((1,2,3))[None,None,:,None,None]
    rhs=reduce(e,w)+reduce(c,w.square())
    color=(rhs/mass).clamp(-.5,.5)
    fixed=2*reduce((e*c).sum(1,keepdim=True),w)+reduce(c.square().sum(1,keepdim=True),w.square())
    gain=((2*rhs-mass*color)*color).sum(1)-fixed[:,0]
    return torch.log1p(1000*gain.clamp_min(0)/3)

class GainJEPA(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(block(12,48),Residual(48),Residual(48))
        self.predictor=nn.Sequential(Residual(48),Residual(48),block(48,64,1),nn.Conv2d(64,64,1))
        self.head=nn.Sequential(block(64,64,1),nn.Conv2d(64,K,1))
    def latent(self,x):
        return self.predictor(self.context(x))
    def forward(self,x):
        return self.head(self.latent(x))

def target_encoder():
    return nn.Sequential(block(K,64,1),block(64,64,1),nn.Conv2d(64,64,1))
