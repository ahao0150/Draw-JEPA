"""从图片预测笔画操作场的表征。推理无需目标编码器。"""
import torch
from torch import nn
import torch.nn.functional as F

def block(a,b,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2,bias=False),nn.BatchNorm2d(b),nn.SiLU())

class Residual(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(block(n,n),nn.Conv2d(n,n,3,padding=1,bias=False),nn.BatchNorm2d(n))
    def forward(self,x):
        return F.silu(x+self.net(x))

class DrawJEPA(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.PixelUnshuffle(2),block(12,32),Residual(32))
        self.wide=nn.Sequential(nn.PixelUnshuffle(2),block(128,64),Residual(64),Residual(64),
                                block(64,128,1),nn.PixelShuffle(2))
        self.predictor=nn.Sequential(block(64,48),Residual(48),nn.Conv2d(48,48,1))
        self.decoder=nn.Sequential(block(48,48),nn.Conv2d(48,12,3,padding=1),nn.PixelShuffle(2),nn.Sigmoid())

    def predict(self,x):
        f=self.context(x)
        return self.predictor(torch.cat([f,self.wide(f)],1))

    def forward(self,x):
        return self.decoder(self.predict(x))

def action_encoder():
    return nn.Sequential(nn.PixelUnshuffle(2),block(12,48),Residual(48),nn.Conv2d(48,48,1))
