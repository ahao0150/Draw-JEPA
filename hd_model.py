"""第四阶段 JEPA。保留三阶段编码器和预测器，扩大跨尺度感受野。"""
import torch
from torch import nn
from board import ROOT
from model import block,Residual
from photo_model import PhotoJEPA

class HDJEPA(PhotoJEPA):
    def __init__(self,init=False):
        super().__init__()
        if init:
            self.load_state_dict(torch.load(ROOT/'models/photo/photo.pt',map_location='cpu',weights_only=True)['weights'])
        self.refine=nn.Sequential(nn.PixelUnshuffle(4),block(1024,240,1),
                                  Residual(240),Residual(240),Residual(240),Residual(240),
                                  nn.Conv2d(240,1024,1),nn.PixelShuffle(4))
        nn.init.zeros_(self.refine[-2].weight)
        nn.init.zeros_(self.refine[-2].bias)
        self.local=nn.Sequential(block(64,80),Residual(80),nn.Conv2d(80,64,1))
        self.decoder[2]=nn.Conv2d(64,64,3,padding=1)
    def predict(self,x):
        z=super().predict(x)
        return z+self.refine(z)+self.local(z)

def teacher():
    return nn.Sequential(nn.PixelUnshuffle(2),block(64,64),Residual(64),nn.Conv2d(64,64,1))
