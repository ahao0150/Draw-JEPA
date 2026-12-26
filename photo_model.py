"""照片 JEPA。保留前一阶段特征，增加两个分辨率上的上下文和笔触预测。"""
import torch
from torch import nn
from model import block,Residual
from color_model import ColorJEPA
from board import ROOT

class PhotoJEPA(ColorJEPA):
    def __init__(self,init=False):
        super().__init__()
        if init:
            self.load_state_dict(torch.load(ROOT/'models/color/color.pt',map_location='cpu',weights_only=True)['weights'])
        self.mid=nn.Sequential(nn.PixelUnshuffle(2),block(192,96,1),Residual(96))
        self.coarse=nn.Sequential(nn.PixelUnshuffle(2),block(384,160,1),
                                  Residual(160),Residual(160),Residual(160),
                                  block(160,384,1),nn.PixelShuffle(2))
        self.fine=nn.Sequential(block(192,96),Residual(96),block(96,192,1),nn.PixelShuffle(2))
        self.fuse=nn.Sequential(block(96,64),Residual(64),nn.Conv2d(64,64,1))
        self.decoder=nn.Sequential(block(64,64),Residual(64),nn.Conv2d(64,48,3,padding=1),
                                   nn.PixelShuffle(2),nn.Sigmoid())

    def predict(self,x):
        features=super().predict(x)
        fine=self.mid(features)
        enhanced=self.fine(torch.cat([fine,self.coarse(fine)],1))
        return self.fuse(torch.cat([features,enhanced],1))

def teacher():
    return nn.Sequential(nn.PixelUnshuffle(2),block(48,64),Residual(64),nn.Conv2d(64,64,1))
