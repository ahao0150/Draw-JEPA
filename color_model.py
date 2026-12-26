"""阶段二。学习相邻区域边界、渐变类型、颜色和细笔画分布。"""
import io,json
import torch
from torch import nn
import numpy as np
from PIL import Image
from board import ROOT,bake
from paint import to_svg
from model import DrawJEPA,Residual,block

class ColorJEPA(DrawJEPA):
    def __init__(self,init=False):
        super().__init__()
        if init:
            self.load_state_dict(torch.load(ROOT/'models/draw.pt',map_location='cpu',weights_only=True)['weights'])
        self.decoder=nn.Sequential(block(48,64),nn.Conv2d(64,32,3,padding=1),nn.PixelShuffle(2),nn.Sigmoid())

def encoder():
    return nn.Sequential(nn.PixelUnshuffle(2),block(32,48),Residual(48),nn.Conv2d(48,48,1))

def targets(doc,rgb):
    tag=np.asarray(Image.open(io.BytesIO(bake(to_svg(doc,labels=True)))).convert('RGB'),dtype='float32')/255
    # 标签同时利用操作标识和可见色差，降低同色重叠笔画产生的假边。
    edges=[]
    for axis in [1,0]:
        def diff(x):
            return np.max(np.abs(np.diff(x,axis=axis,append=np.take(x,[-1],axis=axis))),axis=2)
        edges.append(np.clip(diff(tag)*12,0,1)*np.clip(diff(rgb)*22,0,1))
    ids=np.rint(tag[:,:,0]*255).astype(int)
    fine=np.zeros(256,dtype='float32')
    for i,s in enumerate(doc['strokes']):
        fine[(137*i+61)%256]=s['tool'] in ['pen','gradient']
    return np.dstack([*edges,tag[:,:,1:],rgb,fine[ids]])

def data(device):
    root=ROOT/'data/color/train'
    rows=json.loads((root/'index.json').read_text('utf8'))
    assert len(rows)==240
    items=[]
    for r in rows:
        p=root/r['id']
        rgb=np.asarray(Image.open(p.with_suffix('.png')).convert('RGB'),dtype='float32')/255
        doc=json.loads(p.with_suffix('.json').read_text('utf8'))
        items.append(torch.from_numpy(np.dstack([1-rgb,targets(doc,rgb)])).permute(2,0,1).to(device))
    return torch.stack(items)

def action_loss(pred,y):
    d=(pred.float()-y).square()
    return ((d[:,:2]*(1+4*y[:,:2])).mean()+.12*d[:,2:4].mean()+1.25*d[:,4:7].mean()
            +.15*(d[:,7]*(1+6*y[:,7])).mean())

def patches(bank,b,dev):
    # 原分辨率裁剪，避免旋转使右、下两种边界标签混淆。
    n=torch.randint(len(bank),(b,1,1),device=dev)
    i,j=torch.randint(161,(2,b,1,1),device=dev)
    row=torch.arange(96,device=dev)
    batch=bank.permute(0,2,3,1)[n,i+row[:,None],j+row].permute(0,3,1,2)
    x,y=batch[:,:3],batch[:,3:]
    noise=.003*torch.randn_like(x)
    return (x+noise).clamp(0,1),y
