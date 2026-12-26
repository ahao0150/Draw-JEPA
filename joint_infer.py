"""阶段七。编码完整画布，决策器和状态转移搜索共用同一张八维状态图。"""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from board import ROOT,dump
from hd_infer import prepare_hd,to_svg
from hd_cases import render
from plan_infer import placement,format_doc
from world_search import decide
from world_infer import WorldPainter
from joint_model import load_joint

class JointPainter(WorldPainter):
    def __init__(self,path=ROOT/'models/joint/joint.pt',device=None,beam=4,horizon=4):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        torch.set_num_threads(5)
        self.joint=load_joint(path,self.device)
        self.model=self.joint.world
        self.beam=beam
        self.horizon=horizon
        self.trace=[]

    def tensor(self,rgb):
        return torch.as_tensor(rgb,device=self.device,dtype=torch.float32).permute(2,0,1)[None]/255

    @torch.inference_mode()
    def plan(self,rgb,budget,iterations=4):
        # 同一幅目标图在九轮中只编码一次。当前画布在每轮重新观测一次。
        self.ref=self.tensor(rgb)
        self.target=self.joint.encode(self.ref)
        try:
            return super().plan(rgb,budget,iterations)
        finally:
            self.ref=self.target=None

    def proposal(self,x,state,side,n):
        resize=lambda z:F.interpolate(z,size=(side,side),mode='bilinear',align_corners=False,antialias=True)
        ref=resize(self.ref)
        canvas=resize(x)
        energy=F.avg_pool2d((ref-canvas).square().mean(1,keepdim=True),13,1,6,count_include_pad=False)[0,0]
        pad=lambda a:F.pad(a,(10,)*4,mode='replicate')
        scores=self.joint.decide(pad(ref),pad(canvas),pad(resize(self.target)),pad(resize(state)))
        gain,action=scores[0,:,10:-10,10:-10].max(0)
        value=gain.clamp(0,14).expm1()
        return placement((value/(energy+.00042).pow(.6)).cpu().numpy(),action.cpu().numpy(),n)

    def select(self,ref,canvas,side,n):
        x=self.tensor(canvas)
        state=self.joint.encode(x)
        candidates=self.proposal(x,state,side,n)
        pair=self.target[0].permute(1,2,0),state[0].permute(1,2,0)
        return decide(self.model,None,None,candidates,self.horizon,self.beam,shared=pair)

    def compose(self,rgb,budget=5200):
        doc=format_doc(*self.plan(rgb,budget)[:3])
        doc['engine']='joint'
        return doc

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    p.add_argument('--budget',type=int,default=5200)
    p.add_argument('--model',type=Path,default=ROOT/'models/joint/joint.pt')
    p.add_argument('--out',type=Path,default=Path('output/joint'))
    args=p.parse_args()
    m=JointPainter(args.model)
    doc=m.predict(args.image,args.budget)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    dump(args.out.with_suffix('.json'),doc)
    dump(args.out.with_suffix('.trace.json'),m.trace)
    args.out.with_suffix('.svg').write_text(to_svg(doc),'utf8')
    args.out.with_suffix('.png').write_bytes(render(doc))
    print(len(doc['strokes']),'operations')
