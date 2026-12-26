"""分离的决策图与世界状态图；沿用第六、七阶段的动作预算、候选和渲染器。"""
import argparse
from pathlib import Path
import torch
from board import ROOT,dump
from hd_infer import to_svg
from hd_cases import render
from joint_infer import JointPainter
from plan_infer import format_doc
from world_infer import WorldPainter
from world_search import decide
from split_model import load_split

class SplitPainter(JointPainter):
    def __init__(self,path=ROOT/'models/split/split.pt',device=None,beam=4,horizon=4):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        torch.set_num_threads(5)
        self.joint=load_split(path,self.device)
        self.model=self.joint.world
        self.beam=beam
        self.horizon=horizon
        self.trace=[]

    @torch.inference_mode()
    def plan(self,rgb,budget,iterations=4):
        self.ref=self.tensor(rgb)
        self.target,self.world_target=self.joint.encode(self.ref)
        try:
            return WorldPainter.plan(self,rgb,budget,iterations)
        finally:
            self.ref=self.target=self.world_target=None

    def select(self,ref,canvas,side,n):
        x=self.tensor(canvas)
        policy,world=self.joint.encode(x)
        candidates=self.proposal(x,policy,side,n)
        pair=self.world_target[0].permute(1,2,0),world[0].permute(1,2,0)
        return decide(self.model,None,None,candidates,self.horizon,self.beam,shared=pair)

    def compose(self,rgb,budget=5200):
        doc=format_doc(*self.plan(rgb,budget)[:3])
        doc['engine']='split'
        return doc

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    p.add_argument('--budget',type=int,default=5200)
    p.add_argument('--model',type=Path,default=ROOT/'models/split/split.pt')
    p.add_argument('--out',type=Path,default=Path('output/split'))
    args=p.parse_args()
    m=SplitPainter(args.model)
    doc=m.predict(args.image,args.budget)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    dump(args.out.with_suffix('.json'),doc)
    dump(args.out.with_suffix('.trace.json'),m.trace)
    args.out.with_suffix('.svg').write_text(to_svg(doc),'utf8')
    args.out.with_suffix('.png').write_bytes(render(doc))
    print(len(doc['strokes']),'operations')
