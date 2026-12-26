"""第六阶段。复用冻结的第五阶段候选生成器和同一套画板执行器，在其间运行世界模型。"""
import argparse,json
from pathlib import Path
import numpy as np
from board import ROOT,dump
from hd_infer import prepare_hd,to_svg
from hd_cases import render
from hd_brush import N,solve,footprints
from plan_infer import PlanPainter,format_doc
from plan_refine import refine
from world_model import load_world
from world_search import decide

class WorldPainter:
    def __init__(self,path=ROOT/'models/world/world.pt',device=None,beam=4,horizon=4,prior=None):
        self.prior=prior if prior is not None else PlanPainter(device=device)
        self.model=load_world(path,self.prior.device)
        self.beam=beam
        self.horizon=horizon
        self.trace=[]

    def select(self,ref,canvas,side,n):
        candidates=self.prior.proposal(ref,canvas,side,n,False)
        return decide(self.model,ref,canvas,candidates,self.horizon,self.beam)

    def plan(self,rgb,budget,iterations=4):
        if not 2500<=budget<=42000:raise ValueError('笔数范围 2500 到 42000')
        assert rgb.shape==(N,N,3)
        ref=np.ascontiguousarray(rgb,dtype='float32')
        bg=np.rint(ref.mean((0,1)))
        initial=np.full_like(ref,bg)
        canvas=initial.copy()
        pitch=48 if budget<8500 else 34
        y,x=np.mgrid[0:N+pitch:pitch,0:N+pitch:pitch]
        x=np.clip(x+(y//pitch%2)*pitch/2-pitch/4,0,N-1)
        y=y.clip(0,N-1)
        base=np.column_stack((x.ravel()+.5,y.ravel()+.5,np.tile([1.85*pitch,0,1.85*pitch,.04],(x.size,1)))).astype('float32')
        parts=[];colors=[];self.trace=[]
        def layer(shape,col):
            solve(ref.reshape(-1,3),canvas.reshape(-1,3),col,*footprints(shape),3)
            parts.append(shape)
            colors.append(col)
        layer(base,ref[base[:,1].astype(int),base[:,0].astype(int)].copy())
        remain=budget-1-len(base)
        factor=(budget/5200)**.34
        schedule=[(96,.04),(136,.065),(192,.095),(256,.12),(352,.14),(480,.15),(640,.15),(864,.13),(1024,.11)]
        cumulative=0
        for side,fraction in schedule:
            cumulative+=fraction
            n=round(remain*cumulative)-(sum(map(len,parts))-len(base))
            side=min(1024,round(side*factor/8)*8)
            shape,col,stats=self.select(ref,canvas,side,n)
            self.trace.append(dict(side=side,strokes=n,**stats))
            layer(shape,col)
        shapes=np.concatenate(parts)
        cols=np.concatenate(colors)
        assert len(shapes)==budget-1
        canvas=refine(ref,initial,shapes,cols,len(base),iterations)
        return bg,shapes,cols,canvas

    def compose(self,rgb,budget=5200):
        doc=format_doc(*self.plan(rgb,budget)[:3])
        doc['engine']='world'
        return doc

    def predict(self,source,budget=5200):
        return self.compose(prepare_hd(source),budget)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    p.add_argument('--budget',type=int,default=5200)
    p.add_argument('--beam',type=int,default=4)
    p.add_argument('--model',type=Path,default=ROOT/'models/world/world.pt')
    p.add_argument('--out',type=Path,default=Path('world-drawing'))
    args=p.parse_args()
    planner=WorldPainter(args.model,beam=args.beam)
    doc=planner.predict(args.image,args.budget)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    dump(args.out.with_suffix('.json'),doc)
    dump(args.out.with_suffix('.trace.json'),planner.trace)
    args.out.with_suffix('.svg').write_text(to_svg(doc),'utf8')
    args.out.with_suffix('.png').write_bytes(render(doc))
    print(len(doc['strokes']),'operations')
